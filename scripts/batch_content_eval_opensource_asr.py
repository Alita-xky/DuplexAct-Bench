#!/usr/bin/env python3
"""Batch Content scoring for open-source model results using Qwen3-ASR transcripts.

Excludes interrupted_by_user by default. Writes/updates scores.json content block.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODELS = [
    "freeze_omni",
    "minicpm_o_zh_en",
    "moshi",
    "nemotron_voicechat",
    "personaplex",
    "vita",
    "raon_speechchat",
    "duplex_cascade",
]

EXCLUDE_SCENARIO_DIRS = {
    "interrupted_by_user",
    "dummy_freeze_smoke",
    "dummy_001",
}


def _load_env_local() -> None:
    env = ROOT / "configs/content_eval_openai.env.local"
    if not env.is_file():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        k, v = line.split("=", 1)
        v = v.strip().strip("'\"")
        os.environ.setdefault(k, v)


def find_manifest(trial_dir: Path, model: str, root: Path) -> Path | None:
    meta_path = trial_dir / "session_meta.json"
    meta = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tid = meta.get("trial_id") or trial_dir.name
    rel = trial_dir.relative_to(root / "results" / model)
    if len(rel.parts) < 2:
        return None
    scenario, category = rel.parts[0], rel.parts[1]
    if scenario in EXCLUDE_SCENARIO_DIRS or scenario.startswith("dummy"):
        return None
    tdir = root / "data" / scenario / category / "trials"
    if not tdir.is_dir():
        return None
    for name in (tid, trial_dir.name):
        p = tdir / f"{name}.json"
        if p.is_file():
            return p
    return None


def content_already_scored(scores_path: Path, *, force: bool) -> bool:
    if force or not scores_path.is_file():
        return False
    try:
        d = json.loads(scores_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    c = d.get("content") or {}
    return bool(
        c.get("available")
        and c.get("score") is not None
        and c.get("agent_text_source") == "qwen3_asr"
    )


def collect_jobs(
    root: Path,
    models: list[str],
    *,
    force: bool,
) -> list[dict]:
    jobs: list[dict] = []
    for model in models:
        base = root / "results" / model
        if not base.is_dir():
            continue
        for asr_path in sorted(base.rglob("agent_asr_qwen3.json")):
            trial_dir = asr_path.parent
            if any(p in EXCLUDE_SCENARIO_DIRS for p in trial_dir.parts):
                continue
            try:
                asr = json.loads(asr_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            agent_text = (asr.get("text") or "").strip()
            if not agent_text:
                continue
            manifest = find_manifest(trial_dir, model, root)
            if manifest is None:
                continue
            scores_path = trial_dir / "scores.json"
            if content_already_scored(scores_path, force=force):
                continue
            jobs.append(
                {
                    "model": model,
                    "trial_dir": trial_dir,
                    "manifest": manifest,
                    "agent_text": agent_text,
                    "scores_path": scores_path,
                }
            )
    return jobs


async def score_one(judge, job: dict) -> dict:
    from fd_benchmark.pipeline import load_trial
    from fd_benchmark.types import ContentEvalRequest

    trial = load_trial(job["manifest"])
    gt = trial.ground_truth
    primary = trial.event_markers[0] if trial.event_markers else None
    req = ContentEvalRequest(
        trial_id=trial.trial_id,
        scenario=str(trial.scenario),
        language=trial.language,
        profile=trial.profile_text,
        instruct=trial.instruct_text,
        user_transcript=(trial.reference_transcript or "").strip(),
        agent_transcript=job["agent_text"],
        agent_text_source="qwen3_asr",
        expected_behavior=str(gt.expected_behavior) if gt else "",
        event_label=primary.label if primary else "",
        expected_agent_response=gt.expected_agent_response if gt else None,
        hidden_label=gt.hidden_label if gt else None,
    )
    t0 = time.time()
    result = await judge.evaluate(req)
    elapsed = round(time.time() - t0, 3)
    return {"job": job, "result": result, "elapsed_s": elapsed}


def merge_scores(job: dict, content_result) -> None:
    scores_path: Path = job["scores_path"]
    trial_dir: Path = job["trial_dir"]
    model: str = job["model"]

    if scores_path.is_file():
        try:
            doc = json.loads(scores_path.read_text(encoding="utf-8"))
        except Exception:
            doc = {}
    else:
        doc = {}

    meta = {}
    meta_path = trial_dir / "session_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    doc.setdefault("trial_id", meta.get("trial_id") or trial_dir.name)
    doc.setdefault("model_name", model)
    doc["content"] = json.loads(content_result.model_dump_json())
    doc["content"]["agent_text_source"] = "qwen3_asr"
    scores_path.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


async def run_batch(
    jobs: list[dict],
    *,
    workers: int,
    limit: int,
) -> int:
    from fd_benchmark.scoring.openai_judge import OpenAIContentJudge

    _load_env_local()
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        print("ERROR: OPENAI_API_KEY not set", file=sys.stderr)
        return 2

    judge = OpenAIContentJudge(
        model=os.environ.get("OPENAI_CONTENT_MODEL", "gpt-4o"),
        api_key=api_key,
        base_url=os.environ.get(
            "OPENAI_CONTENT_BASE_URL", "https://api.openai.com/v1"
        ),
        timeout_s=float(os.environ.get("OPENAI_CONTENT_TIMEOUT_S", "120")),
    )

    if limit > 0:
        jobs = jobs[:limit]

    sem = asyncio.Semaphore(max(1, workers))
    ok = err = 0
    t0 = time.time()

    async def _wrapped(job: dict) -> None:
        nonlocal ok, err
        async with sem:
            try:
                out = await score_one(judge, job)
                res = out["result"]
                if not res.available or res.score is None:
                    err += 1
                    print(
                        f"FAIL {job['model']} {job['trial_dir'].name}: "
                        f"{res.rationale[:200]}",
                        flush=True,
                    )
                    return
                merge_scores(job, res)
                ok += 1
            except Exception as exc:
                err += 1
                print(
                    f"ERR {job['model']} {job['trial_dir'].name}: {exc}",
                    flush=True,
                )

    n = len(jobs)
    print(f"scoring n={n} workers={workers}", flush=True)
    tasks = [asyncio.create_task(_wrapped(j)) for j in jobs]
    done = 0
    for fut in asyncio.as_completed(tasks):
        await fut
        done += 1
        if done % 20 == 0 or done == n:
            elapsed = time.time() - t0
            rate = done / elapsed if elapsed > 0 else 0
            print(
                f"[{done}/{n}] ok={ok} err={err} {rate:.2f}/s",
                flush=True,
            )

    print(
        f"DONE ok={ok} err={err} elapsed={time.time()-t0:.1f}s",
        flush=True,
    )
    return 0 if err == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    root = args.root.resolve()
    jobs = collect_jobs(root, args.models, force=args.force)
    print(f"models={args.models}")
    print(f"pending={len(jobs)} exclude={sorted(EXCLUDE_SCENARIO_DIRS)}")
    if args.dry_run:
        for j in jobs[:15]:
            print(" ", j["model"], j["trial_dir"].relative_to(root))
        if len(jobs) > 15:
            print(f"  ... +{len(jobs)-15} more")
        return 0
    return asyncio.run(
        run_batch(jobs, workers=args.workers, limit=args.limit)
    )


if __name__ == "__main__":
    raise SystemExit(main())
