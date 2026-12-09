#!/usr/bin/env python3
"""Fill/overwrite gpt_realtime content.score from Qwen3-ASR transcripts.

Standard (same as open-source content eval):
  - agent text = agent_asr_qwen3.json text
  - empty ASR → score 0
  - merge-only into scores.json content block

Excludes active_silence. By default excludes interrupted_by_user
(use batch_content_eval_interrupted_opensource.py for that).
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
sys.path.insert(0, str(ROOT))

MODEL = "gpt_realtime"
EXCLUDE = {"active_silence", "dummy_freeze_smoke", "dummy_001"}
ASR_NAME = "agent_asr_qwen3.json"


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
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def find_manifest(trial_dir: Path) -> Path | None:
    meta: dict = {}
    mp = trial_dir / "session_meta.json"
    if mp.is_file():
        meta = json.loads(mp.read_text(encoding="utf-8"))
    tid = meta.get("trial_id") or trial_dir.name
    rel = trial_dir.relative_to(ROOT / "results" / MODEL)
    if len(rel.parts) < 2:
        return None
    scenario, category = rel.parts[0], rel.parts[1]
    tdir = ROOT / "data" / scenario / category / "trials"
    if not tdir.is_dir():
        return None
    for name in (tid, trial_dir.name, trial_dir.name.removesuffix("_en")):
        p = tdir / f"{name}.json"
        if p.is_file():
            return p
    for p in tdir.glob("*.json"):
        try:
            if json.loads(p.read_text(encoding="utf-8")).get("trial_id") == tid:
                return p
        except Exception:
            continue
    return None


def already_asr_scored(scores_path: Path, *, force: bool) -> bool:
    if force or not scores_path.is_file():
        return False
    try:
        d = json.loads(scores_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    c = d.get("content") or {}
    return (
        c.get("score") is not None
        and c.get("agent_text_source") == "qwen3_asr"
        and bool(c.get("available"))
    )


def collect_jobs(*, force: bool, include_interrupted: bool) -> list[dict]:
    jobs: list[dict] = []
    base = ROOT / "results" / MODEL
    for asr_path in sorted(base.rglob(ASR_NAME)):
        trial_dir = asr_path.parent
        rel = trial_dir.relative_to(base)
        if not rel.parts:
            continue
        scenario = rel.parts[0]
        if scenario in EXCLUDE or scenario.startswith("dummy"):
            continue
        if not include_interrupted and scenario == "interrupted_by_user":
            continue
        scores_path = trial_dir / "scores.json"
        if already_asr_scored(scores_path, force=force):
            continue
        try:
            asr = json.loads(asr_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        # empty text is valid → score 0
        agent_text = (asr.get("text") or "").strip()
        if asr.get("ok") is False and not agent_text:
            # ASR failed with no text — skip (retry ASR first)
            continue
        manifest = find_manifest(trial_dir)
        if manifest is None:
            continue
        jobs.append(
            {
                "trial_dir": trial_dir,
                "scores_path": scores_path,
                "manifest": manifest,
                "agent_text": agent_text,
                "scenario": scenario,
            }
        )
    return jobs


async def score_one(judge, job: dict) -> object:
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
    return await judge.evaluate(req)


def merge_scores(job: dict, content_result) -> None:
    scores_path: Path = job["scores_path"]
    if scores_path.is_file():
        try:
            doc = json.loads(scores_path.read_text(encoding="utf-8"))
        except Exception:
            doc = {}
    else:
        doc = {}
    meta: dict = {}
    mp = job["trial_dir"] / "session_meta.json"
    if mp.is_file():
        meta = json.loads(mp.read_text(encoding="utf-8"))
    doc.setdefault("trial_id", meta.get("trial_id") or job["trial_dir"].name)
    doc.setdefault("model_name", MODEL)
    doc["content"] = json.loads(content_result.model_dump_json())
    doc["content"]["agent_text_source"] = "qwen3_asr"
    scores_path.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


async def run_batch(jobs: list[dict], *, workers: int) -> int:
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

    sem = asyncio.Semaphore(max(1, workers))
    ok = err = 0
    t0 = time.time()
    progress = ROOT / ".cache" / "logs" / "batch_gpt_content_asr.progress.json"
    progress.parent.mkdir(parents=True, exist_ok=True)
    log_path = ROOT / ".cache" / "logs" / "batch_gpt_content_asr.log"
    log_f = log_path.open("a", encoding="utf-8")

    async def _wrapped(job: dict) -> None:
        nonlocal ok, err
        async with sem:
            try:
                res = await score_one(judge, job)
                if not res.available or res.score is None:
                    err += 1
                    msg = (
                        f"FAIL {job['trial_dir'].relative_to(ROOT)}: "
                        f"{(res.rationale or '')[:200]}"
                    )
                    print(msg, flush=True)
                    log_f.write(msg + "\n")
                    return
                merge_scores(job, res)
                ok += 1
                log_f.write(
                    f"OK {job['trial_dir'].relative_to(ROOT)} score={res.score}\n"
                )
            except Exception as exc:
                err += 1
                msg = f"ERR {job['trial_dir'].name}: {exc}"
                print(msg, flush=True)
                log_f.write(msg + "\n")

    n = len(jobs)
    print(
        f"scoring n={n} workers={workers} model={judge.model} base={judge.base_url}",
        flush=True,
    )
    tasks = [asyncio.create_task(_wrapped(j)) for j in jobs]
    done = 0
    for fut in asyncio.as_completed(tasks):
        await fut
        done += 1
        if done % 20 == 0 or done == n:
            elapsed = time.time() - t0
            rate = done / elapsed if elapsed > 0 else 0
            line = f"[{done}/{n}] ok={ok} err={err} {rate:.2f}/s"
            print(line, flush=True)
            progress.write_text(
                json.dumps(
                    {
                        "done": done,
                        "n": n,
                        "ok": ok,
                        "err": err,
                        "rate": rate,
                        "elapsed_s": elapsed,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            log_f.flush()

    log_f.close()
    print(f"DONE ok={ok} err={err} elapsed={time.time()-t0:.1f}s log={log_path}")
    return 0 if err == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing content (including wrong model_transcript)",
    )
    ap.add_argument(
        "--include-interrupted",
        action="store_true",
        help="Also score interrupted with full ASR (prefer specialized script)",
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    jobs = collect_jobs(
        force=args.force,
        include_interrupted=args.include_interrupted,
    )
    if args.limit > 0:
        jobs = jobs[: args.limit]

    from collections import Counter

    by_sc = Counter(j["scenario"] for j in jobs)
    empty = sum(1 for j in jobs if not j["agent_text"])
    print(f"pending={len(jobs)} by_scenario={dict(by_sc)} empty_asr={empty}")
    if args.dry_run:
        for j in jobs[:15]:
            print(
                " ",
                j["trial_dir"].relative_to(ROOT),
                f"asr_len={len(j['agent_text'])}",
            )
        return 0
    return asyncio.run(run_batch(jobs, workers=args.workers))


if __name__ == "__main__":
    raise SystemExit(main())
