#!/usr/bin/env python3
"""Rescore interrupted_by_user: pause>0.5s OR GPT-4o semantic turn."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from fd_benchmark.pipeline import load_trial
from fd_benchmark.scoring.semantic_turn_judge import (
    SemanticTurnJudge,
    apply_semantic_judge_to_timing,
)
from fd_benchmark.types import SpeechSegment
from fd_benchmark.telemetry.timing import TimingScorer, rule_info_for


def _load_dotenv_local(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        if s.startswith("export "):
            s = s[len("export ") :]
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


async def _one(
    *,
    scores_path: Path,
    results_root: Path,
    scorer: TimingScorer,
    judge: SemanticTurnJudge,
    sem: asyncio.Semaphore,
    trial_index: dict[str, Path],
) -> tuple[str, str, bool, str]:
    async with sem:
        trial_dir = scores_path.parent
        try:
            model = scores_path.resolve().relative_to(results_root.resolve()).parts[0]
        except Exception:
            model = scores_path.parts[-5] if len(scores_path.parts) >= 5 else "unknown"
        meta_path = trial_dir / "session_meta.json"
        tele_path = trial_dir / "telemetry.json"
        old = json.loads(scores_path.read_text(encoding="utf-8"))
        meta = (
            json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.is_file()
            else {}
        )
        tele = (
            json.loads(tele_path.read_text(encoding="utf-8"))
            if tele_path.is_file()
            else (old.get("telemetry") or {})
        )
        tid = meta.get("trial_id") or old.get("trial_id") or trial_dir.name
        manifest = trial_index.get(tid)
        if manifest is None:
            return model, tid, False, "no_manifest"

        trial = load_trial(manifest)
        user = [SpeechSegment(**s) for s in (tele.get("user_segments") or [])]
        agent = [SpeechSegment(**s) for s in (tele.get("agent_segments") or [])]
        transcript = meta.get("agent_model_transcript") or ""
        timing = scorer.score(
            user,
            agent,
            trial.event_markers,
            trial.ground_truth,
            scenario=str(trial.scenario),
            condition_type=str(trial.condition_type),
            trial_id=trial.trial_id,
            agent_transcript=transcript,
            rule_info=rule_info_for(trial, meta),
        )
        if not timing.success and (timing.details or {}).get("semantic_judge_needed", True):
            span = (timing.details or {}).get("interrupt_span_s") or [0.0, 0.0]
            judge_result = await judge.judge(
                trial_id=trial.trial_id,
                language=trial.language,
                reference_transcript=trial.reference_transcript or "",
                agent_transcript=transcript,
                expected_agent_response=(
                    trial.ground_truth.expected_agent_response
                    if trial.ground_truth
                    else None
                ),
                interrupt_span_s=[float(span[0]), float(span[1])],
                user_segments=user,
                agent_segments=agent,
            )
            timing = apply_semantic_judge_to_timing(timing, judge_result)

        old["timing"] = timing.model_dump()
        scores_path.write_text(
            json.dumps(old, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        mode = (timing.details or {}).get("success_mode", "?")
        return model, tid, bool(timing.success), str(mode)


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--model", default="", help="Optional results/<model> filter")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    _load_dotenv_local(root / "configs" / "content_eval_openai.env.local")

    trial_index: dict[str, Path] = {}
    for p in (root / "data" / "interrupted_by_user").rglob("*.json"):
        if "/trials/" not in str(p):
            continue
        try:
            tid = json.loads(p.read_text(encoding="utf-8")).get("trial_id")
        except Exception:
            continue
        if tid:
            trial_index[str(tid)] = p

    score_paths = sorted(
        p.resolve()
        for p in (root / "results").rglob("scores.json")
        if "/interrupted_by_user/" in str(p)
    )
    if args.model:
        score_paths = [
            p
            for p in score_paths
            if p.relative_to((root / "results").resolve()).parts[0] == args.model
        ]
    if args.limit > 0:
        score_paths = score_paths[: args.limit]

    results_root = (root / "results").resolve()
    print(f"trials={len(trial_index)} scores={len(score_paths)} conc={args.concurrency}")
    print(
        f"judge model={os.environ.get('OPENAI_CONTENT_MODEL') or 'gpt-4o'} "
        f"base={os.environ.get('OPENAI_CONTENT_BASE_URL') or 'default'} "
        f"key_set={bool(os.environ.get('OPENAI_API_KEY'))}"
    )

    scorer = TimingScorer()
    judge = SemanticTurnJudge()
    sem = asyncio.Semaphore(max(1, args.concurrency))
    by = defaultdict(lambda: {"n": 0, "ok": 0})
    modes: Counter[str] = Counter()
    done = 0

    tasks = [
        _one(
            scores_path=p,
            results_root=results_root,
            scorer=scorer,
            judge=judge,
            sem=sem,
            trial_index=trial_index,
        )
        for p in score_paths
    ]
    for coro in asyncio.as_completed(tasks):
        try:
            model, tid, success, mode = await coro
        except Exception as e:
            print(f"ERR {e}")
            done += 1
            continue
        done += 1
        by[model]["n"] += 1
        if success:
            by[model]["ok"] += 1
        modes[mode] += 1
        if done % 50 == 0 or done == len(tasks):
            print(f"progress {done}/{len(tasks)}")

    print("DONE modes", dict(modes))
    for m in sorted(by):
        r = by[m]
        rate = 100.0 * r["ok"] / r["n"] if r["n"] else 0.0
        print(f"{m:22s} {r['ok']:4d}/{r['n']:4d} {rate:5.1f}%")


if __name__ == "__main__":
    asyncio.run(main())
