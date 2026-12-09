from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from fd_benchmark.pipeline import EvaluationPipeline, RunPhase, load_trial


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full-duplex evaluation pipeline")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML config",
    )
    parser.add_argument(
        "--trial",
        type=Path,
        required=True,
        help="Path to trial manifest JSON",
    )
    parser.add_argument(
        "--record-only",
        action="store_true",
        help="Phase A: record wav only (no scoring)",
    )
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Phase B: score from existing recording",
    )
    args = parser.parse_args()

    config_path = args.config
    if not config_path.is_absolute():
        config_path = Path.cwd() / config_path

    trial_path = args.trial
    if not trial_path.is_absolute():
        trial_path = Path.cwd() / trial_path

    if args.record_only and args.score_only:
        parser.error("Use only one of --record-only or --score-only")

    phase = RunPhase.FULL
    if args.record_only:
        phase = RunPhase.RECORD
    elif args.score_only:
        phase = RunPhase.SCORE

    pipeline = EvaluationPipeline.from_config(config_path)
    trial = load_trial(trial_path)
    result = asyncio.run(pipeline.run_trial(trial, phase=phase))

    print(json.dumps(json.loads(result.model_dump_json()), indent=2, ensure_ascii=False))
    print(f"\nResults written to: {result.paths['scores']}")


if __name__ == "__main__":
    main()
