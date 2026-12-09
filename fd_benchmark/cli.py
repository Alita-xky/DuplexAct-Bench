from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import os

from fd_benchmark.pipeline import EvaluationPipeline, RunPhase, load_trial


def _load_env_local(config_path: Path) -> list[Path]:
    """Load ``<config>.env.local`` next to the config (``foo_bc_noidle.yaml`` also tries
    ``foo.env.local``): ``KEY=value`` / ``export KEY=value`` lines; variables already set in
    the environment win."""
    stem = config_path.stem
    names = [stem] + ([stem[: -len("_bc_noidle")]] if stem.endswith("_bc_noidle") else [])
    loaded = []
    for name in names:
        p = config_path.parent / f"{name}.env.local"
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            key, sep, val = line.partition("=")
            if not sep or not key.strip().isidentifier():
                continue
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
                val = val[1:-1]
            os.environ.setdefault(key.strip(), val)
        loaded.append(p)
    return loaded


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

    _load_env_local(config_path)
    pipeline = EvaluationPipeline.from_config(config_path)
    trial = load_trial(trial_path)
    result = asyncio.run(pipeline.run_trial(trial, phase=phase))

    print(json.dumps(json.loads(result.model_dump_json()), indent=2, ensure_ascii=False))
    print(f"\nResults written to: {result.paths['scores']}")


if __name__ == "__main__":
    main()
