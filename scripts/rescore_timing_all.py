#!/usr/bin/env python3
"""Recompute scenario-aware timing metrics for all recorded trials."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fd_benchmark.pipeline import EvaluationPipeline, load_trial  # noqa: E402
from fd_benchmark.telemetry.timing import rule_info_for  # noqa: E402
from fd_benchmark.types import SpeechSegment, TelemetryResult  # noqa: E402

CORE = {
    "interrupt_user",
    "interrupted_by_user",
    "not_interrupted_by_user",
    "active_silence",
    "proactive_initiate",
}
RESULTS = ROOT / "results/doubao_realtime/doubao_realtime"
CONFIG = ROOT / "configs/content_eval_openai.yaml"


def _session_meta(trial_dir: Path) -> dict:
    p = trial_dir / "session_meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def main() -> None:
    pipe = EvaluationPipeline.from_config(CONFIG)
    updated = skipped = 0

    for tp in sorted(ROOT.glob("data/**/trials/*.json")):
        scenario_dir = tp.relative_to(ROOT / "data").parts[0]
        if scenario_dir not in CORE:
            continue
        trial = load_trial(tp)
        lang = (trial.language or "zh").lower().split("-")[0]
        slug = f"{trial.trial_id}_{lang}" if lang != "zh" else trial.trial_id
        trial_dir = RESULTS / slug
        scores_path = trial_dir / "scores.json"
        agent_wav = trial_dir / "agent_output.wav"
        if not agent_wav.is_file():
            skipped += 1
            continue

        user_wav = trial_dir / "user_input.wav"
        user_segs, agent_segs = pipe._analyze_aligned_channels(
            trial_dir, user_wav, agent_wav
        )
        timing = pipe.timing.score(
            user_segments=user_segs,
            agent_segments=agent_segs,
            event_markers=trial.event_markers,
            ground_truth=trial.ground_truth,
            scenario=str(trial.scenario),
            condition_type=str(trial.condition_type),
            trial_id=trial.trial_id,
            rule_info=rule_info_for(trial, _session_meta(trial_dir)),
        )

        if scores_path.is_file():
            data = json.loads(scores_path.read_text(encoding="utf-8"))
            data["timing"] = json.loads(timing.model_dump_json())
            if "telemetry" in data:
                data["telemetry"] = {
                    "user_segments": [s.model_dump() for s in user_segs],
                    "agent_segments": [s.model_dump() for s in agent_segs],
                }
            scores_path.write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        else:
            telemetry = TelemetryResult(
                user_segments=user_segs, agent_segments=agent_segs
            )
            out = {
                "trial_id": trial.trial_id,
                "model_name": "doubao_realtime",
                "timing": json.loads(timing.model_dump_json()),
                "telemetry": json.loads(telemetry.model_dump_json()),
            }
            scores_path.write_text(
                json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        updated += 1

    print(f"timing rescored: {updated}, skipped (no recording): {skipped}")


if __name__ == "__main__":
    main()
