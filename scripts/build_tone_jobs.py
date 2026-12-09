#!/usr/bin/env python3
"""Job list for scripts/batch_anyaudio_tone_eval.py (tone part of Content 0-5).

One job per recorded trial (a trial folder with agent_output.wav) of the behaviours that have
Content: interrupt_user, interrupted_by_user, not_interrupted_by_user, proactive_initiate,
backchannel_user (Active Silence has no Content and no tone target). Each line is

  {"model": M, "suite": "<behaviour>/<category>", "trial_id": "<trial folder>",
   "agent_wav": "<absolute path of agent_output.wav>", "tone_target": "<manifest ground_truth.tone_target>"}

`model|suite|trial_id` is the resume key of batch_anyaudio_tone_eval.py; the scores.json next to
`agent_wav` receives the `anyaudio_tone` result. Trials whose manifest has no tone_target are
skipped and listed.

Example:
  python3 scripts/build_tone_jobs.py --models my_model --out outputs/anyaudio_tone_eval_jobs.jsonl
  python3 scripts/batch_anyaudio_tone_eval.py --jobs outputs/anyaudio_tone_eval_jobs.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import aggregate_delay_metrics as adm  # noqa: E402  (paper system list)

BEHAVIOURS = [
    "interrupt_user",
    "interrupted_by_user",
    "not_interrupted_by_user",
    "proactive_initiate",
    "backchannel_user",
]


def find_manifest(data_root: Path, behaviour: str, category: str, trial: str) -> Path | None:
    """Same lookup as aggregate_delay_metrics.load_manifest (trial folder, then without `_en`)."""
    cands = [trial] + ([trial[:-3]] if trial.endswith("_en") else [])
    for tid in cands:
        p = data_root / behaviour / category / "trials" / f"{tid}.json"
        if p.is_file():
            return p
        if category.endswith("_en"):
            p2 = data_root / behaviour / category[:-3] / "trials" / f"{tid}.json"
            if p2.is_file():
                return p2
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(adm.MODELS), help="results folder names (default: the 12 paper systems)")
    ap.add_argument("--results-root", type=Path, default=ROOT / "results")
    ap.add_argument("--data-root", type=Path, default=ROOT / "data", help="trial manifests: <behaviour>/<category>/trials/*.json")
    ap.add_argument("--behaviours", nargs="+", default=BEHAVIOURS)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs" / "anyaudio_tone_eval_jobs.jsonl")
    args = ap.parse_args()

    jobs: list[dict] = []
    no_manifest: list[str] = []
    no_tone: list[str] = []
    counts: Counter = Counter()
    for m in args.models:
        for b in args.behaviours:
            broot = args.results_root / m / b
            if not broot.is_dir():
                continue
            for wav in sorted(broot.rglob("agent_output.wav")):
                rel = wav.parent.relative_to(broot)
                if len(rel.parts) != 2:
                    continue
                category, trial = rel.parts
                mp = find_manifest(args.data_root, b, category, trial)
                if mp is None:
                    no_manifest.append(f"{m}/{b}/{category}/{trial}")
                    continue
                man = json.loads(mp.read_text(encoding="utf-8"))
                tone = ((man.get("ground_truth") or {}).get("tone_target") or "").strip()
                if not tone:
                    no_tone.append(f"{m}/{b}/{category}/{trial}")
                    continue
                jobs.append(
                    {
                        "model": m,
                        "suite": f"{b}/{category}",
                        "trial_id": trial,
                        "agent_wav": os.path.abspath(wav),
                        "tone_target": tone,
                    }
                )
                counts[(m, b)] += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(j, ensure_ascii=False) + "\n" for j in jobs), encoding="utf-8")
    for m in args.models:
        print(f"  {m}: " + "  ".join(f"{b}={counts[(m, b)]}" for b in args.behaviours))
    if no_manifest:
        print(f"warn: {len(no_manifest)} trials without a manifest, e.g. {no_manifest[:3]}", flush=True)
    if no_tone:
        print(f"warn: {len(no_tone)} trials without tone_target, e.g. {no_tone[:3]}", flush=True)
    print(f"jobs={len(jobs)}\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
