#!/usr/bin/env python3
"""Write a trial list for scripts/batch_model_from_list.sh (release addition).

    python3 scripts/make_trial_list.py --per-subset 3 --lang en > .cache/subset_en.txt
    python3 scripts/make_trial_list.py --behaviours backchannel_user > .cache/bc_all.txt

One trial manifest path per line (relative to the repository root), sampled reproducibly per
subset (data/<behaviour>/<subset>/trials/*.json). Agent Backchannel trials (backchannel_user/...)
are recorded with the *_bc_noidle config of a system, all other behaviours with the main config,
so keep them in separate lists (--behaviours / --exclude-behaviours).
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BEHAVIOURS = ["active_silence", "backchannel_user", "interrupt_user", "interrupted_by_user",
              "not_interrupted_by_user", "proactive_initiate"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--per-subset", type=int, default=0, help="trials per subset (0 = all)")
    ap.add_argument("--lang", choices=["en", "zh", "all"], default="all")
    ap.add_argument("--behaviours", nargs="*", default=None)
    ap.add_argument("--exclude-behaviours", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args()
    wanted = args.behaviours or BEHAVIOURS
    rng = random.Random(args.seed)
    n = 0
    for beh in wanted:
        if beh in args.exclude_behaviours:
            continue
        for subset_dir in sorted((args.data / beh).glob("*/trials")):
            subset = subset_dir.parent.name
            lang = "en" if subset.endswith("_en") else "zh"
            if args.lang != "all" and lang != args.lang:
                continue
            trials = sorted(subset_dir.glob("*.json"))
            if args.per_subset and len(trials) > args.per_subset:
                trials = sorted(rng.sample(trials, args.per_subset))
            for t in trials:
                try:
                    print(t.resolve().relative_to(ROOT))
                except ValueError:
                    print(t.resolve())
                n += 1
    print(f"{n} trials", file=sys.stderr)
    return 0 if n else 1


if __name__ == "__main__":
    raise SystemExit(main())
