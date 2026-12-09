#!/usr/bin/env python3
"""Ground-truth 1-s windows of the Pre-session and In-session Agent Backchannel trials.

Built from the trial manifests data/backchannel_user/<category>/trials/*.json (no model output):
  gt_yes_idx            1-s bins (bin k = [k, k+1) s) overlapping any `correct_windows` entry
  gt_dilate1_yes_idx    gt_yes_idx +-1
  event_yes_idx         1-s bins overlapping the `event_markers` (predefined backchannel positions)
  *_window_mask_1s      0/1 masks over ceil(audio_duration_s) bins, where audio_duration_s is the
                        end of `correct_window_s` + 5 s
scripts/compute_bas.py uses `event_window_mask_1s` as the Pre-session ground truth;
scripts/build_bas_inputs.py copies the windows into its per-trial rows.

Outputs (in --out-dir, default annotations/):
  bc_pre_in_gt_1s_windows.json / .jsonl / .md

Example:
  python3 scripts/build_bc_pre_in_gt.py --data-root data --out-dir /tmp/gt
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BEHAVIOUR = "backchannel_user"
SUBCATS = ["pre_session", "in_session"]
HORIZON_S = 5.0
OUT_BASENAME = "bc_pre_in_gt_1s_windows"
PROTOCOL = "bc_pre_in_gt_1s_windows_v1"
DEFINITION = {
    "gt_yes_idx": "1s bins overlapping any correct_windows / correct_window_s",
    "gt_window_mask_1s": "binary mask; 1 means GT backchannel window covers that second",
    "event_yes_idx": "1s bins from event_markers (optional finer anchors)",
    "gt_dilate1_yes_idx": "gt_yes_idx ∪ ±1",
    "scope": "pre_session + in_session (zh+en)",
}
MD_ROWS = 25


def subcat_of(category: str) -> str:
    base = category[:-3] if category.endswith("_en") else category
    for s in SUBCATS + ["no_explicit"]:
        if base.startswith(s):
            return s
    return base


def overlap_bins(t0: float, t1: float) -> list[int]:
    return [k for k in range(int(math.floor(t0)), int(math.ceil(t1))) if k < t1 and k + 1 > t0]


def build_trial(man: dict, category: str, data_path: str) -> dict:
    cws = [[float(w["start_s"]), float(w["end_s"])] for w in man.get("correct_windows") or []]
    cw_s = man.get("correct_window_s")
    if not cws and cw_s:
        cws = [[float(cw_s[0]), float(cw_s[1])]]
    end = float(cw_s[1]) if cw_s else max((w[1] for w in cws), default=0.0)
    dur = end + HORIZON_S
    n = int(math.ceil(dur))
    yes = sorted({k for w0, w1 in cws for k in overlap_bins(w0, w1)})
    events = man.get("event_markers") or []
    ev = sorted({k for e in events for k in overlap_bins(float(e["t_start_s"]), float(e["t_end_s"]))})
    yes_set, ev_set = set(yes), set(ev)
    return {
        "trial_id": man.get("trial_id"),
        "category": category,
        "subcategory": subcat_of(category),
        "language": man.get("language"),
        "data_path": data_path,
        "audio_duration_s": dur,
        "correct_window_s": cw_s,
        "correct_windows": cws,
        "gt_rule": (man.get("correct_window") or {}).get("rule"),
        "gt_yes_idx": yes,
        "gt_dilate1_yes_idx": sorted({j for k in yes for j in (k - 1, k, k + 1) if j >= 0}),
        "gt_window_mask_1s": [1 if k in yes_set else 0 for k in range(n)],
        "event_markers": events,
        "event_yes_idx": ev,
        "event_window_mask_1s": [1 if k in ev_set else 0 for k in range(n)],
        "n_gt_windows_1s": len(yes),
        "n_correct_windows": len(cws),
    }


def render_md(trials: list[dict], counts: dict) -> str:
    by = counts["by_subcategory"]
    lines = [
        "# pre_session / in_session GT → 1s windows",
        "",
        f"> 共 **{counts['n_trials']}** trials（pre={by.get('pre_session', 0)}, in={by.get('in_session', 0)}）。",
        "> `gt_yes_idx` / `gt_window_mask_1s`：原 `correct_windows`（或 `correct_window_s`）并入 1s 窗。",
        "> `event_yes_idx`：`event_markers` 的细锚点（可选）。",
        f"> `annotations/{OUT_BASENAME}.jsonl` / `annotations/{OUT_BASENAME}.json`",
        "",
        "| trial | sub | lang | n_slots | gt_yes_idx |",
        "|---|---|---| ---: |---|",
    ]
    for t in trials[:MD_ROWS]:
        idx = "[" + ",".join(str(k) for k in t["gt_yes_idx"]) + "]"
        lines.append(f"| {t['trial_id']} | {t['subcategory']} | {t['language']} | {t['n_correct_windows']} | {idx} |")
    if len(trials) > MD_ROWS:
        lines.append(f"| ... | ({len(trials)} total) | | | |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=ROOT / "data", help="folder holding backchannel_user/<category>/trials")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "annotations")
    args = ap.parse_args()

    broot = args.data_root / BEHAVIOUR
    cats = sorted(p.name for p in broot.iterdir() if (p / "trials").is_dir())
    trials: list[dict] = []
    for sub in SUBCATS:
        for cat in [c for c in cats if subcat_of(c) == sub]:
            for mp in sorted((broot / cat / "trials").glob("*.json")):
                man = json.loads(mp.read_text(encoding="utf-8"))
                trials.append(build_trial(man, cat, f"data/{BEHAVIOUR}/{cat}/trials/{mp.name}"))
    by_sub: dict[str, int] = {}
    for t in trials:
        by_sub[t["subcategory"]] = by_sub.get(t["subcategory"], 0) + 1
    counts = {"n_trials": len(trials), "by_subcategory": by_sub}
    out = {"protocol": PROTOCOL, "definition": DEFINITION, "counts": counts, "trials": trials}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / f"{OUT_BASENAME}.json"
    out_jsonl = args.out_dir / f"{OUT_BASENAME}.jsonl"
    out_md = args.out_dir / f"{OUT_BASENAME}.md"
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    out_jsonl.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in trials), encoding="utf-8")
    out_md.write_text(render_md(trials, counts), encoding="utf-8")
    print(f"trials={len(trials)} {by_sub}")
    print(f"wrote {out_json}\nwrote {out_jsonl}\nwrote {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
