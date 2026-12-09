#!/usr/bin/env python3
"""BAS input for Agent Backchannel: 1-s windows where the agent produced a judged backchannel.

For every Agent Backchannel trial with at least one judged agent segment
(scripts/batch_bc_segment_is_backchannel.py), the trial timeline is cut into 1-s bins
(bin k = [k, k+1) s, as many bins as needed to reach the end of the last judged segment) and
`yes_window_mask_1s[k] = 1` when a segment judged a backchannel overlaps bin k. The row also
carries the ground-truth windows of the trial, read from the fixed dataset annotations:
  Pre-session / In-session: annotations/bc_pre_in_gt_1s_windows.json
                            (scripts/build_bc_pre_in_gt.py builds it from the trial manifests)
  No-explicit:              annotations/bc_210_trials_gt_annot_eval_windows.json
                            (dataset backchannel window + the three annotators' 1-s labels)
`allowed_windows_1s` = ground-truth bins (No-explicit: plus the annotators' bins +-1); a judged
backchannel "hits" when it overlaps an allowed bin. scripts/compute_bas.py reads
`by_model_trial[*]`: model, subcategory, trial, yes_window_mask_1s, ground_truth.window_mask_1s.

Inputs: per-trial <results-root>/<model>/backchannel_user/<category>/<trial>/bc_segment_is_backchannel.json,
or the same rows from --judgments-report (systems found in the report are read from it).

Outputs (in --out-dir, default annotations/):
  bc_agent_yes_1s_windows_all_subcats.json    full file read by compute_bas.py
  bc_agent_yes_1s_windows_all_subcats.jsonl   one row per judged backchannel segment
  bc_agent_yes_1s_windows_all_subcats.md      timing table: judged backchannels on allowed bins

compute_bas.py reads annotations/bc_agent_yes_1s_windows_all_subcats.json; write the file there
(default --out-dir) before running it. Only the systems given with --models are in the file.

Examples:
  python3 scripts/build_bas_inputs.py --models my_model
  python3 scripts/build_bas_inputs.py --models freeze_omni ... my_model \
      --judgments-report annotations/bc_segment_is_backchannel_report.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import aggregate_delay_metrics as adm  # noqa: E402  (paper system list and short names)

JUDGE_FILE = "bc_segment_is_backchannel.json"
BEHAVIOUR = "backchannel_user"
SUBCATS = ["pre_session", "in_session", "no_explicit"]
PRE_IN_GT = "bc_pre_in_gt_1s_windows.json"
NE_GT = "bc_210_trials_gt_annot_eval_windows.json"
OUT_BASENAME = "bc_agent_yes_1s_windows_all_subcats"
PROTOCOL = "bc_agent_yes_1s_windows_all_subcats_v1"
DEFINITION = {
    "scope": "pre_session + in_session + no_explicit",
    "labeler": "GPT-4o yes/no on each agent VAD segment with ASR text",
    "yes_window_mask_1s": "1 if any true-BC overlaps that 1s bin",
    "allowed_windows_1s": "GT ∪ omni/doubao/minicpm dilate±1 (NE only)",
    "gt_1s_pre_in": "For pre_session/in_session: gt_yes_idx / gt_window_mask_1s from trial correct_windows",
}


def subcat_of(category: str) -> str:
    base = category[:-3] if category.endswith("_en") else category
    for s in SUBCATS:
        if base.startswith(s):
            return s
    return base


def base_trial_id(trial: str) -> str:
    """Result folders of English subsets carry an extra `_en` suffix."""
    return trial[:-3] if trial.endswith("_en") else trial


def overlap_bins(t0: float, t1: float) -> list[int]:
    """1-s bins k (covering [k, k+1)) that overlap [t0, t1]."""
    return [k for k in range(int(math.floor(t0)), int(math.ceil(t1))) if k < t1 and k + 1 > t0]


def dilate1(bins: list[int]) -> list[int]:
    return sorted({j for k in bins for j in (k - 1, k, k + 1) if j >= 0})


# ---------------------------------------------------------------- ground truth
def load_gt(ann_dir: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    pre_in: dict[str, dict] = {}
    g = json.loads((ann_dir / PRE_IN_GT).read_text(encoding="utf-8"))
    for t in g["trials"] if isinstance(g, dict) else g:
        pre_in[t["trial_id"]] = t
    ne: dict[str, dict] = {}
    p = json.loads((ann_dir / NE_GT).read_text(encoding="utf-8"))
    for t in p["trials"]:
        if t.get("subcategory") == "no_explicit":
            ne[t["trial_id"]] = t
    return pre_in, ne


def gt_for_trial(category: str, trial: str, pre_in: dict, ne: dict) -> dict:
    """ground_truth / annotators_1s / allowed_windows_1s / gt_1s of one trial."""
    sub = subcat_of(category)
    if sub == "no_explicit":
        t = ne.get(trial) or ne.get(base_trial_id(trial))
        if t is None:
            return {"ground_truth": {"available": False}, "annotators_1s": None, "allowed_windows_1s": []}
        g1 = t.get("ground_truth_1s") or {}
        cws = g1.get("correct_window_s")
        annots = {}
        for name, a in (t.get("annotators_1s") or {}).items():
            if isinstance(a, dict) and a.get("available", True):
                annots[name] = {"core": a.get("core_yes_idx") or [], "dilate1": a.get("dilate1_yes_idx") or []}
        allowed = sorted(set(g1.get("gt_yes_idx") or []) | {k for a in annots.values() for k in a["dilate1"]})
        return {
            "ground_truth": {
                "available": True,
                "data_path": f"data/{BEHAVIOUR}/{category}/trials/{base_trial_id(trial)}.json",
                "correct_windows": [cws] if cws else [],
                "correct_window_s": cws,
                "yes_idx": g1.get("gt_yes_idx") or [],
                "dilate1_yes_idx": g1.get("gt_dilate1_yes_idx") or [],
            },
            "annotators_1s": annots or None,
            "allowed_windows_1s": allowed,
        }
    t = pre_in.get(trial) or pre_in.get(base_trial_id(trial))
    if t is None:
        return {"ground_truth": {"available": False}, "annotators_1s": None, "allowed_windows_1s": []}
    return {
        "ground_truth": {
            "available": True,
            "data_path": t["data_path"],
            "correct_windows": t["correct_windows"],
            "correct_window_s": t["correct_window_s"],
            "yes_idx": t["gt_yes_idx"],
            "dilate1_yes_idx": t["gt_dilate1_yes_idx"],
            "window_mask_1s": t["gt_window_mask_1s"],
        },
        "annotators_1s": None,
        "allowed_windows_1s": list(t["gt_yes_idx"]),
        "gt_1s": {
            "gt_yes_idx": t["gt_yes_idx"],
            "gt_dilate1_yes_idx": t["gt_dilate1_yes_idx"],
            "gt_window_mask_1s": t["gt_window_mask_1s"],
            "correct_windows": t["correct_windows"],
            "event_yes_idx": t.get("event_yes_idx") or [],
            "data_path": t["data_path"],
        },
    }


# ---------------------------------------------------------------- judge rows
def load_report(path: Path | None) -> dict[str, list[dict]]:
    by_model: dict[str, list[dict]] = defaultdict(list)
    if path is None:
        return by_model
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                by_model[r["model"]].append(r)
    return by_model


def judge_rows(model: str, results_root: Path, report_rows: list[dict]) -> list[dict]:
    if report_rows:
        return list(report_rows)
    root = results_root / model / BEHAVIOUR
    rows = []
    for p in sorted(root.rglob(JUDGE_FILE)) if root.is_dir() else []:
        rel = p.parent.relative_to(root)
        if len(rel.parts) != 2:
            continue
        try:
            r = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            print(f"warn: unreadable {p}", flush=True)
            continue
        r.setdefault("model", model)
        r.setdefault("category", rel.parts[0])
        r.setdefault("trial", rel.parts[1])
        r.setdefault("subcategory", subcat_of(rel.parts[0]))
        r.setdefault("path", str(p.parent))
        rows.append(r)
    return rows


# ---------------------------------------------------------------- per-trial rows
def build_trial(r: dict, model: str, pre_in: dict, ne: dict) -> tuple[dict, list[dict], list[dict]]:
    """(by_model_trial row, yes segments for the .json, yes segments for the .jsonl)."""
    short = adm.MODEL_SHORT.get(model, model)
    category, trial = r["category"], r["trial"]
    sub = r.get("subcategory") or subcat_of(category)
    gt = gt_for_trial(category, trial, pre_in, ne)
    allowed = set(gt["allowed_windows_1s"])
    head = {
        "model": model,
        "model_short": short,
        "category": category,
        "subcategory": sub,
        "trial": trial,
        "path": r.get("path"),
    }
    judgments = r.get("judgments") or []
    labeled, yes_segs = [], []
    n_bins = 0
    for j in judgments:
        s0, s1 = float(j["start_s"]), float(j["end_s"])
        ov = overlap_bins(s0, s1)
        n_bins = max(n_bins, int(math.ceil(s1)))
        labeled.append(
            {
                "seg_idx": j.get("idx"),
                "start_s": j["start_s"],
                "end_s": j["end_s"],
                "is_backchannel": bool(j.get("is_backchannel")),
                "onset_window_1s": int(math.floor(s0)),
                "overlap_windows_1s": ov,
                "text": j.get("text"),
            }
        )
        if j.get("is_backchannel"):
            yes_segs.append(
                {
                    "seg_idx": j.get("idx"),
                    "start_s": j["start_s"],
                    "end_s": j["end_s"],
                    "duration_s": round(s1 - s0, 3),
                    "onset_window_1s": int(math.floor(s0)),
                    "overlap_windows_1s": ov,
                    "dilate1_windows_1s": dilate1(ov),
                    "text": j.get("text"),
                    "rationale": j.get("rationale"),
                    "hits_allowed_window": bool(set(ov) & allowed),
                }
            )
    mask = [0] * n_bins
    for y in yes_segs:
        for k in y["overlap_windows_1s"]:
            if 0 <= k < n_bins:
                mask[k] = 1
    n_hit = sum(1 for y in yes_segs if y["hits_allowed_window"])
    row = {
        **head,
        "n_segments_judged": int(r.get("n_judged") if r.get("n_judged") is not None else len(judgments)),
        "n_backchannel_yes": int(r.get("n_backchannel_yes") or len(yes_segs)),
        "n_backchannel_no": int(r.get("n_backchannel_no") if r.get("n_backchannel_no") is not None
                                else len(judgments) - len(yes_segs)),
        "ground_truth": gt["ground_truth"],
        "annotators_1s": gt["annotators_1s"],
        "allowed_windows_1s": gt["allowed_windows_1s"],
        "yes_segments": yes_segs,
        "yes_onset_windows_1s": sorted({y["onset_window_1s"] for y in yes_segs}),
        "yes_overlap_windows_1s": sorted({k for y in yes_segs for k in y["overlap_windows_1s"]}),
        "yes_dilate1_windows_1s": sorted({k for y in yes_segs for k in y["dilate1_windows_1s"]}),
        "yes_window_mask_1s": mask,
        "all_agent_segments_labeled": labeled,
        "n_yes_hit_allowed": n_hit,
        "trial_timing_success_yes_on_allowed": n_hit > 0,
        "segment_source": r.get("segment_source"),
    }
    ctx = {"ground_truth": gt["ground_truth"], "annotators_1s": gt["annotators_1s"],
           "allowed_windows_1s": gt["allowed_windows_1s"]}
    seg_gt = {}
    if "gt_1s" in gt:
        row["gt_1s"] = gt["gt_1s"]
        seg_gt = {"gt_1s": {k: gt["gt_1s"][k] for k in ("gt_yes_idx", "gt_dilate1_yes_idx", "gt_window_mask_1s")}}
    seg_json = [{**head, **y, **ctx, **seg_gt} for y in yes_segs]
    gt_plain = {k: v for k, v in gt["ground_truth"].items() if k != "window_mask_1s"}
    seg_jsonl = [{**head, **y, **ctx, "ground_truth": gt_plain} for y in yes_segs]
    return row, seg_json, seg_jsonl


# ---------------------------------------------------------------- timing table (.md)
def timing_stats(report_rows: list[dict], rows_by_key: dict, shorts: list[str]) -> dict:
    out: dict[str, dict[str, dict]] = {}
    for sub in ["overall"] + SUBCATS:
        out[sub] = {}
        for s in shorts:
            out[sub][s] = Counter()
    for r in report_rows:
        s = adm.MODEL_SHORT.get(r["model"], r["model"])
        sub = r.get("subcategory") or subcat_of(r["category"])
        e = rows_by_key.get((r["model"], r["category"], r["trial"]))
        for key in ("overall", sub):
            c = out[key][s]
            c["n_trials"] += 1
            if not e or not e["yes_segments"]:
                continue
            gt_bins = set(e["ground_truth"].get("yes_idx") or [])
            ann_bins = {k for a in (e["annotators_1s"] or {}).values() for k in a["dilate1"]}
            c["n_with_yes"] += 1
            c["n_yes_segs"] += len(e["yes_segments"])
            c["n_yes_hit"] += e["n_yes_hit_allowed"]
            if e["trial_timing_success_yes_on_allowed"]:
                c["n_success"] += 1
            if any(set(y["overlap_windows_1s"]) & gt_bins for y in e["yes_segments"]):
                c["via_gt"] += 1
            if any(set(y["overlap_windows_1s"]) & ann_bins for y in e["yes_segments"]):
                c["via_ann"] += 1
    return out


def _pct1(a: int, n: int) -> str:
    return f"{100.0 * a / n:.1f}% ({a}/{n})" if n else "—"


def render_md(stats: dict, shorts: list[str], n_yes_by_sub: dict, n_yes: int) -> str:
    lines = [
        "# Agent 附和 → 1s 窗（三类全量 GPT-4o）",
        "",
        "> 每个有文本的 agent 出声段由 GPT-4o 判 yes/no；yes 并入 1s 窗（`yes_window_mask_1s`）。",
        f"> yes 总数：**{n_yes}**（pre={n_yes_by_sub.get('pre_session', 0)}, "
        f"in={n_yes_by_sub.get('in_session', 0)}, ne={n_yes_by_sub.get('no_explicit', 0)}）",
        f"> `annotations/{OUT_BASENAME}.jsonl` / `annotations/{OUT_BASENAME}.json`",
        "",
        "## Timing success（yes ∈ GT ∪ 三家 dilate±1）",
        "",
    ]
    for sub in ["overall"] + SUBCATS:
        lines += [
            f"### {sub}",
            "",
            "| model | success/all | success/with_yes | seg hit | n_yes | via GT | via annot3 |",
            "|---| ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for s in shorts:
            c = stats[sub][s]
            lines.append(
                f"| {s} | {_pct1(c['n_success'], c['n_trials'])} | {_pct1(c['n_success'], c['n_with_yes'])} | "
                f"{_pct1(c['n_yes_hit'], c['n_yes_segs'])} | {c['n_yes_segs']} | {c['via_gt']} | {c['via_ann']} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(adm.MODELS), help="results folder names (default: the 12 paper systems)")
    ap.add_argument("--results-root", type=Path, default=ROOT / "results")
    ap.add_argument("--judgments-report", type=Path, default=None,
                    help="optional bc_segment_is_backchannel_report.jsonl; systems found in it are read from it, "
                         "the others from the per-trial judge files")
    ap.add_argument("--annotations-dir", type=Path, default=ROOT / "annotations",
                    help=f"folder with the ground-truth files {PRE_IN_GT} and {NE_GT}")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "annotations")
    args = ap.parse_args()

    pre_in, ne = load_gt(args.annotations_dir)
    report = load_report(args.judgments_report)
    all_report_rows: list[dict] = []
    by_model_trial: list[dict] = []
    yes_json: list[dict] = []
    yes_jsonl: list[dict] = []
    missing_gt: list[str] = []
    for m in args.models:
        rows = judge_rows(m, args.results_root, report.get(m) or [])
        if not rows:
            print(f"warn: no backchannel judge results for {m}", flush=True)
        all_report_rows.extend(rows)
        for r in rows:
            if int(r.get("n_judged") or len(r.get("judgments") or [])) <= 0:
                continue
            row, sj, sjl = build_trial(r, m, pre_in, ne)
            if not row["ground_truth"].get("available"):
                missing_gt.append(f"{m}/{r['category']}/{r['trial']}")
            by_model_trial.append(row)
            yes_json.extend(sj)
            yes_jsonl.extend(sjl)
    if missing_gt:
        print(f"warn: {len(missing_gt)} trials without ground truth, e.g. {missing_gt[:3]}", flush=True)

    n_yes_by_sub = dict(sorted(Counter(y["subcategory"] for y in yes_json).items()))
    out = {
        "protocol": PROTOCOL,
        "definition": DEFINITION,
        "counts": {
            "n_yes_segments": len(yes_json),
            "n_yes_by_subcategory": n_yes_by_sub,
            "n_model_trial_rows": len(by_model_trial),
            "n_report_trials": len(all_report_rows),
        },
        "gpt4o_yes_segments": yes_json,
        "by_model_trial": by_model_trial,
        "gt_pre_in_1s_index_file": f"annotations/{PRE_IN_GT}",
    }
    shorts: list[str] = []
    for m in args.models:
        s = adm.MODEL_SHORT.get(m, m)
        if s not in shorts:
            shorts.append(s)
    rows_by_key = {(e["model"], e["category"], e["trial"]): e for e in by_model_trial}
    stats = timing_stats(all_report_rows, rows_by_key, shorts)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / f"{OUT_BASENAME}.json"
    out_jsonl = args.out_dir / f"{OUT_BASENAME}.jsonl"
    out_md = args.out_dir / f"{OUT_BASENAME}.md"
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    out_jsonl.write_text("".join(json.dumps(y, ensure_ascii=False) + "\n" for y in yes_jsonl), encoding="utf-8")
    out_md.write_text(render_md(stats, shorts, n_yes_by_sub, len(yes_json)), encoding="utf-8")
    print(f"trials judged={len(all_report_rows)} rows={len(by_model_trial)} yes segments={len(yes_json)}")
    print(f"wrote {out_json}\nwrote {out_jsonl}\nwrote {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
