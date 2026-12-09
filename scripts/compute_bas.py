#!/usr/bin/env python3
"""Backchannel Alignment Score (BAS) per system (paper Sec. 2.2.2, Table 3).

BAS = integral of min(q_M, q_ref) / integral of max(q_M, q_ref), after Gaussian smoothing
(sigma = 1.0 s) of 1-s window maps. BAS is reported separately; it does not enter BCR.

Reference map q_ref:
  - Pre-session / In-session: windows overlapping the predefined backchannel positions
    (event_window_mask_1s in annotations/bc_pre_in_gt_1s_windows.json);
  - No-explicit: windows overlapping the dataset-provided backchannels of the clip
    (annotations/bc_ne_opportunity_observed.jsonl), combined by a per-window maximum with the
    mean of the three annotators' maps (annotations/bc_210_trials_gt_annot_eval_windows.json).
System map q_M: annotations/bc_agent_yes_1s_windows_all_subcats.json (scripts/build_bas_inputs.py).

usage: python3 scripts/compute_bas.py [--out DIR]     (default outputs/bas)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANN = ROOT / "annotations"
OUT = ROOT / "outputs" / "bas"
SIGMA = 1.0

MODEL_MAP = {
    "freeze_omni": "Freeze-Omni",
    "minicpm_o_zh_en": "MiniCPM-o 4.5",
    "moshi": "Moshi",
    "personaplex": "PersonaPlex",
    "vita": "VITA-1.5",
    "raon_speechchat": "Raon-SpeechChat",
    "duplex_cascade": "DuplexCascade",
    "nemotron_voicechat": "Nemotron 3 VoiceChat",
    "qwen_omni_realtime": "Qwen3.5-Omni",
    "grok_voice": "Grok Voice",
    "gpt_realtime": "GPT Realtime 2.1",
    "gemini_live": "Gemini 2.5 Native Audio",
}



def gauss_smooth(mask: list[float], sigma: float = SIGMA) -> list[float]:
    n = len(mask)
    if n == 0 or sigma <= 0:
        return list(mask)
    radius = max(1, int(math.ceil(3 * sigma)))
    kernel = [math.exp(-0.5 * (i / sigma) ** 2) for i in range(-radius, radius + 1)]
    z = sum(kernel) or 1.0
    kernel = [k / z for k in kernel]
    out = []
    for t in range(n):
        s = 0.0
        for j, k in enumerate(kernel):
            tt = t + (j - radius)
            if 0 <= tt < n:
                s += k * mask[tt]
        out.append(s)
    return out


def bas(q_m: list[float], q_ref: list[float]) -> float | None:
    n = min(len(q_m), len(q_ref))
    if n == 0:
        return None
    num = sum(min(q_m[i], q_ref[i]) for i in range(n))
    den = sum(max(q_m[i], q_ref[i]) for i in range(n))
    if den <= 1e-12:
        return None
    return num / den


def pad(m: list[float], n: int) -> list[float]:
    m = [float(x) for x in m]
    if len(m) < n:
        m = m + [0.0] * (n - len(m))
    return m[:n]


def mask_from_idx(idxs: list[int], n: int) -> list[float]:
    m = [0.0] * n
    for i in idxs or []:
        if 0 <= int(i) < n:
            m[int(i)] = 1.0
    return m


def windows_to_mask(windows: list[list[float]], n: int) -> list[float]:
    """1-s bin k (covering [k, k+1)) is positive if it overlaps any window."""
    m = [0.0] * n
    for w0, w1 in windows:
        for k in range(max(0, int(math.floor(w0))), min(n, int(math.ceil(w1)))):
            if k < w1 and k + 1 > w0:
                m[k] = 1.0
    return m


def load_paper_gt() -> tuple[dict[str, list[float]], dict[str, list[list[float]]]]:
    """Pre-session event masks by trial id, and No-explicit windows (primary + extras)."""
    pre = {}
    g = json.loads((ANN / "bc_pre_in_gt_1s_windows.json").read_text())
    for r in (g["trials"] if isinstance(g, dict) and "trials" in g else g):
        if r.get("subcategory") == "pre_session" and r.get("event_window_mask_1s"):
            pre[r["trial_id"]] = [float(x) for x in r["event_window_mask_1s"]]
    ne = {}
    for line in (ANN / "bc_ne_opportunity_observed.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        opps = [o["primary"]] + list(o.get("extras") or [])
        ne[o["primary"]["trial_id"]] = [list(map(float, x["window"])) for x in opps if x.get("window")]
    return pre, ne


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pre_gt, ne_gt = load_paper_gt()
    agent = json.loads((ANN / "bc_agent_yes_1s_windows_all_subcats.json").read_text())
    pack210 = json.loads((ANN / "bc_210_trials_gt_annot_eval_windows.json").read_text())

    # NE annotator maps from 210 pack
    ne_annot: dict[str, dict] = {}
    for t in pack210["trials"]:
        if t.get("subcategory") != "no_explicit":
            continue
        tid = t["trial_id"]
        gt = t.get("ground_truth_1s") or {}
        gt_mask = [float(x) for x in (gt.get("gt_window_mask_1s") or [])]
        base_id = tid[:-3] if tid.endswith("_en") and tid.count("_en") > 1 else tid
        wins = ne_gt.get(tid) or ne_gt.get(base_id)
        if wins is None:
            raise KeyError(f"no dataset backchannels for No-explicit trial {tid}")
        gt_mask = windows_to_mask(wins, len(gt_mask))
        annots = t.get("annotators_1s") or {}
        ne_annot[tid] = {"gt_mask": gt_mask, "annots": annots, "n": len(gt_mask)}

    rows = []
    per_model: dict[str, list[float]] = defaultdict(list)

    for e in agent["by_model_trial"]:
        model = e["model"]
        sub = e.get("subcategory") or e.get("category")
        tid = e["trial"]
        q_m_raw = [float(x) for x in (e.get("yes_window_mask_1s") or [])]
        gt = e.get("ground_truth") or {}
        gt_mask = [float(x) for x in (gt.get("window_mask_1s") or [])]
        if sub == "pre_session":
            ev = pre_gt.get(tid) or pre_gt.get(tid[:-3] if tid.endswith("_en") else tid)
            if ev is None:
                raise KeyError(f"no predefined positions for Pre-session trial {tid}")
            gt_mask = ev

        if sub == "no_explicit":
            info = ne_annot.get(tid) or ne_annot.get(tid.replace("_en", ""))
            if info:
                gt_mask = info["gt_mask"] or gt_mask
                n = max(len(q_m_raw), len(gt_mask), info["n"])
                q_m_raw = pad(q_m_raw, n)
                gt_mask = pad(gt_mask, n)
                annot_masks = []
                for _, av in (info["annots"] or {}).items():
                    if not isinstance(av, dict) or not av.get("available", True):
                        continue
                    idxs = av.get("core_yes_idx") or av.get("dilate1_yes_idx") or []
                    annot_masks.append(mask_from_idx(idxs, n))
                if annot_masks:
                    mean_a = [sum(ms[i] for ms in annot_masks) / len(annot_masks) for i in range(n)]
                    q_ref_raw = [max(gt_mask[i], mean_a[i]) for i in range(n)]
                else:
                    q_ref_raw = gt_mask
            else:
                if not gt_mask:
                    continue
                n = max(len(q_m_raw), len(gt_mask))
                q_m_raw = pad(q_m_raw, n)
                q_ref_raw = pad(gt_mask, n)
        else:
            if not gt_mask:
                continue
            n = max(len(q_m_raw), len(gt_mask))
            q_m_raw = pad(q_m_raw, n)
            q_ref_raw = pad(gt_mask, n)

        score = bas(gauss_smooth(q_m_raw), gauss_smooth(q_ref_raw))
        if score is None:
            continue
        rows.append(
            {
                "model": model,
                "system": MODEL_MAP.get(model, model),
                "subcategory": sub,
                "trial": tid,
                "bas": round(score, 6),
                "n_bins": n,
            }
        )
        per_model[model].append(score)

    with (OUT / "bas_per_trial.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "system", "subcategory", "trial", "bas", "n_bins"])
        w.writeheader()
        w.writerows(rows)

    summary = []
    for model, scores in sorted(per_model.items()):
        summary.append(
            {
                "model": model,
                "system": MODEL_MAP.get(model, model),
                "n_trials": len(scores),
                "bas_mean": round(sum(scores) / len(scores), 3),
            }
        )
    with (OUT / "bas_by_model.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "system", "n_trials", "bas_mean"])
        w.writeheader()
        w.writerows(summary)

    md = [
        "# Backchannel Alignment Score (BAS)",
        "",
        f"Gaussian smoothing sigma = {SIGMA} s.",
        "",
        "| System | n | BAS |",
        "|---|---:|---:|",
    ]
    for s_ in summary:
        md.append(f"| {s_['system']} | {s_['n_trials']} | {s_['bas_mean']:.3f} |")
    (OUT / "bas_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    for s_ in summary:
        print(f"{s_['system']:28} n={s_['n_trials']:4} bas={s_['bas_mean']:.3f}")
    print(f"wrote {OUT}/bas_per_trial.csv ({len(rows)} rows)")
    print(f"wrote {OUT}/bas_by_model.csv")
    print(f"wrote {OUT}/bas_summary.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Backchannel Alignment Score per system")
    ap.add_argument("--out", default=None, help="output dir (default outputs/bas)")
    a = ap.parse_args()
    if a.out:
        OUT = Path(a.out)
    main()
