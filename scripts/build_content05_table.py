#!/usr/bin/env python3
"""Table 3 Content: mean Content (0-5) per behaviour and system.

Content (0-5) of a trial = GPT-4o content (0-4, scores.json `content.score`) + AnyAudio tone p_yes
(0-1, `anyaudio_tone.tone_p_yes`), computed with `_content05` / `_tone_p` of
scripts/aggregate_timing_protocol.py. A trial without a tone result counts with tone 0 (and a
trial without a content score with content 0); both cases are reported as warnings.

Trials per behaviour (Active Silence has no Content):
  interrupt_user, not_interrupted_by_user, proactive_initiate, backchannel_user:
      every trial folder with a scores.json
  interrupted_by_user: Valid trials only (agent speaking at the interruption onset), i.e. the
      User Interruption rows of annotations/timing_protocol_report.jsonl (step 6b), so the
      denominator is the same as for Table 3 L.
The overall row pools all trials of the five behaviours.

Outputs (in --out-dir, default annotations/):
  content_score_0_5_with_tone.json   n, mean_0_5, mean_content, mean_tone per behaviour x system
  content_score_0_5_with_tone.md     the same as tables (+ overall row)

Example:
  python3 scripts/build_content05_table.py --models my_model \
      --timing-report annotations/timing_protocol_report.jsonl --out-dir /tmp/content05
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import aggregate_timing_protocol as atp  # noqa: E402  (Content (0-5) helpers)

BEHAVIOURS = [
    "interrupt_user",
    "interrupted_by_user",
    "not_interrupted_by_user",
    "proactive_initiate",
    "backchannel_user",
]
VALID_ONLY = "interrupted_by_user"
OUT_BASENAME = "content_score_0_5_with_tone"


def content_part(scores: dict) -> float | None:
    """GPT-4o part of Content (0-5), with the same fallback as atp._content05."""
    c = atp._content_score(scores)
    if c is None:
        cs = (scores.get("on_time_semantic") or {}).get("content_score")
        try:
            c = None if cs is None else float(cs)
        except (TypeError, ValueError):
            c = None
    return c


def load_valid(timing_report: Path) -> set[tuple[str, str, str]]:
    """(model, category, trial) of the Valid User Interruption trials."""
    valid: set[tuple[str, str, str]] = set()
    if not timing_report.is_file():
        print(f"warn: {timing_report} not found; User Interruption gets no trials", flush=True)
        return valid
    with timing_report.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("behaviour") == VALID_ONLY:
                valid.add((r["model"], r["category"], r["trial"]))
    return valid


def collect(models: list[str], results_root: Path, valid: set[tuple[str, str, str]]) -> dict:
    cells: dict[str, dict[str, list[tuple[float, float, float]]]] = {b: {} for b in BEHAVIOURS}
    no_tone: list[str] = []
    no_content: list[str] = []
    for m in models:
        if not any(k[0] == m for k in valid):
            print(f"warn: no Valid User Interruption rows for {m} in the timing report", flush=True)
        for b in BEHAVIOURS:
            vals: list[tuple[float, float, float]] = []
            broot = results_root / m / b
            for sp in sorted(broot.rglob("scores.json")) if broot.is_dir() else []:
                rel = sp.parent.relative_to(broot)
                if len(rel.parts) != 2:
                    continue
                category, trial = rel.parts
                if b == VALID_ONLY and (m, category, trial) not in valid:
                    continue
                try:
                    scores = json.loads(sp.read_text(encoding="utf-8"))
                except Exception:
                    scores = {}
                c = content_part(scores)
                t = atp._tone_p(scores)
                c05 = atp._content05(scores)
                if c05 is None:
                    if c is None:
                        no_content.append(str(sp.parent))
                    if t is None:
                        no_tone.append(str(sp.parent))
                    c05 = (c or 0.0) + (t or 0.0)
                vals.append((c05, c or 0.0, t or 0.0))
            cells[b][m] = vals
    if no_tone:
        print(f"warn: {len(no_tone)} trials without tone_p_yes (tone counted as 0), e.g. {no_tone[:3]}", flush=True)
    if no_content:
        print(f"warn: {len(no_content)} trials without content score (counted as 0), e.g. {no_content[:3]}", flush=True)
    return cells


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def summarize(cells: dict, models: list[str]) -> dict:
    rows: dict[str, dict] = {}
    for b in BEHAVIOURS:
        rows[b] = {}
        for m in models:
            v = cells[b].get(m) or []
            rows[b][m] = {
                "n": len(v),
                "mean_0_5": _mean([x[0] for x in v]),
                "mean_content": _mean([x[1] for x in v]),
                "mean_tone": _mean([x[2] for x in v]),
            }
    return {
        "definition": "score_0_5 = content(0-4)+tone_p_yes(0-1)",
        "behaviours": BEHAVIOURS,
        "models": models,
        "rows": rows,
    }


def _f2(x: float | None) -> str:
    return "—" if x is None else f"{x:.2f}"


def render_md(cells: dict, out: dict, models: list[str]) -> str:
    shorts = [atp.MODEL_SHORT.get(m, m) for m in models]
    header = "| behaviour | " + " | ".join(shorts) + " |"
    sep = "|---| " + " | ".join(["---:"] * len(shorts)) + " |"

    def table(idx: int, key: str) -> list[str]:
        lines = [header, sep]
        for b in BEHAVIOURS:
            lines.append(f"| {b} | " + " | ".join(_f2(out["rows"][b][m][key]) for m in models) + " |")
        overall = []
        for m in models:
            pooled = [x[idx] for b in BEHAVIOURS for x in (cells[b].get(m) or [])]
            overall.append(_f2(_mean(pooled)))
        lines.append("| **overall** | " + " | ".join(overall) + " |")
        return lines

    n_lines = [header, sep] + [
        f"| {b} | " + " | ".join(str(out["rows"][b][m]["n"]) for m in models) + " |" for b in BEHAVIOURS
    ]
    parts = [
        "# Content+Tone 综合分（0–5）· 五大 behaviour",
        "",
        "> **定义：** `score_0_5 = content.score (0–4) + AnyAudio tone_p_yes (0–1)`。  ",
        "> - `content.score`：原 GPT-4o 内容分；该说话但能量 VAD 无 agent 口头回应 → 强制 0。  ",
        "> - `tone_p_yes`：AnyAudio-Judge-7B 语调项 soft probability；无结果时计 **0**。  ",
        "> **分母：** 各 behaviour 下全量子集合并；`interrupted_by_user` 仅 **C1·Valid**（`speaking_at_onset`）。"
        "不含 `active_silence`。",
        "",
        "## Mean combined score (0–5)",
        "",
        *table(0, "mean_0_5"),
        "",
        "## Mean content.score only (0–4)",
        "",
        *table(1, "mean_content"),
        "",
        "## Mean tone_p_yes only (0–1)",
        "",
        *table(2, "mean_tone"),
        "",
        "## 分母 n",
        "",
        *n_lines,
    ]
    return "\n".join(parts) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(atp.MODELS), help="results folder names (default: the 12 paper systems)")
    ap.add_argument("--results-root", type=Path, default=ROOT / "results")
    ap.add_argument("--timing-report", type=Path, default=ROOT / "annotations" / "timing_protocol_report.jsonl",
                    help="report of scripts/aggregate_timing_protocol.py (defines the Valid User Interruption trials)")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "annotations")
    args = ap.parse_args()

    models = list(args.models)
    cells = collect(models, args.results_root, load_valid(args.timing_report))
    out = summarize(cells, models)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / f"{OUT_BASENAME}.json"
    out_md = args.out_dir / f"{OUT_BASENAME}.md"
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(render_md(cells, out, models), encoding="utf-8")
    for m in models:
        print(f"  {atp.MODEL_SHORT.get(m, m)}: " + "  ".join(
            f"{b}={_f2(out['rows'][b][m]['mean_0_5'])} (n={out['rows'][b][m]['n']})" for b in BEHAVIOURS))
    print(f"wrote {out_json}\nwrote {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
