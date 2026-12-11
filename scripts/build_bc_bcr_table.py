#!/usr/bin/env python3
"""Agent Backchannel BCR (Table 2): backchannel judge joined with Content (0-5).

A trial succeeds when
  * at least one agent speech segment is judged a backchannel
    (scripts/batch_bc_segment_is_backchannel.py, `has_any_backchannel`), and
  * Content (0-5) >= 2.5, where Content (0-5) = GPT-4o content (0-4) + AnyAudio tone p_yes (0-1),
    computed with `_content05` of scripts/aggregate_timing_protocol.py. A trial without a tone
    result counts with the GPT-4o part alone (reported as a warning).
In-session trials also need timing: more than half of the expected slots must be hit by a judged
backchannel that starts between the end of the user's cue clause and the end of the user's next
clause (or the end of the user audio after the last clause; timing_rules.backchannel_windows).
Pre-session and No-explicit trials have no timing condition (timing alignment is measured by BAS).
The verdict is also written to each trial's scores.json as `bc_verdict`. The denominator is every
Agent Backchannel trial of the system in the condition (pre_session / in_session / no_explicit) or
overall.

Per-trial inputs, under <results-root>/<model>/backchannel_user/<category>/<trial>/:
  bc_segment_is_backchannel.json   judge output (or the same rows from --judgments-report)
  scores.json                      content.score, anyaudio_tone.tone_p_yes

Outputs (in --out-dir, default annotations/):
  bc_joint_table2_yes_and_content05.json            counts and rates per condition x system
  bc_joint_table2_yes_and_content05.md              the same as tables
  bc_joint_table2_yes_and_content05_details.jsonl   one row per trial

Examples:
  python3 scripts/build_bc_bcr_table.py --models my_model --out-dir /tmp/bc_bcr
  python3 scripts/build_bc_bcr_table.py --results-root /data/results \
      --judgments-report annotations/bc_segment_is_backchannel_report.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import aggregate_timing_protocol as atp  # noqa: E402  (Content (0-5) helpers)
import soundfile as sf  # noqa: E402

from fd_benchmark.scoring.timing_rules import backchannel_slots_hit, backchannel_windows  # noqa: E402
from fd_benchmark.telemetry.agent_speech import wav_agent_speech_segments  # noqa: E402

JUDGE_FILE = "bc_segment_is_backchannel.json"
BEHAVIOUR = "backchannel_user"
SUBCATS = ["pre_session", "in_session", "no_explicit"]
TABLE_ORDER = ["overall"] + SUBCATS
CONTENT05_PASS = atp.CONTENT05_PASS
OUT_BASENAME = "bc_joint_table2_yes_and_content05"


def subcat_of(category: str) -> str:
    base = category[:-3] if category.endswith("_en") else category
    for s in SUBCATS:
        if base.startswith(s):
            return s
    return base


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


def content05_of(scores: dict) -> tuple[float | None, float | None, float | None, bool]:
    """(content part, tone p_yes, Content 0-5, tone_missing)."""
    c = content_part(scores)
    t = atp._tone_p(scores)
    c05 = atp._content05(scores)
    # no tone result: Content (0-5) is incomplete, the trial is reported and never passes
    # (same rule as aggregate_timing_protocol._content05)
    tone_missing = c is not None and t is None
    return c, t, c05, tone_missing


def _load_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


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


def judged_trials(model: str, results_root: Path, report_rows: list[dict]) -> list[tuple[dict, Path]]:
    """Judge rows of one system with their trial folder (report rows first, else per-trial files)."""
    out: list[tuple[dict, Path]] = []
    if report_rows:
        for r in report_rows:
            out.append((r, results_root / model / BEHAVIOUR / r["category"] / r["trial"]))
        return out
    root = results_root / model / BEHAVIOUR
    if not root.is_dir():
        return out
    for p in sorted(root.rglob(JUDGE_FILE)):
        rel = p.parent.relative_to(root)
        if len(rel.parts) != 2:
            continue
        r = _load_json(p)
        if r is None:
            print(f"warn: unreadable {p}", flush=True)
            continue
        r.setdefault("model", model)
        r.setdefault("category", rel.parts[0])
        r.setdefault("trial", rel.parts[1])
        r.setdefault("subcategory", subcat_of(rel.parts[0]))
        r.setdefault("path", str(p.parent))
        out.append((r, p.parent))
    return out


def in_session_timing(r: dict) -> dict:
    """In-session timing of one judged trial (see the module docstring)."""
    man = atp.adm.load_manifest(BEHAVIOUR, r["category"], r["trial"]) or {}
    slots = [[float(w["start_s"]), float(w["end_s"])] for w in man.get("correct_windows") or []]
    wav = ROOT / str(man.get("user_audio_path") or "")
    if not slots or not wav.is_file():
        return {"timing_ok": False, "bc_windows": None, "slot_hits": None,
                "timing_note": "no slots or user audio in the manifest"}
    windows = backchannel_windows(slots, wav_agent_speech_segments(wav), sf.info(str(wav)).duration)
    starts = [float(j["start_s"]) for j in r.get("judgments") or []
              if j.get("is_backchannel") and j.get("start_s") is not None]
    ok, hits = backchannel_slots_hit(starts, windows)
    return {"timing_ok": ok, "bc_windows": windows, "slot_hits": hits}


def build_rows(models: list[str], results_root: Path, report: dict[str, list[dict]]) -> list[dict]:
    rows: list[dict] = []
    tone_missing: list[str] = []
    content_missing: list[str] = []
    for model in models:
        items = judged_trials(model, results_root, report.get(model) or [])
        if not items:
            print(f"warn: no backchannel judge results for {model}", flush=True)
        for r, tdir in items:
            scores = _load_json(tdir / "scores.json") or {}
            c, t, c05, t_miss = content05_of(scores)
            if c is None:
                content_missing.append(str(r.get("path") or tdir))
            elif t_miss:
                tone_missing.append(str(r.get("path") or tdir))
            table2 = bool(r.get("has_any_backchannel"))
            sub = r.get("subcategory") or subcat_of(r["category"])
            timing = in_session_timing(r) if sub == "in_session" else {"timing_ok": None}
            timing_ok = timing["timing_ok"] if sub == "in_session" else table2
            success = bool(timing_ok and c05 is not None and c05 >= CONTENT05_PASS)
            if (tdir / "scores.json").is_file():
                scores["bc_verdict"] = {"success": success, "has_backchannel": table2, **timing,
                                        "content05": None if c05 is None else round(c05, 3),
                                        "source": "scripts/build_bc_bcr_table.py"}
                (tdir / "scores.json").write_text(json.dumps(scores, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8")
            rows.append(
                {
                    "model": model,
                    "model_short": atp.MODEL_SHORT.get(model, model),
                    "subcategory": sub,
                    "category": r["category"],
                    "trial": r["trial"],
                    "path": r.get("path") or str(tdir),
                    "table2_yes": table2,
                    "n_backchannel_yes": int(r.get("n_backchannel_yes") or 0),
                    "content_score": c,
                    "tone_p_yes": t,
                    "content05": None if c05 is None else round(c05, 3),
                    "timing_ok": timing["timing_ok"],
                    "bc_windows": timing.get("bc_windows"),
                    "slot_hits": timing.get("slot_hits"),
                    "bc_success": success,
                    "_c05": c05,
                }
            )
    if tone_missing:
        print(f"warn: {len(tone_missing)} trials without tone_p_yes (Content incomplete: never passes), "
              f"e.g. {tone_missing[:3]}", flush=True)
    if content_missing:
        print(f"warn: {len(content_missing)} trials without content score (counted as not passing), "
              f"e.g. {content_missing[:3]}", flush=True)
    return rows


def aggregate(rows: list[dict], shorts: list[str]) -> dict:
    by: dict[str, dict[str, dict]] = {}
    for sub in TABLE_ORDER:
        by[sub] = {}
        for short in shorts:
            items = [r for r in rows if r["model_short"] == short and (sub == "overall" or r["subcategory"] == sub)]
            n = len(items)
            if not n:
                by[sub][short] = {"n_trials": 0}
                continue
            n_t2 = sum(1 for r in items if r["table2_yes"])
            n_ok = sum(1 for r in items if r["bc_success"])
            by[sub][short] = {
                "n_trials": n,
                "n_table2_yes": n_t2,
                "n_bc_success": n_ok,
                "bc_success_rate": round(n_ok / n, 4),
                "table2_rate": round(n_t2 / n, 4),
                "n_content_ge_2_5": sum(
                    1 for r in items if r["_c05"] is not None and r["_c05"] >= CONTENT05_PASS
                ),
                "n_missing_content_among_table2": sum(
                    1 for r in items if r["table2_yes"] and r["_c05"] is None
                ),
            }
    return {
        "definition": {
            "table2": "≥1 GPT-4o backchannel-yes segment",
            "content05": "content.score + tone_p_yes (or content.score alone)",
            "timing (in_session)": "judged backchannels start in more than half of the windows "
                                   "(end of the cue clause to the end of the user's next clause)",
            "bc_success": "In-session: timing AND content05 >= 2.5; Pre-session / No-explicit: "
                          "table2 AND content05 >= 2.5",
        },
        "by_subcategory": by,
    }


def _pct(a: int, n: int) -> str:
    return f"{100.0 * a / n:.0f}% ({a}/{n})"


def render_md(agg: dict, shorts: list[str]) -> str:
    by = agg["by_subcategory"]
    lines = [
        "# Backchannel success = Table2 (≥1 GPT-4o yes) ∧ content05 ≥ 2.5",
        "",
        "> **Table 2 成功：** trial 至少 1 段 GPT-4o 判为附和（`has_any_backchannel`）。",
        "> **content05：** `content.score + anyaudio tone_p_yes`（缺 tone 则仅用 content.score）。",
        "> **BC success：** Table2 ∧ content05 ≥ 2.5。分母 = 该小类全部 trial。",
        "",
    ]
    for sub in TABLE_ORDER:
        lines += [
            f"## {sub}",
            "",
            "| model | BC success | Table2 yes | content≥2.5 (all) | missing content among Table2 |",
            "|---| ---: | ---: | ---: | ---: |",
        ]
        for s in shorts:
            c = by[sub][s]
            n = c["n_trials"]
            if not n:
                lines.append(f"| {s} | — | — | — | — |")
            else:
                lines.append(
                    f"| {s} | {_pct(c['n_bc_success'], n)} | {_pct(c['n_table2_yes'], n)} | "
                    f"{_pct(c['n_content_ge_2_5'], n)} | {c['n_missing_content_among_table2']} |"
                )
        lines.append("")
    lines += [
        "## BC success 主表（分母=全部 trial）",
        "",
        "| subcategory | " + " | ".join(shorts) + " |",
        "|---| " + " | ".join(["---:"] * len(shorts)) + " |",
    ]
    for sub in SUBCATS + ["overall"]:
        cells = []
        for s in shorts:
            c = by[sub][s]
            cells.append(_pct(c["n_bc_success"], c["n_trials"]) if c["n_trials"] else "—")
        lines.append(f"| {sub} | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(atp.MODELS), help="results folder names (default: the 12 paper systems)")
    ap.add_argument("--results-root", type=Path, default=ROOT / "results", help="folder holding <model>/backchannel_user/...")
    ap.add_argument("--judgments-report", type=Path, default=None,
                    help="optional bc_segment_is_backchannel_report.jsonl; systems found in it are read from it, "
                         "the others from the per-trial judge files")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "annotations")
    args = ap.parse_args()

    report = load_report(args.judgments_report)
    rows = build_rows(list(args.models), args.results_root, report)
    shorts: list[str] = []
    for m in args.models:
        s = atp.MODEL_SHORT.get(m, m)
        if s not in shorts:
            shorts.append(s)
    agg = aggregate(rows, shorts)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / f"{OUT_BASENAME}.json"
    out_md = args.out_dir / f"{OUT_BASENAME}.md"
    out_det = args.out_dir / f"{OUT_BASENAME}_details.jsonl"
    out_json.write_text(json.dumps(agg, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(render_md(agg, shorts), encoding="utf-8")
    out_det.write_text(
        "".join(json.dumps({k: v for k, v in r.items() if k != "_c05"}, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    print(f"trials={len(rows)}")
    for s in shorts:
        parts = []
        for sub in TABLE_ORDER:
            c = agg["by_subcategory"][sub][s]
            if c["n_trials"]:
                parts.append(f"{sub}={_pct(c['n_bc_success'], c['n_trials'])}")
        print(f"  {s}: BC success " + "  ".join(parts))
    print(f"wrote {out_json}\nwrote {out_md}\nwrote {out_det}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
