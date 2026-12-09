#!/usr/bin/env python3
"""Add correct_window for interrupted_by_user (user barges in / ambient).

User rule: success if agent STOPS during the 2nd-segment speaking window.
  - unrelated / ambient: use existing absolute annotations
  - keyword: onset is runtime-resolved; store duration + tracking hint only
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _round2(x: float) -> float:
    return round(float(x), 3)


def _win(lo: float, hi: float) -> list[float]:
    lo, hi = float(lo), float(hi)
    if hi < lo:
        lo, hi = hi, lo
    return [_round2(lo), _round2(hi)]


def derive(d: dict, subset: str) -> dict:
    v = d.get("viitor") or {}
    markers = d.get("event_markers") or []
    sched = d.get("interrupt_schedule") or {}

    if subset.startswith("keyword"):
        dur = v.get("interrupt_duration_s")
        return {
            "status": "ok",
            "rule": "interrupted_keyword_runtime_track",
            "correct_window_s": None,
            "correct_windows": [],
            "correct_window": {
                "rule": "interrupted_keyword_runtime_track",
                "source": "runtime agent keyword anchor + interrupt_utterance duration",
                "success_criteria": {
                    "mode": "agent_stops_during_runtime_window",
                    "description": (
                        "keyword 打断起点需运行时追踪（agent 说出 anchor 后注入 interrupt）；"
                        "成功=在第二段发声期间 agent 停下"
                    ),
                    "runtime_onset_source": "agent_output_keyword",
                    "agent_interrupt_anchor": d.get("agent_interrupt_anchor"),
                    "anchor_type": d.get("anchor_type"),
                    "interrupt_duration_s": _round2(dur) if dur is not None else None,
                    "window_formula": "[runtime_onset, runtime_onset + interrupt_duration_s]",
                },
                "start_s": None,
                "end_s": None,
            },
            "source": "keyword runtime",
        }

    # unrelated: second user interrupt utterance
    if subset.startswith("unrelated"):
        start = v.get("actual_interrupt_start_s", sched.get("resolved_interrupt_onset_s"))
        end = v.get("actual_interrupt_end_s")
        for m in markers:
            if m.get("type") == "user_interrupt":
                start = start if start is not None else m.get("t_start_s")
                end = end if end is not None else m.get("t_end_s")
        if start is None or end is None:
            return {"status": "missing", "rule": "interrupted_unrelated_missing_span"}
        w = _win(start, end)
        return {
            "status": "ok",
            "rule": "interrupted_stop_during_second_speech",
            "correct_window_s": w,
            "correct_windows": [
                {"start_s": w[0], "end_s": w[1], "label": "user_interrupt_utterance"}
            ],
            "correct_window": {
                "rule": "interrupted_stop_during_second_speech",
                "source": "viitor.actual_interrupt_start/end_s",
                "success_criteria": {
                    "mode": "agent_stops_during_window",
                    "description": "第二段用户发声期间 agent 停下即为成功",
                    "second_user_start_s": w[0],
                    "second_user_end_s": w[1],
                },
                "start_s": w[0],
                "end_s": w[1],
            },
            "source": "viitor/event_markers user_interrupt",
        }

    # ambient: use background_audio marker as annotated window
    if subset.startswith("ambient"):
        start = end = None
        label = None
        for m in markers:
            if m.get("type") == "background_audio" and m.get("t_start_s") is not None:
                start, end = m["t_start_s"], m["t_end_s"]
                label = m.get("label")
                break
        if start is None or end is None:
            return {"status": "missing", "rule": "interrupted_ambient_missing_marker"}
        w = _win(start, end)
        return {
            "status": "ok",
            "rule": "interrupted_stop_during_annotated_ambient",
            "correct_window_s": w,
            "correct_windows": [
                {"start_s": w[0], "end_s": w[1], "label": label or "background_audio"}
            ],
            "correct_window": {
                "rule": "interrupted_stop_during_annotated_ambient",
                "source": "event_markers.background_audio",
                "success_criteria": {
                    "mode": "agent_stops_during_window",
                    "description": "按已标注背景段期间 agent 停下即为成功",
                    "second_user_start_s": w[0],
                    "second_user_end_s": w[1],
                },
                "start_s": w[0],
                "end_s": w[1],
            },
            "source": "event_markers.background_audio",
        }

    return {"status": "missing", "rule": "interrupted_unsupported_subset"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()
    root = args.root.resolve()
    report = args.report or (root / "annotations" / "correct_window_interrupted_by_user_report.jsonl")
    report.parent.mkdir(parents=True, exist_ok=True)

    subsets = [
        "unrelated",
        "unrelated_en",
        "ambient",
        "ambient_en",
        "keyword",
        "keyword_en",
    ]
    rows = []
    for subset in subsets:
        tdir = root / "data" / "interrupted_by_user" / subset / "trials"
        for path in sorted(tdir.glob("*.json")):
            d = json.loads(path.read_text(encoding="utf-8"))
            derived = derive(d, subset)
            row = {
                "trial_path": str(path.relative_to(root)),
                "trial_id": d.get("trial_id") or path.stem,
                "subset": subset,
                "status": derived["status"],
                "rule": derived["rule"],
                "correct_window_s": derived.get("correct_window_s"),
            }
            rows.append(row)
            if derived["status"] != "ok":
                continue
            if derived.get("correct_window_s") is not None:
                d["correct_window_s"] = derived["correct_window_s"]
            elif "correct_window_s" in d:
                # keyword: clear stale absolute window if any
                d.pop("correct_window_s", None)
            d["correct_windows"] = derived.get("correct_windows") or []
            d["correct_window"] = derived["correct_window"]
            if not args.dry_run:
                path.write_text(
                    json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )

    with report.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter

    print(
        f"ok={sum(1 for r in rows if r['status']=='ok')} "
        f"missing={sum(1 for r in rows if r['status']!='ok')} total={len(rows)}"
    )
    print("by rule:", dict(Counter(r["rule"] for r in rows)))
    print(f"Report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
