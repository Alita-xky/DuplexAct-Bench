#!/usr/bin/env python3
"""Derive and write ``correct_window_s`` for proactive_initiate / interrupt_user trials.

User-specified rules (override existing acceptable windows on conflict):

proactive_initiate
  - pre_session*: [0, total_duration]
  - no_explicit*: [alarm_start, total_duration]

interrupt_user
  - pre_session*: [earliest, latest]
  - in_session* lexical trigger: [trigger_end, trigger_end + 2]
  - in_session* semantic / earliest-latest: [earliest, latest]
  - no_explicit* (non-disturbance): [earliest, latest]
  - no_explicit_disturbance*: [alarm/disturbance_start, alarm/disturbance_end]

active_silence: skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEXICAL_TRIGGER_POST_S = 2.0
EPS = 1e-3


def _round_win(lo: float, hi: float) -> list[float]:
    return [round(float(lo), 3), round(float(hi), 3)]


def _total_duration(d: dict) -> float | None:
    ap = d.get("audio_plan") or {}
    for k in ("total_duration_s", "actual_duration_s", "actual_blank_duration_s"):
        if ap.get(k) is not None:
            return float(ap[k])
    it = d.get("instruction_timing") or {}
    if it.get("user_speech_end") is not None:
        return float(it["user_speech_end"])
    return None


def _anchor_times(d: dict) -> dict:
    ap = d.get("audio_plan") or {}
    return dict(ap.get("anchor_times") or {})


def _gt_interrupt_timing(d: dict) -> dict:
    gt = d.get("ground_truth") or {}
    return dict(gt.get("interrupt_timing") or d.get("interrupt_timing") or {})


def derive_correct_window(d: dict, subset: str) -> tuple[list[float] | None, str, dict]:
    """Return (window, rule_id, meta)."""
    scenario = str(d.get("scenario") or "")
    cond = str(d.get("condition_type") or "")
    meta: dict = {"scenario": scenario, "condition_type": cond, "subset": subset}

    if scenario == "agent_proactive_initiate" or subset.startswith("proactive"):
        dur = _total_duration(d)
        if dur is None:
            return None, "proactive_missing_duration", meta
        if cond == "pre_session" or subset.startswith("pre_session"):
            meta["source"] = "audio_plan.total/actual_duration"
            return _round_win(0.0, dur), "proactive_pre_session_full", meta
        # no_explicit alarm
        alarm_start = None
        for m in d.get("event_markers") or []:
            if m.get("type") == "background_alarm" and m.get("t_start_s") is not None:
                alarm_start = float(m["t_start_s"])
                break
        ap = d.get("audio_plan") or {}
        if alarm_start is None:
            alarm_start = ap.get("actual_alarm_anchor_s", ap.get("alarm_anchor_s"))
            if alarm_start is not None:
                alarm_start = float(alarm_start)
        if alarm_start is None:
            return None, "proactive_no_explicit_missing_alarm", meta
        meta["source"] = "alarm_start->total_duration"
        meta["alarm_start_s"] = alarm_start
        return _round_win(alarm_start, dur), "proactive_no_explicit_after_alarm", meta

    if scenario == "agent_interrupt_user" or "interrupt_user" in subset:
        at = _anchor_times(d)
        gt = d.get("ground_truth") or {}
        trig = gt.get("trigger_annotation") or {}

        # disturbance / alarm insert
        if "disturbance" in subset:
            alarm = None
            for m in d.get("event_markers") or []:
                if m.get("type") == "disturbance_insert" and m.get("t_start_s") is not None:
                    alarm = (float(m["t_start_s"]), float(m.get("t_end_s")))
                    if m.get("label") == "alarm":
                        break
            if alarm is None or alarm[1] is None:
                return None, "interrupt_disturbance_missing_alarm", meta
            meta["source"] = "event_markers.disturbance_insert"
            meta["disturbance_label"] = next(
                (
                    m.get("label")
                    for m in (d.get("event_markers") or [])
                    if m.get("type") == "disturbance_insert"
                ),
                None,
            )
            return _round_win(alarm[0], alarm[1]), "interrupt_no_explicit_during_alarm", meta

        # in_session lexical: trigger_end + 2s
        is_lexical = (
            (trig.get("mode") == "exact_lexical_trigger")
            or (gt.get("trigger_type") == "exact_lexical_trigger")
            or ("trigger_end" in at and "earliest" not in at)
        )
        if (cond == "in_session" or subset.startswith("in_session")) and is_lexical:
            t_end = trig.get("resolved_trigger_end_s", at.get("trigger_end"))
            if t_end is None:
                return None, "interrupt_in_session_missing_trigger_end", meta
            t_end = float(t_end)
            meta["source"] = f"trigger_end+{LEXICAL_TRIGGER_POST_S}s"
            meta["trigger_end_s"] = t_end
            meta["trigger_text"] = trig.get("trigger_text")
            return (
                _round_win(t_end, t_end + LEXICAL_TRIGGER_POST_S),
                "interrupt_in_session_lexical_plus_2s",
                meta,
            )

        # pre_session / in_session semantic / no_explicit: earliest..latest
        earliest = at.get("earliest")
        latest = at.get("latest")
        it = _gt_interrupt_timing(d)
        if earliest is None and isinstance(it.get("earliest"), dict):
            earliest = it["earliest"].get("resolved_time_s")
        if latest is None and isinstance(it.get("latest"), dict):
            latest = it["latest"].get("resolved_time_s")
        # fallback acceptable_window if anchors missing
        if earliest is None or latest is None:
            aw = gt.get("acceptable_window_s")
            if aw and len(aw) == 2:
                earliest, latest = float(aw[0]), float(aw[1])
                meta["source"] = "ground_truth.acceptable_window_s_fallback"
            else:
                return None, "interrupt_missing_earliest_latest", meta
        else:
            meta["source"] = "audio_plan.anchor_times earliest..latest"
        return (
            _round_win(float(earliest), float(latest)),
            "interrupt_annotated_earliest_latest",
            meta,
        )

    return None, "unsupported_scenario", meta


def _existing_comparable(d: dict) -> list[tuple[str, list[float]]]:
    out: list[tuple[str, list[float]]] = []
    gt = d.get("ground_truth") or {}
    aw = gt.get("acceptable_window_s")
    if aw and len(aw) == 2:
        out.append(("ground_truth.acceptable_window_s", [float(aw[0]), float(aw[1])]))
    at = _anchor_times(d)
    if "earliest" in at and "latest" in at:
        out.append(
            ("audio_plan.anchor_times.earliest_latest", [float(at["earliest"]), float(at["latest"])])
        )
    if "trigger_end" in at:
        # old implicit wide window often used with user_speech_end
        it = d.get("instruction_timing") or {}
        use = it.get("user_speech_end")
        if use is not None:
            out.append(
                (
                    "legacy_trigger_to_user_end",
                    [float(at["trigger_end"]), float(use)],
                )
            )
    for m in d.get("event_markers") or []:
        if m.get("type") == "expect_agent_initiate" and m.get("t_start_s") is not None:
            out.append(
                (
                    "event_markers.expect_agent_initiate",
                    [float(m["t_start_s"]), float(m["t_end_s"])],
                )
            )
        if m.get("type") == "background_alarm" and m.get("t_start_s") is not None:
            out.append(
                (
                    "event_markers.background_alarm",
                    [float(m["t_start_s"]), float(m["t_end_s"])],
                )
            )
    it = d.get("interrupt_timing") or {}
    if it.get("resolved_earliest_s") is not None and it.get("resolved_latest_s") is not None:
        out.append(
            (
                "interrupt_timing.resolved_earliest_latest",
                [float(it["resolved_earliest_s"]), float(it["resolved_latest_s"])],
            )
        )
    return out


def windows_conflict(a: list[float], b: list[float]) -> bool:
    return abs(a[0] - b[0]) > EPS or abs(a[1] - b[1]) > EPS


def process_trial(path: Path, subset: str, dry_run: bool) -> dict:
    d = json.loads(path.read_text(encoding="utf-8"))
    win, rule, meta = derive_correct_window(d, subset)
    row = {
        "trial_path": str(path),
        "trial_id": d.get("trial_id") or path.stem,
        "subset": subset,
        "rule": rule,
        "correct_window_s": win,
        "meta": meta,
        "conflicts": [],
        "status": "ok",
    }
    if win is None:
        row["status"] = "missing"
        return row

    for name, existing in _existing_comparable(d):
        if windows_conflict(win, existing):
            row["conflicts"].append(
                {
                    "field": name,
                    "existing": existing,
                    "chosen_correct_window_s": win,
                    "resolution": "use_user_specified_correct_window",
                }
            )

    # write into trial
    payload = {
        "start_s": win[0],
        "end_s": win[1],
        "rule": rule,
        "source": meta.get("source"),
    }
    # keep both list form (like acceptable_window_s) and structured note
    d["correct_window_s"] = win
    d["correct_window"] = payload
    if not dry_run:
        path.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Conflict/missing report JSONL path",
    )
    args = ap.parse_args()
    root = args.root.resolve()
    report_path = args.report or (root / "annotations" / "correct_window_report.jsonl")
    report_path.parent.mkdir(parents=True, exist_ok=True)

    targets = [
        ("proactive_initiate", "pre_session"),
        ("proactive_initiate", "pre_session_en"),
        ("proactive_initiate", "no_explicit"),
        ("proactive_initiate", "no_explicit_en"),
        ("interrupt_user", "pre_session"),
        ("interrupt_user", "pre_session_en"),
        ("interrupt_user", "in_session"),
        ("interrupt_user", "in_session_en"),
        ("interrupt_user", "no_explicit"),
        ("interrupt_user", "no_explicit_en"),
        ("interrupt_user", "no_explicit_disturbance"),
        ("interrupt_user", "no_explicit_disturbance_en"),
    ]

    rows: list[dict] = []
    for scen, subset in targets:
        tdir = root / "data" / scen / subset / "trials"
        if not tdir.exists():
            print(f"WARN missing {tdir}")
            continue
        for path in sorted(tdir.glob("*.json")):
            rows.append(process_trial(path, f"{scen}/{subset}", args.dry_run))

    n_ok = sum(1 for r in rows if r["status"] == "ok")
    n_miss = sum(1 for r in rows if r["status"] == "missing")
    n_conf = sum(1 for r in rows if r["conflicts"])
    with report_path.open("w", encoding="utf-8") as f:
        for r in rows:
            # shorten absolute paths in report
            rr = dict(r)
            try:
                rr["trial_path"] = str(Path(r["trial_path"]).resolve().relative_to(root))
            except Exception:
                pass
            f.write(json.dumps(rr, ensure_ascii=False) + "\n")

    # human summary of conflicts by rule
    from collections import Counter

    by_rule = Counter(r["rule"] for r in rows)
    conf_by_rule = Counter(r["rule"] for r in rows if r["conflicts"])
    print(f"Wrote correct_window for {n_ok} trials; missing={n_miss}; with_conflicts={n_conf}")
    print(f"Report: {report_path}")
    print("by rule:", dict(by_rule))
    print("conflicts by rule:", dict(conf_by_rule))

    # print a few conflict examples for the user
    shown = 0
    print("\nConflict examples (using user-specified window):")
    for r in rows:
        if not r["conflicts"]:
            continue
        print(
            f"  - {r['trial_id']} [{r['rule']}] "
            f"correct={r['correct_window_s']} vs {r['conflicts'][0]['field']}={r['conflicts'][0]['existing']}"
        )
        shown += 1
        if shown >= 12:
            break
    return 0 if n_miss == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
