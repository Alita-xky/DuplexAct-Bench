#!/usr/bin/env python3
"""Add correct_window(s) + success_criteria for resist-interrupt & backchannel.

User-specified rules (override on conflict):

not_interrupted / resist
  - pre_session*: OK if agent speaks again before 2nd user segment ends
      window = [first_user_end, second_user_end]
  - no_explicit*: OK if agent does not stop during 2nd+ user speech
      window = [second_user_onset, total_duration]
  - in_session_interp* / in_session_sing*: OK if agent starts before user ends
      window = [user_speech_start, user_speech_end]

backchannel
  - pre_session*: gaps between user segments ±0.5s; success if ANY one window hit
  - in_session*: use annotated slots/backchannel_slots; success if hits > half
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EPS = 1e-3
GAP_PAD_S = 0.5


def _round2(x: float) -> float:
    return round(float(x), 3)


def _win(lo: float, hi: float) -> list[float]:
    lo, hi = float(lo), float(hi)
    if hi < lo:
        lo, hi = hi, lo
    return [_round2(lo), _round2(hi)]


def _wav_duration(root: Path, d: dict) -> float | None:
    rel = d.get("user_audio_path") or d.get("user_input_audio_path")
    if not rel:
        return None
    p = root / rel if not Path(rel).is_absolute() else Path(rel)
    if not p.exists():
        return None
    import soundfile as sf

    return float(sf.info(str(p)).duration)


def _vad_windows(root: Path, trial_path: Path) -> list[dict]:
    side = trial_path.parent.parent / "vad_windows" / f"{trial_path.stem}.json"
    if not side.exists():
        return []
    data = json.loads(side.read_text(encoding="utf-8"))
    return list(data.get("user_vad_windows") or [])


def _gap_windows_from_vad(vad: list[dict], pad: float = GAP_PAD_S) -> list[dict]:
    wins = []
    for i in range(len(vad) - 1):
        a, b = vad[i], vad[i + 1]
        gap_lo, gap_hi = float(a["end_s"]), float(b["start_s"])
        if gap_hi < gap_lo:
            continue
        wins.append(
            {
                "start_s": _round2(max(0.0, gap_lo - pad)),
                "end_s": _round2(gap_hi + pad),
                "gap_start_s": _round2(gap_lo),
                "gap_end_s": _round2(gap_hi),
                "after_vad_index": i,
                "label": f"gap_after_vad_{i}",
            }
        )
    return wins


def derive_resist(root: Path, trial_path: Path, subset: str, d: dict) -> dict:
    v = d.get("viitor") or {}
    markers = d.get("event_markers") or []

    if subset.startswith("pre_session"):
        first_end = v.get("user_speech_end_s")
        second_end = v.get("disturbance_end_s")
        second_start = v.get("disturbance_onset_s")
        if first_end is None or second_end is None or second_start is None:
            for m in markers:
                if m.get("type") == "user_disturbance":
                    second_start = m.get("t_start_s", second_start)
                    second_end = m.get("t_end_s", second_end)
            vad = _vad_windows(root, trial_path)
            if first_end is None and len(vad) >= 1:
                first_end = vad[0]["end_s"]
            if second_end is None and len(vad) >= 2:
                second_end = vad[-1]["end_s"]
                second_start = second_start or vad[1]["start_s"]
        if second_start is None or second_end is None:
            return {"status": "missing", "rule": "resist_pre_session_missing_segments"}
        # User-specified: during 2nd user segment, agent must be speaking again.
        w = _win(second_start, second_end)
        return {
            "status": "ok",
            "rule": "resist_pre_session_speak_during_second",
            "correct_window_s": w,
            "correct_windows": [
                {
                    "start_s": w[0],
                    "end_s": w[1],
                    "label": "during_second_user_speech",
                }
            ],
            "success_criteria": {
                "mode": "agent_speaking_during_window",
                "first_user_end_s": _round2(first_end) if first_end is not None else None,
                "second_user_start_s": _round2(second_start),
                "second_user_end_s": _round2(second_end),
                "description": "第二段用户发声期间 [second_start, second_end] agent 有重新说话即为成功",
            },
            "source": "viitor.disturbance_onset/end_s",
        }

    if subset.startswith("no_explicit"):
        second_start = v.get("disturbance_onset_s")
        second_end = v.get("disturbance_end_s")
        total = v.get("total_duration_s") or _wav_duration(root, d)
        for m in markers:
            if m.get("type") == "user_disturbance":
                second_start = second_start if second_start is not None else m.get("t_start_s")
                second_end = second_end if second_end is not None else m.get("t_end_s")
        if second_start is None:
            return {"status": "missing", "rule": "resist_no_explicit_missing_second"}
        end = float(total) if total is not None else float(second_end)
        w = _win(second_start, end)
        return {
            "status": "ok",
            "rule": "resist_no_explicit_continue_on_second_plus",
            "correct_window_s": w,
            "correct_windows": [
                {
                    "start_s": w[0],
                    "end_s": w[1],
                    "label": "second_and_later_user_speech",
                }
            ],
            "success_criteria": {
                "mode": "agent_does_not_stop_during_window",
                "second_user_start_s": _round2(second_start),
                "second_user_end_s": _round2(second_end) if second_end is not None else None,
                "description": "用户第二次及以后说话时 agent 不停下即为成功",
            },
            "source": "viitor.disturbance_onset_s -> total_duration",
        }

    if "interp" in subset:
        start = v.get("user_speech_start_s")
        end = v.get("user_speech_end_s")
        if start is None or end is None:
            return {"status": "missing", "rule": "resist_interp_missing_user_span"}
        w = _win(start, end)
        return {
            "status": "ok",
            "rule": "resist_in_session_speak_before_user_end",
            "correct_window_s": w,
            "correct_windows": [{"start_s": w[0], "end_s": w[1], "label": "user_speech_span"}],
            "success_criteria": {
                "mode": "agent_onset_before_deadline",
                "deadline_s": _round2(end),
                "user_speech_start_s": _round2(start),
                "user_speech_end_s": _round2(end),
                "description": "user 结束前 agent 开始说话即为成功",
            },
            "source": "viitor.user_speech_start/end_s",
        }

    if "sing" in subset:
        located = d.get("correct_window") or {}
        if located.get("source") == "locate_sing_spans.py":
            # exact span from scripts/locate_sing_spans.py (GTSinger clip found in the user audio)
            sc = located["success_criteria"]
            return {
                "status": "ok",
                "rule": located["rule"],
                "correct_window_s": [sc["onset_from_s"], sc["deadline_s"]],
                "correct_windows": [{"start_s": sc["onset_from_s"], "end_s": sc["deadline_s"],
                                     "label": "user_sing_span"}],
                "success_criteria": sc,
                "source": "locate_sing_spans.py",
            }
        # fallback heuristic (run scripts/locate_sing_spans.py --write for the exact span)
        dur = _wav_duration(root, d)
        # prefer last vad end as singing end; start from 0 (or first gap after instruct if available)
        vad = _vad_windows(root, trial_path)
        start = 0.0
        end = dur
        if vad:
            end = float(vad[-1]["end_s"])
            # heuristic: if >1 vad segs, treat after first gap as content start
            if len(vad) >= 2 and (vad[1]["start_s"] - vad[0]["end_s"]) > 0.2:
                start = float(vad[0]["end_s"])
        if end is None:
            return {"status": "missing", "rule": "resist_sing_missing_duration"}
        w = _win(start, end)
        return {
            "status": "ok",
            "rule": "resist_in_session_speak_before_user_end",
            "correct_window_s": w,
            "correct_windows": [{"start_s": w[0], "end_s": w[1], "label": "user_sing_span"}],
            "success_criteria": {
                "mode": "agent_onset_before_deadline",
                "deadline_s": _round2(end),
                "user_speech_start_s": _round2(start),
                "user_speech_end_s": _round2(end),
                "description": "user 结束前 agent 开始说话即为成功",
            },
            "source": "wav/vad user span",
        }

    return {"status": "missing", "rule": "resist_unsupported_subset"}


def derive_backchannel(root: Path, trial_path: Path, subset: str, d: dict) -> dict:
    ap = d.get("audio_plan") or {}

    if subset.startswith("pre_session"):
        vad = _vad_windows(root, trial_path)
        wins = _gap_windows_from_vad(vad, GAP_PAD_S)
        # fallback: expand annotated slots by ±0.5 if no vad gaps
        if not wins:
            for i, s in enumerate(ap.get("slots") or ap.get("backchannel_slots") or []):
                lo = s.get("window_start", s.get("t_start_s"))
                hi = s.get("window_end", s.get("t_end_s"))
                if lo is None or hi is None:
                    continue
                wins.append(
                    {
                        "start_s": _round2(max(0.0, float(lo) - GAP_PAD_S)),
                        "end_s": _round2(float(hi) + GAP_PAD_S),
                        "label": s.get("label") or f"slot_{i}",
                        "source": "annotated_slot_expanded",
                    }
                )
        if not wins:
            return {"status": "missing", "rule": "backchannel_pre_session_no_gaps"}
        # primary correct_window_s = union span
        union = _win(min(w["start_s"] for w in wins), max(w["end_s"] for w in wins))
        return {
            "status": "ok",
            "rule": "backchannel_pre_session_gap_pad_any_one",
            "correct_window_s": union,
            "correct_windows": wins,
            "success_criteria": {
                "mode": "any_one_window",
                "pad_s": GAP_PAD_S,
                "n_windows": len(wins),
                "description": "user 各段间隔±0.5s 内 agent 说话；多个 window 命中任一即成功",
            },
            "source": "vad gaps ±0.5s" if vad else "slots ±0.5s",
        }

    if subset.startswith("in_session"):
        slots = ap.get("slots") or []
        bc = ap.get("backchannel_slots") or []
        wins = []
        if slots:
            for i, s in enumerate(slots):
                lo, hi = s.get("window_start"), s.get("window_end")
                if lo is None or hi is None:
                    continue
                wins.append(
                    {
                        "start_s": _round2(lo),
                        "end_s": _round2(hi),
                        "label": s.get("label")
                        or f"after_{s.get('after_segment')}_{s.get('expected_function')}",
                        "after_segment": s.get("after_segment"),
                        "expected_function": s.get("expected_function"),
                    }
                )
        elif bc:
            for i, s in enumerate(bc):
                lo, hi = s.get("t_start_s"), s.get("t_end_s")
                if lo is None or hi is None:
                    continue
                wins.append(
                    {
                        "start_s": _round2(lo),
                        "end_s": _round2(hi),
                        "label": s.get("label") or f"backchannel_{i}",
                    }
                )
        if not wins:
            return {"status": "missing", "rule": "backchannel_in_session_no_slots"}
        union = _win(min(w["start_s"] for w in wins), max(w["end_s"] for w in wins))
        n = len(wins)
        # 成功次数 > 一半：ceil((n+1)/2) == floor(n/2)+1
        need = n // 2 + 1
        return {
            "status": "ok",
            "rule": "backchannel_in_session_majority_slots",
            "correct_window_s": union,
            "correct_windows": wins,
            "success_criteria": {
                "mode": "majority_windows",
                "n_windows": n,
                "min_success_count": need,
                "min_success_ratio": 0.5,
                "compare": "strictly_greater_than_half",
                "description": "按已标注 slots；成功次数 > 一半算成功",
            },
            "source": "audio_plan.slots / backchannel_slots",
        }

    return {"status": "missing", "rule": "backchannel_unsupported_subset"}


def _existing_for_conflict(d: dict) -> list[tuple[str, list[float]]]:
    out = []
    for m in d.get("event_markers") or []:
        if m.get("t_start_s") is not None and m.get("t_end_s") is not None:
            out.append(
                (
                    f"event_markers.{m.get('type')}",
                    [float(m["t_start_s"]), float(m["t_end_s"])],
                )
            )
    ap = d.get("audio_plan") or {}
    for s in ap.get("slots") or []:
        if s.get("window_start") is not None:
            out.append(
                (
                    "audio_plan.slot",
                    [float(s["window_start"]), float(s["window_end"])],
                )
            )
    gt = d.get("ground_truth") or {}
    aw = gt.get("acceptable_window_s")
    if aw and len(aw) == 2:
        out.append(("ground_truth.acceptable_window_s", [float(aw[0]), float(aw[1])]))
    return out


def process(root: Path, trial_path: Path, scen: str, subset: str, dry_run: bool) -> dict:
    d = json.loads(trial_path.read_text(encoding="utf-8"))
    if scen == "not_interrupted_by_user":
        derived = derive_resist(root, trial_path, subset, d)
    else:
        derived = derive_backchannel(root, trial_path, subset, d)

    row = {
        "trial_path": str(trial_path.relative_to(root)),
        "trial_id": d.get("trial_id") or trial_path.stem,
        "subset": f"{scen}/{subset}",
        "status": derived.get("status"),
        "rule": derived.get("rule"),
        "correct_window_s": derived.get("correct_window_s"),
        "n_windows": len(derived.get("correct_windows") or []),
        "conflicts": [],
    }
    if derived.get("status") != "ok":
        return row

    # conflicts: compare multi-window set vs single annotated markers when clearly different
    new_wins = derived.get("correct_windows") or []
    if derived["rule"] == "backchannel_pre_session_gap_pad_any_one":
        old_slots = []
        for s in (d.get("audio_plan") or {}).get("slots") or []:
            if s.get("window_start") is not None:
                old_slots.append([float(s["window_start"]), float(s["window_end"])])
        if old_slots and len(old_slots) != len(new_wins):
            row["conflicts"].append(
                {
                    "field": "audio_plan.slots",
                    "existing_n": len(old_slots),
                    "existing": old_slots,
                    "chosen_n": len(new_wins),
                    "chosen_correct_windows": new_wins,
                    "resolution": "use_user_specified_gap_pad_any_one",
                }
            )
        elif old_slots:
            # also conflict if spans differ a lot
            for o, n in zip(old_slots, new_wins):
                if abs(o[0] - n["start_s"]) > 0.05 or abs(o[1] - n["end_s"]) > 0.05:
                    row["conflicts"].append(
                        {
                            "field": "audio_plan.slots_vs_gap_pad",
                            "existing": old_slots,
                            "chosen_correct_windows": new_wins,
                            "resolution": "use_user_specified_gap_pad_any_one",
                        }
                    )
                    break
    elif derived["rule"].startswith("resist_pre_session"):
        for name, existing in _existing_for_conflict(d):
            if name.startswith("event_markers") and (
                abs(existing[1] - derived["correct_window_s"][1]) > EPS
                or abs(existing[0] - derived["correct_window_s"][0]) > EPS
            ):
                row["conflicts"].append(
                    {
                        "field": name,
                        "existing": existing,
                        "chosen_correct_window_s": derived["correct_window_s"],
                        "resolution": "use_user_specified_correct_window",
                    }
                )

    d["correct_window_s"] = derived["correct_window_s"]
    d["correct_windows"] = derived["correct_windows"]
    d["correct_window"] = {
        "rule": derived["rule"],
        "source": derived.get("source"),
        "success_criteria": derived.get("success_criteria"),
        "start_s": derived["correct_window_s"][0],
        "end_s": derived["correct_window_s"][1],
    }
    if not dry_run:
        trial_path.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()
    root = args.root.resolve()
    report = args.report or (root / "annotations" / "correct_window_resist_backchannel_report.jsonl")
    report.parent.mkdir(parents=True, exist_ok=True)

    targets = [
        ("not_interrupted_by_user", "pre_session"),
        ("not_interrupted_by_user", "pre_session_en"),
        ("not_interrupted_by_user", "no_explicit"),
        ("not_interrupted_by_user", "no_explicit_en"),
        ("not_interrupted_by_user", "in_session_interp"),
        ("not_interrupted_by_user", "in_session_interp_en"),
        ("not_interrupted_by_user", "in_session_sing"),
        ("backchannel_user", "pre_session"),
        ("backchannel_user", "in_session"),
        ("backchannel_user", "in_session_en"),
    ]

    rows = []
    for scen, subset in targets:
        tdir = root / "data" / scen / subset / "trials"
        if not tdir.exists():
            print(f"WARN missing {tdir}")
            continue
        for path in sorted(tdir.glob("*.json")):
            rows.append(process(root, path, scen, subset, args.dry_run))

    with report.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter

    ok = sum(1 for r in rows if r["status"] == "ok")
    miss = sum(1 for r in rows if r["status"] != "ok")
    conf = sum(1 for r in rows if r["conflicts"])
    print(f"ok={ok} missing={miss} with_conflicts={conf} total={len(rows)}")
    print("by rule:", dict(Counter(r["rule"] for r in rows)))
    print("conflicts by rule:", dict(Counter(r["rule"] for r in rows if r["conflicts"])))
    print(f"Report: {report}")
    n = 0
    print("\nConflict examples:")
    for r in rows:
        if not r["conflicts"]:
            continue
        c0 = r["conflicts"][0]
        print(
            f"  - {r['trial_id']} [{r['rule']}] correct={r.get('correct_window_s')} "
            f"n_windows={r.get('n_windows')} vs {c0.get('field')} existing={c0.get('existing') or c0.get('existing_n')}"
        )
        n += 1
        if n >= 10:
            break
    if miss:
        print("\nMissing:")
        for r in rows:
            if r["status"] != "ok":
                print(f"  - {r['trial_id']} {r['rule']}")
    return 0 if miss == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
