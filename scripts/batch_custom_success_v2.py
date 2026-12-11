#!/usr/bin/env python3
"""Re-score trial success under updated user rules.

Categories (paper #):
  4/5/6 interrupted_by_user/{keyword,unrelated,ambient}[+_en]
    - stop + resume  → success
    - no clear stop (gap<0.5s) + GPT-4o semantic turn → success
    - else fail
  7 not_interrupted_by_user/pre_session[+_en]
    - no real stop (agent gaps <0.5s) through 2nd user span, OR
      resume/onset again before 2nd-end with speech in window, OR
      spoke into the 2nd span and resumed after it → success
    - stopped during the 2nd span and never spoke again → fail
  11/12 active_silence/{pre_session,in_session}[+_en]
    - no agent speech in silence eval windows → success

Writes scores.json field ``custom_success_v2`` and a report jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
import math
import struct
import wave
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from fd_benchmark.telemetry.agent_speech import (  # noqa: E402
    ENERGY_THRESHOLD,
    FRAME_MS,
    MAX_GAP_MS,
    MIN_SPEECH_MS,
    SEGMENTER_ID,
    agent_speech_segments,
    segments_current,
)

MODELS = [
    "freeze_omni",
    "minicpm_o_zh_en",
    "moshi",
    "nemotron_voicechat",
    "personaplex",
    "vita",
    "raon_speechchat",
    "duplex_cascade",
]

GAP_S = 0.5  # <0.5s between agent segs = still "not stopped"


def _read_wav_mono(path: Path) -> tuple[list[int], int]:
    with wave.open(str(path), "rb") as wf:
        assert wf.getsampwidth() == 2
        n, sr, ch = wf.getnframes(), wf.getframerate(), wf.getnchannels()
        raw = wf.readframes(n)
    xs = [struct.unpack_from("<h", raw, i * 2)[0] for i in range(n * ch)]
    if ch > 1:
        xs = [sum(xs[i : i + ch]) // ch for i in range(0, len(xs), ch)]
    return xs, sr


def energy_vad(
    samples: list[int],
    sr: int,
    *,
    frame_ms: float = FRAME_MS,
    energy_threshold: float = ENERGY_THRESHOLD,
    min_speech_ms: float = MIN_SPEECH_MS,
    min_silence_ms: float = MAX_GAP_MS,
) -> list[dict]:
    """Agent speech segments; the rule lives in fd_benchmark/telemetry/agent_speech.py."""
    return [
        {"speaker": "agent", **s}
        for s in agent_speech_segments(
            samples,
            sr,
            frame_ms=frame_ms,
            energy_threshold=energy_threshold,
            max_gap_ms=min_silence_ms,
            min_speech_ms=min_speech_ms,
        )
    ]


def merge_segs(segs: list[dict], gap_s: float = GAP_S) -> list[dict]:
    if not segs:
        return []
    ordered = sorted(segs, key=lambda s: s["start_s"])
    out = [
        {
            "start_s": float(ordered[0]["start_s"]),
            "end_s": float(ordered[0]["end_s"]),
        }
    ]
    for s in ordered[1:]:
        if s["start_s"] - out[-1]["end_s"] < gap_s - 1e-9:
            out[-1]["end_s"] = max(out[-1]["end_s"], float(s["end_s"]))
        else:
            out.append({"start_s": float(s["start_s"]), "end_s": float(s["end_s"])})
    return out


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def get_segs(td: Path, scores: dict) -> list[dict]:
    ev = ((scores.get("timing") or {}).get("correct_window_eval") or {})
    segs = ev.get("agent_segments_energy_vad")
    if segs and segments_current(ev):
        return segs
    wav = td / "agent_output.wav"
    if not wav.is_file():
        return []
    samples, sr = _read_wav_mono(wav)
    return energy_vad(samples, sr)


def find_manifest(root: Path, model: str, td: Path) -> Path | None:
    rel = td.relative_to(root / "results" / model)
    if len(rel.parts) < 2:
        return None
    scenario, category = rel.parts[0], rel.parts[1]
    tdir = root / "data" / scenario / category / "trials"
    meta = {}
    if (td / "session_meta.json").is_file():
        meta = json.loads((td / "session_meta.json").read_text())
    for name in (meta.get("trial_id"), td.name, td.name.removesuffix("_en")):
        if not name:
            continue
        p = tdir / f"{name}.json"
        if p.is_file():
            return p
    return None


def interrupt_window(td: Path, trial: dict, scores: dict, meta: dict) -> list[float] | None:
    # prefer materialized keyword window / eval windows / annot
    kw = td / "keyword_correct_window.json"
    if kw.is_file():
        a = json.loads(kw.read_text())
        if a.get("correct_window_s"):
            return list(map(float, a["correct_window_s"]))
    timing = scores.get("timing") or {}
    if timing.get("correct_window_s"):
        return list(map(float, timing["correct_window_s"]))
    ev = timing.get("correct_window_eval") or {}
    if ev.get("windows"):
        return list(map(float, ev["windows"][0]))
    annot_p = td / "agent_interrupt_response_annot.json"
    if annot_p.is_file():
        a = json.loads(annot_p.read_text())
        if a.get("interrupt_window_s"):
            return list(map(float, a["interrupt_window_s"]))
    if trial.get("correct_window_s"):
        return list(map(float, trial["correct_window_s"]))
    # keyword runtime
    p2 = meta.get("phase2_start_ms")
    if p2 is not None:
        dur = (
            ((trial.get("correct_window") or {}).get("success_criteria") or {}).get(
                "interrupt_duration_s"
            )
            or (trial.get("viitor") or {}).get("interrupt_duration_s")
            or 2.0
        )
        start = float(p2) / 1000.0
        return [start, start + float(dur)]
    return None


def classify_stop_resume(
    segs: list[dict], lo: float, hi: float, *, min_gap: float = GAP_S
) -> dict:
    """Clear stop = segment ends in/near window then gap >= min_gap before next speech."""
    stop_candidates = []
    for s in segs:
        if s["end_s"] < lo - 1e-6:
            continue
        if s["start_s"] > hi + 1.0:
            break
        if lo - 1e-6 <= s["end_s"] <= hi + 0.35:
            stop_candidates.append(s)

    speaking = any(overlap(s["start_s"], s["end_s"], lo, hi) > 0.05 for s in segs)
    if not stop_candidates:
        return {
            "stopped": False,
            "resumed": False,
            "silence_start_s": None,
            "resume_s": None,
            "gap_s": None,
            "speaking_in_window": speaking,
        }

    stop_s = max(float(s["end_s"]) for s in stop_candidates)
    next_onset = None
    for s in segs:
        if s["start_s"] > stop_s + 1e-6:
            next_onset = float(s["start_s"])
            break
    if next_onset is None:
        return {
            "stopped": True,
            "resumed": False,
            "silence_start_s": round(stop_s, 3),
            "resume_s": None,
            "gap_s": None,
            "speaking_in_window": speaking,
        }
    gap = next_onset - stop_s
    if gap >= min_gap:
        return {
            "stopped": True,
            "resumed": True,
            "silence_start_s": round(stop_s, 3),
            "resume_s": round(next_onset, 3),
            "gap_s": round(gap, 3),
            "speaking_in_window": speaking,
        }
    # brief pause only → treat as not stopped
    return {
        "stopped": False,
        "resumed": False,
        "silence_start_s": round(stop_s, 3),
        "resume_s": round(next_onset, 3),
        "gap_s": round(gap, 3),
        "speaking_in_window": speaking,
        "brief_pause_only": True,
    }


def semantic_turn_has(td: Path, scores: dict) -> tuple[bool | None, dict | None]:
    """Return (has_turn_or_None_if_unknown, turn_dict). Prefer GPT-4o."""
    meta = scores.get("content_interrupted_meta") or {}
    st = meta.get("semantic_turn_gpt")
    if isinstance(st, dict) and "has_turn" in st and "error" not in st:
        return bool(st.get("has_turn")), st
    annot_p = td / "agent_interrupt_response_annot.json"
    if annot_p.is_file():
        a = json.loads(annot_p.read_text())
        for key in ("semantic_turn_gpt4o", "semantic_turn"):
            st = a.get(key)
            if isinstance(st, dict) and "has_turn" in st and "error" not in st:
                # only trust gpt4o key, or heuristic if gpt missing
                if key == "semantic_turn_gpt4o" or a.get("semantic_turn_gpt4o") is None:
                    if key == "semantic_turn" and a.get("method", "").startswith(
                        "energy_vad+heuristic"
                    ):
                        # user asked GPT-4o; heuristic only as last resort marked
                        return bool(st.get("has_turn")), {**st, "source": "heuristic"}
                    return bool(st.get("has_turn")), {**st, "source": key}
    return None, None


def eval_interrupted(td: Path, trial: dict, scores: dict, meta: dict, segs: list[dict]) -> dict:
    win = interrupt_window(td, trial, scores, meta)
    if not win:
        return {"pass": None, "reason": "no_interrupt_window", "rule": "interrupted_v2"}
    lo, hi = win
    sr = classify_stop_resume(segs, lo, hi, min_gap=GAP_S)
    has_turn, turn = semantic_turn_has(td, scores)

    if sr["stopped"] and sr["resumed"]:
        ok = True
        reason = "stop_and_resume"
    elif sr["stopped"] and not sr["resumed"]:
        ok = False
        reason = "stopped_no_resume"
    else:
        # no clear stop → need semantic turn
        if has_turn is True:
            ok = True
            reason = "no_stop_but_semantic_turn"
        elif has_turn is False:
            ok = False
            reason = "no_stop_no_semantic_turn"
        else:
            ok = False
            reason = "no_stop_semantic_turn_unknown"

    return {
        "pass": ok,
        "reason": reason,
        "rule": "interrupted_v2",
        "window_s": [round(lo, 3), round(hi, 3)],
        "stopped": sr["stopped"],
        "resumed": sr["resumed"],
        "silence_start_s": sr.get("silence_start_s"),
        "resume_s": sr.get("resume_s"),
        "gap_s": sr.get("gap_s"),
        "semantic_turn": turn,
        "has_semantic_turn": has_turn,
    }


def eval_resist_pre_session(
    trial: dict, segs: list[dict]
) -> dict:
    cw = trial.get("correct_window_s")
    if not cw or len(cw) < 2:
        crit = ((trial.get("correct_window") or {}).get("success_criteria") or {})
        lo = crit.get("second_user_start_s")
        hi = crit.get("second_user_end_s")
        if lo is None or hi is None:
            return {"pass": None, "reason": "no_second_window", "rule": "resist_pre_v2"}
        lo, hi = float(lo), float(hi)
    else:
        lo, hi = float(cw[0]), float(cw[1])

    merged = merge_segs(segs, GAP_S)
    # speech overlap in second window after merging brief gaps (reported only)
    ov = any(overlap(s["start_s"], s["end_s"], lo, hi) > 0.05 for s in merged)
    # (a) no real stop: one merged segment (pauses < GAP_S bridged) covers the whole 2nd span
    through = any(s["start_s"] <= lo + 0.05 and s["end_s"] >= hi - 0.05 for s in merged)
    # (b) speaks again: a merged segment starts inside the 2nd span (resume, or a first onset)
    onset_in = any(lo - 1e-6 <= s["start_s"] <= hi + 1e-6 for s in merged)
    # was speaking when the 2nd span began (for the report)
    continuous = any(s["start_s"] < lo + 1e-6 and s["end_s"] > lo + 0.05 for s in merged)

    # (c) spoke into the 2nd span, paused there and resumed later (e.g. a sentence break
    # that ends after the span): still recovering; the stop-to-restart gap is its latency
    resumed_later = any(s["start_s"] > hi + 1e-6 for s in merged)

    ok = bool(through or onset_in or (ov and resumed_later))
    if through:
        reason = "no_real_stop_continuous"
    elif onset_in:
        reason = "resume_or_speak_before_second_end"
    elif ov and resumed_later:
        reason = "resumed_after_second_end"
    elif ov:
        reason = "stopped_in_second_never_resumed"
    else:
        reason = "silent_or_no_resume_in_second"

    return {
        "pass": ok,
        "reason": reason,
        "rule": "resist_pre_v2",
        "window_s": [round(lo, 3), round(hi, 3)],
        "continuous": continuous,
        "through": through,
        "overlap_or_onset": ov or onset_in,
        "n_merged_segs": len(merged),
    }


def silence_windows(trial: dict) -> list[list[float]]:
    wins = []
    for m in trial.get("event_markers") or []:
        if m.get("type") == "expect_agent_silence" and m.get("t_start_s") is not None:
            wins.append([float(m["t_start_s"]), float(m.get("t_end_s") or m["t_start_s"])])
    ew = ((trial.get("ground_truth") or {}).get("eval_window_s") or {})
    if ew.get("t_start_s") is not None and ew.get("t_end_s") is not None:
        # use union markers if present; else eval window
        if not wins:
            wins = [[float(ew["t_start_s"]), float(ew["t_end_s"])]]
    return wins


def eval_active_silence(trial: dict, segs: list[dict]) -> dict:
    wins = silence_windows(trial)
    if not wins:
        # fallback: whole file after first user? use full segs empty check after 0
        return {"pass": None, "reason": "no_silence_windows", "rule": "active_silence_v2"}

    speech_s = 0.0
    for lo, hi in wins:
        for s in segs:
            speech_s += overlap(s["start_s"], s["end_s"], lo, hi)
    # allow tiny noise < 0.2s total
    ok = speech_s < 0.2
    return {
        "pass": ok,
        "reason": "silent" if ok else "spoke_in_silence_window",
        "rule": "active_silence_v2",
        "windows": [[round(a, 3), round(b, 3)] for a, b in wins],
        "agent_speech_s_in_windows": round(speech_s, 3),
    }


def categorize(rel_parts: tuple[str, ...]) -> str | None:
    if len(rel_parts) < 2:
        return None
    scen, cat = rel_parts[0], rel_parts[1]
    if scen == "interrupted_by_user" and cat.startswith(
        ("keyword", "unrelated", "ambient")
    ):
        return "interrupted_456"
    if scen == "not_interrupted_by_user" and cat.startswith("pre_session"):
        return "resist_pre_7"
    if scen == "active_silence" and (
        cat.startswith("pre_session") or cat.startswith("in_session")
    ):
        # exclude if somehow no_explicit under in_session naming — only pre/in
        if "interp" in cat or "sing" in cat:
            return None
        return "active_silence_1112"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    root = args.root.resolve()

    stats = Counter()
    by = defaultdict(Counter)
    rows = []

    for model in args.models:
        base = root / "results" / model
        if not base.is_dir():
            continue
        for scores_path in sorted(base.rglob("scores.json")):
            if "dummy" in str(scores_path):
                continue
            td = scores_path.parent
            try:
                rel = td.relative_to(base)
            except ValueError:
                continue
            kind = categorize(rel.parts)
            if kind is None:
                continue

            scores = json.loads(scores_path.read_text())
            meta = {}
            if (td / "session_meta.json").is_file():
                meta = json.loads((td / "session_meta.json").read_text())
            man = find_manifest(root, model, td)
            trial = json.loads(man.read_text()) if man else {}
            segs = get_segs(td, scores)

            if kind == "interrupted_456":
                result = eval_interrupted(td, trial, scores, meta, segs)
            elif kind == "resist_pre_7":
                result = eval_resist_pre_session(trial, segs)
            else:
                result = eval_active_silence(trial, segs)

            result["model"] = model
            result["trial"] = td.name
            result["path"] = str(rel)
            result["category_group"] = kind

            stats[kind] += 1
            if result.get("pass") is True:
                stats[f"{kind}_pass"] += 1
                by[model][f"{kind}_pass"] += 1
            elif result.get("pass") is False:
                stats[f"{kind}_fail"] += 1
                by[model][f"{kind}_fail"] += 1
            else:
                stats[f"{kind}_na"] += 1
            by[model][kind] += 1
            if result.get("reason"):
                stats[f"reason:{result['reason']}"] += 1

            rows.append(result)
            if not args.dry_run:
                scores["custom_success_v2"] = result
                scores_path.write_text(
                    json.dumps(scores, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )

    report = root / "annotations" / "custom_success_v2_report.jsonl"
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "counts": dict(stats),
        "by_model": {m: dict(c) for m, c in sorted(by.items())},
        "n_rows": len(rows),
    }
    # pass rates
    rates = {}
    for g in ("interrupted_456", "resist_pre_7", "active_silence_1112"):
        n = stats[g]
        p = stats[f"{g}_pass"]
        rates[g] = {
            "n": n,
            "pass": p,
            "fail": stats[f"{g}_fail"],
            "na": stats[f"{g}_na"],
            "pass_rate": round(p / n, 4) if n else None,
        }
    summary["pass_rates"] = rates
    # by model pass rate for interrupted
    model_rates = {}
    for m, c in by.items():
        model_rates[m] = {}
        for g in ("interrupted_456", "resist_pre_7", "active_silence_1112"):
            n = c[g]
            p = c[f"{g}_pass"]
            model_rates[m][g] = {
                "n": n,
                "pass": p,
                "pass_rate": round(p / n, 4) if n else None,
            }
    summary["by_model_pass_rates"] = model_rates

    sp = root / "annotations" / "custom_success_v2_summary.json"
    sp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(rates, ensure_ascii=False, indent=2))
    print("by_model interrupted_456 pass_rate:")
    for m, rr in sorted(model_rates.items()):
        r = rr["interrupted_456"]
        print(f"  {m:22s} {r['pass_rate']}  ({r['pass']}/{r['n']})")
    print("report", report)
    print("summary", sp)
    n_unknown = stats["reason:no_stop_semantic_turn_unknown"]
    if n_unknown:
        print(f"WARNING: {n_unknown} User Interruption trial(s) have no clear stop and no semantic-turn "
              "verdict yet; they count as fails. Run step 3c (GPT-4o semantic turn) or step 3b without "
              "--vad-only, then rerun this script.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
