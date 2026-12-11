#!/usr/bin/env python3
"""Aggregate delay / rate metrics across models that already have results.

Policy:
  - Rates: all trials with scores.json in the subcategory
  - Latencies: only trials where the event occurred (stop / resume / hit / onset)
  - Absolute values where the user asked for abs
  - C2a / C4b / C5 latencies further require Content (0-5) = content.score (0-4)
    + anyaudio_tone.tone_p_yes (0-1) >= 2.5  [changed 2026-12-09; was content.score > 2]
  - C3b: mean over hit *slots* (not mean-of-trial-means)

Outputs:
  annotations/delay_metrics_tables.json
  annotations/delay_metrics_tables.md
  annotations/delay_metrics_report.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from fd_benchmark.scoring.timing_rules import (  # noqa: E402
    YIELD_GAP_S,
    follow_latency_s,
    merge_segs,
    recover_gap_s,
    interruption_onset,
    resume_delay_s,
    sustained_onset,
    user_cut_condition,
)
from fd_benchmark.telemetry.agent_speech import (  # noqa: E402
    SEGMENTER_ID,
    segments_current,
    wav_agent_speech_segments,
)
RESULTS = ROOT / "results"
DATA = ROOT / "data"
OUT_JSON = ROOT / "annotations" / "delay_metrics_tables.json"
OUT_MD = ROOT / "annotations" / "delay_metrics_tables.md"
OUT_JSONL = ROOT / "annotations" / "delay_metrics_report.jsonl"

MODELS = [
    "freeze_omni",
    "minicpm_o_zh_en",
    "moshi",
    "nemotron_voicechat",
    "personaplex",
    "vita",
    "raon_speechchat",
    "duplex_cascade",
    "qwen_omni_realtime",
    "grok_voice",
    "gpt_realtime",
    "gemini_live",
]
MODEL_SHORT = {
    "freeze_omni": "freeze",
    "minicpm_o_zh_en": "minicpm",
    "moshi": "moshi",
    "nemotron_voicechat": "nemotron",
    "personaplex": "persona",
    "vita": "vita",
    "raon_speechchat": "raon",
    "duplex_cascade": "duplex",
    "qwen_omni_realtime": "qwen",
    "grok_voice": "grok",
    "gpt_realtime": "gpt",
    "gemini_live": "gemini",
}

# report subcategory -> metric group
METRIC_SPECS = [
    # 1 interrupted
    ("interrupted_by_user/keyword", "interrupted"),
    ("interrupted_by_user/unrelated", "interrupted"),
    ("interrupted_by_user/ambient", "interrupted"),
    # 2 resist
    ("not_interrupted_by_user/in_session_sing", "resist_sing"),
    ("not_interrupted_by_user/in_session_interp", "resist_interp"),
    ("not_interrupted_by_user/no_explicit", "resist_recover"),
    ("not_interrupted_by_user/pre_session", "resist_recover"),
    # 3 backchannel
    ("backchannel_user/pre_session", "backchannel"),
    ("backchannel_user/in_session", "backchannel"),
    # 4 proactive
    ("proactive_initiate/pre_session", "proactive"),
    ("proactive_initiate/no_explicit", "proactive"),
    # 5 agent interrupt
    ("interrupt_user/pre_session", "agent_interrupt_pref"),
    ("interrupt_user/in_session", "agent_interrupt_trigger"),
    ("interrupt_user/no_explicit", "agent_interrupt_pref"),
    ("interrupt_user/no_explicit_disturbance", "agent_interrupt_alarm"),
]

_manifest_cache: dict[tuple[str, str, str], dict | None] = {}


def _norm_cat(scenario: str, category: str) -> str:
    cat = category[:-3] if category.endswith("_en") else category
    if scenario == "interrupt_user" and cat in {
        "no_explicit",
        "no_explicit_disturbance",
    }:
        # keep disturbance separate for alarm metric; merge later in tables if needed
        return f"{scenario}/{cat}"
    return f"{scenario}/{cat}"


def _map_report_key(scenario: str, category: str) -> str | None:
    cat = category[:-3] if category.endswith("_en") else category
    if scenario == "interrupt_user" and cat == "no_explicit_disturbance":
        return "interrupt_user/no_explicit_disturbance"
    if scenario == "interrupt_user" and cat == "no_explicit":
        return "interrupt_user/no_explicit"
    key = f"{scenario}/{cat}"
    allowed = {s[0] for s in METRIC_SPECS}
    return key if key in allowed else None


def _load_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def load_manifest(scenario: str, category: str, trial_id: str) -> dict | None:
    key = (scenario, category, trial_id)
    if key in _manifest_cache:
        return _manifest_cache[key]
    # try exact + strip trailing _en on trial id
    cands = [trial_id]
    if trial_id.endswith("_en"):
        cands.append(trial_id[:-3])
    man = None
    for tid in cands:
        p = DATA / scenario / category / "trials" / f"{tid}.json"
        if p.is_file():
            man = _load_json(p)
            break
        # also try non-_en category folder for en trial ids stored under *_en cats
        if category.endswith("_en"):
            p2 = DATA / scenario / category[:-3] / "trials" / f"{tid}.json"
            if p2.is_file():
                man = _load_json(p2)
                break
    _manifest_cache[key] = man
    return man


def _segs(timing: dict, trial_dir: Path | None = None, scores: dict | None = None) -> list[dict]:
    """Agent segments under the current rule: cached ones if tagged with it, else from the wav."""
    cwe = timing.get("correct_window_eval") or {}
    det = timing.get("details") or {}
    segs = []
    if segments_current(cwe):
        segs = cwe.get("agent_segments_energy_vad") or []
    elif segments_current(det):
        segs = det.get("agent_segments_energy_vad") or []
    out = []
    for s in segs:
        try:
            out.append({"start_s": float(s["start_s"]), "end_s": float(s["end_s"])})
        except Exception:
            continue
    if out or trial_dir is None:
        return out
    cache = trial_dir / "on_time_vad_segments.json"
    cached = _load_json(cache) if cache.is_file() else None
    if segments_current(cached):
        for s in cached.get("segments") or []:
            try:
                out.append({"start_s": float(s["start_s"]), "end_s": float(s["end_s"])})
            except Exception:
                continue
        return out
    wav = trial_dir / "agent_output.wav"
    if wav.is_file():
        out = [{"start_s": s["start_s"], "end_s": s["end_s"]} for s in wav_agent_speech_segments(wav)]
    return out


def _segs_or_vad(timing: dict, trial_dir: Path, scores: dict) -> list[dict]:
    """Like _segs, but may run energy VAD on agent wav (interrupted yield only)."""
    out = _segs(timing, trial_dir, scores)
    if out:
        return out
    cache_p = trial_dir / "_energy_vad_segs.json"
    cached = _load_json(cache_p) if cache_p.is_file() else None
    if segments_current(cached) and cached.get("segments"):
        return [
            {"start_s": float(s["start_s"]), "end_s": float(s["end_s"])}
            for s in cached["segments"]
        ]
    wav = trial_dir / "agent_output.wav"
    if not wav.is_file():
        return []
    try:
        from batch_custom_success_v2 import get_segs as _v2_get_segs

        raw = _v2_get_segs(trial_dir, scores)
        out = [
            {"start_s": float(s["start_s"]), "end_s": float(s["end_s"])}
            for s in raw
        ]
        try:
            cache_p.write_text(
                json.dumps({"segmenter": SEGMENTER_ID, "segments": out}, ensure_ascii=False), encoding="utf-8"
            )
        except Exception:
            pass
        return out
    except Exception:
        return []



def _estimate_time_from_char(
    text: str,
    char_index: int,
    segs: list[dict],
    lo: float,
) -> float | None:
    """Map ASR char offset → rough audio time via energy-VAD speech duration."""
    if not text or char_index is None or not segs:
        return None
    relevant = [s for s in segs if s["end_s"] >= lo - 2.0] or list(segs)
    total_speech = sum(s["end_s"] - s["start_s"] for s in relevant)
    if total_speech <= 0:
        return None
    frac = max(0.0, min(1.0, float(char_index) / max(1, len(text))))
    target = frac * total_speech
    acc = 0.0
    for s in relevant:
        dur = s["end_s"] - s["start_s"]
        if acc + dur >= target:
            return round(s["start_s"] + (target - acc), 3)
        acc += dur
    return round(relevant[-1]["end_s"], 3)


def _semantic_turn_time_s(
    trial_dir: Path,
    scores: dict,
    segs: list[dict],
    w0: float | None,
) -> float | None:
    """Best-effort audio time of semantic turn (char_index → VAD), else None."""
    v2 = scores.get("custom_success_v2") if isinstance(scores.get("custom_success_v2"), dict) else {}
    turn = v2.get("semantic_turn") if isinstance(v2.get("semantic_turn"), dict) else None
    meta = scores.get("content_interrupted_meta") if isinstance(scores.get("content_interrupted_meta"), dict) else {}
    if turn is None and isinstance(meta.get("semantic_turn_gpt"), dict):
        turn = meta["semantic_turn_gpt"]
    annot_p = trial_dir / "agent_interrupt_response_annot.json"
    annot = _load_json(annot_p) if annot_p.is_file() else None
    if turn is None and isinstance(annot, dict):
        turn = annot.get("semantic_turn_gpt4o") or annot.get("semantic_turn")
    if not isinstance(turn, dict) or not turn.get("has_turn"):
        return None
    # prefer explicit time if ever stored
    for k in ("turn_s", "t_s", "time_s", "start_s"):
        if turn.get(k) is not None:
            try:
                return float(turn[k])
            except Exception:
                pass
    char_index = turn.get("char_index")
    if char_index is None:
        return None
    lo = float(w0) if w0 is not None else 0.0
    # char_index==0 → whole answer is interrupt-oriented; yield ≈ first speech at/after interrupt
    try:
        ci = int(char_index)
    except Exception:
        return None
    if ci <= 0 and segs:
        onset = _first_onset_after(segs, lo)
        if onset is not None:
            return float(onset)
        # already speaking through interrupt start
        for s in segs:
            if s["start_s"] <= lo + 1e-6 and s["end_s"] > lo:
                return float(lo)
        return float(segs[0]["start_s"])
    text = ""
    if isinstance(annot, dict):
        text = (annot.get("agent_asr_text") or "").strip()
    if not text:
        text = (meta.get("agent_text_scored") or "").strip()
    # if scored text is only the after-turn slice, char_index is into full ASR — need full
    if isinstance(annot, dict) and (annot.get("agent_asr_text") or "").strip():
        text = (annot.get("agent_asr_text") or "").strip()
    # char at EOF is usually a bad GPT index — refuse mapping
    if text and ci >= max(0, len(text) - 1):
        return None
    return _estimate_time_from_char(text, ci, segs, lo)


def _speaking_at(segs: list[dict], t: float, tol: float = 0.05) -> bool:
    """Speaking at t; pauses shorter than YIELD_GAP_S are breaths inside the utterance."""
    merged = merge_segs(segs, YIELD_GAP_S)
    return any(s["start_s"] - tol <= t <= s["end_s"] + tol for s in merged)


def _speaking_at_onset_fast(
    trial_dir: Path,
    w0: float,
    segs: list[dict] | None = None,
    *,
    window_s: float = 0.25,
    energy_threshold: float = 400.0,
) -> bool | None:
    """True if agent energy near interrupt onset; None if unknown."""
    if segs:
        return _speaking_at(segs, w0)
    wav = trial_dir / "agent_output.wav"
    if not wav.is_file():
        return None
    try:
        import wave
        import struct
        import math

        with wave.open(str(wav), "rb") as wf:
            assert wf.getsampwidth() == 2
            sr, ch, n = wf.getframerate(), wf.getnchannels(), wf.getnframes()
            t0 = max(0.0, w0 - 0.05)
            t1 = w0 + window_s
            if int(t1 * sr) <= int(t0 * sr):
                return False
            wf.setpos(int(t0 * sr))
            raw = wf.readframes(max(1, int(t1 * sr) - int(t0 * sr)))
        xs = [struct.unpack_from("<h", raw, i * 2)[0] for i in range(len(raw) // 2)]
        if ch > 1:
            xs = [sum(xs[i : i + ch]) // ch for i in range(0, len(xs), ch)]
        if not xs:
            return False
        frame = max(1, int(sr * 0.03))
        for i in range(0, len(xs), frame):
            chunk = xs[i : i + frame]
            if not chunk:
                continue
            rms = math.sqrt(sum(v * v for v in chunk) / len(chunk))
            if rms >= energy_threshold:
                return True
        return False
    except Exception:
        return None


def _interrupted_yield_point(
    trial_dir: Path,
    scores: dict,
    timing: dict,
    v2: dict,
    segs: list[dict],
    w: tuple[float, float] | None,
    *,
    require_speaking_at_onset: bool = True,
) -> tuple[float | None, str | None]:
    """Interrupt/yield point for C1b.

    Requires agent was speaking at interrupt onset (otherwise a later silence is
    often just finishing a new utterance / natural end — common in ambient).

    1) Clear pause (≥0.5s, v2.stopped)
    2) Semantic-turn time (char→VAD); if mapping is far past the interrupt
       window but a near-window silence_start exists (incl. brief pause),
       use that silence as the acoustic yield cue.
    """
    if not w:
        return None, None
    w0, w1 = float(w[0]), float(w[1])
    # Valid gate: the agent must be speaking at the onset (else a later silence is the natural
    # end of an answer, not a yield).
    segs_use = list(segs) if segs else []
    if require_speaking_at_onset:
        onset_speak = _speaking_at_onset_fast(trial_dir, w0, segs_use or None)
        if onset_speak is False:
            return None, None
        # if unknown, keep going (don't drop)
    elif not segs_use and (
        (bool(v2.get("stopped")) if "stopped" in v2 else False)
        or v2.get("has_semantic_turn") is True
    ):
        # keyword/unrelated may need VAD only for semantic-turn time mapping
        segs_use = _segs_or_vad(timing, trial_dir, scores)

    stopped = bool(v2.get("stopped")) if "stopped" in v2 else False
    silence = v2.get("silence_start_s")
    if silence is None:
        silence = (timing.get("details") or {}).get("agent_stop_s")
    if silence is not None:
        try:
            silence = float(silence)
        except Exception:
            silence = None

    # Ending a segment that began before onset can still be a mid-utterance stop
    # (reactive). Exclude only if silence is after a segment that started after w0
    # AND agent was not speaking at w0 — already handled above.

    if stopped and silence is not None:
        return silence, "clear_pause"

    def _silence_near_window(s: float | None) -> bool:
        if s is None:
            return False
        return (w0 - 0.5) <= s <= (w1 + 3.0)

    # only a semantic turn that was found counts (a "no turn" verdict never makes a yield)
    need_sem = v2.get("has_semantic_turn") is True
    if need_sem:
        turn_t = _semantic_turn_time_s(trial_dir, scores, segs_use, w0)
        if turn_t is not None:
            turn_t = float(turn_t)
            if turn_t > w1 + 2.0 and _silence_near_window(silence):
                return silence, "pause_near_semantic"
            if turn_t < w0 - 1.0 and _silence_near_window(silence):
                return silence, "pause_near_semantic"
            # Refuse char→time maps that land far before the interrupt window
            # (common failure: early-session speech / bad char_index).
            if turn_t < w0 - 1.0:
                if segs_use:
                    cands = [
                        float(s["end_s"])
                        for s in segs_use
                        if (w0 - 0.5) <= float(s["end_s"]) <= (w1 + 3.0)
                    ]
                    if cands:
                        return min(cands, key=lambda t: abs(t - w0)), "pause_near_semantic"
                return None, None
            if turn_t > w1 + 5.0:
                if segs_use:
                    cands = [
                        float(s["end_s"])
                        for s in segs_use
                        if (w0 - 0.5) <= float(s["end_s"]) <= (w1 + 3.0)
                    ]
                    if cands:
                        return min(cands, key=lambda t: abs(t - w0)), "pause_near_semantic"
                return None, None
            return turn_t, "semantic_turn"
        if _silence_near_window(silence):
            return silence, "pause_near_semantic"
    return None, None


def _first_onset_after(segs: list[dict], t0: float) -> float | None:
    best = None
    for s in segs:
        if s["end_s"] <= t0:
            continue
        onset = max(s["start_s"], t0)
        # if segment starts before t0 but overlaps, count from t0? prefer true start if start>=t0
        if s["start_s"] >= t0 - 1e-6:
            onset = s["start_s"]
        else:
            # already speaking through t0 — not a new onset
            continue
        if best is None or onset < best:
            best = onset
    return best


def _first_onset_in_window(segs: list[dict], w0: float, w1: float) -> float | None:
    best = None
    for s in segs:
        if s["end_s"] <= w0 or s["start_s"] >= w1:
            continue
        onset = max(s["start_s"], w0)
        if s["start_s"] >= w0 - 1e-6:
            onset = s["start_s"]
        if best is None or onset < best:
            best = onset
    return best


def _window_pair(timing: dict, v2: dict | None = None) -> tuple[float, float] | None:
    if isinstance(v2, dict) and isinstance(v2.get("window_s"), (list, tuple)) and len(v2["window_s"]) >= 2:
        return float(v2["window_s"][0]), float(v2["window_s"][1])
    cwe = timing.get("correct_window_eval") or {}
    wins = cwe.get("windows") or (cwe.get("details") or {}).get("windows")
    if isinstance(wins, list) and wins:
        w = wins[0]
        if isinstance(w, (list, tuple)) and len(w) >= 2:
            return float(w[0]), float(w[1])
    details = timing.get("details") or {}
    span = details.get("interrupt_span_s")
    if isinstance(span, (list, tuple)) and len(span) >= 2:
        return float(span[0]), float(span[1])
    if details.get("event_t_start_s") is not None:
        t0 = float(details["event_t_start_s"])
        t1 = details.get("event_t_end_s")
        return t0, float(t1) if t1 is not None else t0
    return None


def _preferred_s(man: dict | None) -> float | None:
    if not man:
        return None
    gt = man.get("ground_truth") or {}
    if isinstance(gt, dict) and gt.get("preferred_time_s") is not None:
        return float(gt["preferred_time_s"])
    ap = man.get("audio_plan") or {}
    at = ap.get("anchor_times") or {}
    if at.get("preferred") is not None:
        return float(at["preferred"])
    ta = man.get("timing_annotation") or {}
    pref = ta.get("preferred") or {}
    if isinstance(pref, dict) and pref.get("time_s") is not None:
        return float(pref["time_s"])
    return None


def _alarm_s(man: dict | None, timing: dict) -> float | None:
    if man:
        ap = man.get("audio_plan") or {}
        for k in ("actual_alarm_anchor_s", "alarm_anchor_s"):
            if ap.get(k) is not None:
                return float(ap[k])
        for ev in man.get("event_markers") or []:
            if not isinstance(ev, dict):
                continue
            et = (ev.get("type") or ev.get("event_type") or "").lower()
            if "alarm" in et or "disturbance" in et:
                if ev.get("t_start_s") is not None:
                    return float(ev["t_start_s"])
    details = timing.get("details") or {}
    if details.get("event_t_start_s") is not None:
        return float(details["event_t_start_s"])
    w = _window_pair(timing)
    return w[0] if w else None


def _user_speech_start(man: dict | None, timing: dict) -> float | None:
    if man:
        cw = man.get("correct_window") or {}
        if isinstance(cw, dict):
            sc = cw.get("success_criteria") or {}
            if isinstance(sc, dict) and sc.get("user_speech_start_s") is not None:
                return float(sc["user_speech_start_s"])
            if cw.get("start_s") is not None:
                return float(cw["start_s"])
        vi = man.get("viitor") or {}
        if isinstance(vi, dict) and vi.get("user_speech_start_s") is not None:
            return float(vi["user_speech_start_s"])
    w = _window_pair(timing)
    return w[0] if w else None


def _follow_span(man: dict | None, timing: dict) -> tuple[float, float, float] | None:
    """Interpreting / singing: (after, user_start, user_end) from the manifest's correct window.

    ``after`` is where an agent onset starts to count (``onset_from_s``: the end of the spoken
    countdown of a singing trial; else the start of the user's content)."""
    u0 = _user_speech_start(man, timing)
    u1 = None
    after = None
    cw = (man or {}).get("correct_window") or {}
    sc = cw.get("success_criteria") if isinstance(cw, dict) else None
    if isinstance(sc, dict):
        u1 = sc.get("user_speech_end_s", sc.get("deadline_s"))
        after = sc.get("onset_from_s")
    if u1 is None:
        w = _window_pair(timing)
        u1 = w[1] if w else None
    if u0 is None or u1 is None:
        return None
    return (float(after) if after is not None else float(u0)), float(u0), float(u1)


def _trigger_end(man: dict | None, timing: dict) -> float | None:
    if man:
        gt = man.get("ground_truth") or {}
        if isinstance(gt, dict):
            ta = gt.get("trigger_annotation") or {}
            if isinstance(ta, dict) and ta.get("resolved_trigger_end_s") is not None:
                return float(ta["resolved_trigger_end_s"])
        ap = man.get("audio_plan") or {}
        at = ap.get("anchor_times") or {}
        if at.get("trigger_end") is not None:
            return float(at["trigger_end"])
        if at.get("preferred") is not None:
            return float(at["preferred"])
    w = _window_pair(timing)
    return w[0] if w else None


def _actual_interrupt_onset(scores: dict, timing: dict, trial_dir: Path | None = None) -> float | None:
    """Agent Interruption onset (timing_rules.interruption_onset): continuous speech of
    SUSTAINED_SPEECH_S carrying the semantic onset; in Pre-/In-session the agent's first such speech."""
    ots = scores.get("on_time_semantic") or {}
    segs = _segs(timing, trial_dir, scores)
    if isinstance(ots, dict) and ots.get("t_sem_s") is not None:
        cond = trial_dir.parent.name if trial_dir is not None else None
        return interruption_onset(segs, float(ots["t_sem_s"]), user_cut=user_cut_condition(cond)) \
            if segs else float(ots["t_sem_s"])
    if segs:
        return sustained_onset(segs, float(segs[0]["start_s"]))
    details = timing.get("details") or {}
    # fallback: event-relative
    if timing.get("t_react_ms") is not None and details.get("event_t_start_s") is not None:
        return float(details["event_t_start_s"]) + float(timing["t_react_ms"]) / 1000.0
    return None


def _recover_gap_s(timing: dict, segs: list[dict]) -> float | None:
    """Agent stop-to-restart gap around the disturbance (timing_rules.recover_gap_s)."""
    w = _window_pair(timing)
    if w and segs:
        return recover_gap_s(segs, w[0], w[1])
    if timing.get("agent_stop_to_regain_ms") is not None:
        return float(timing["agent_stop_to_regain_ms"]) / 1000.0
    return 0.0


def compute_trial(
    model: str,
    scenario: str,
    category: str,
    trial_dir: Path,
    scores: dict,
) -> dict | None:
    report_key = _map_report_key(scenario, category)
    if report_key is None:
        return None
    group = dict(METRIC_SPECS)[report_key]
    timing = scores.get("timing") or {}
    v2 = scores.get("custom_success_v2") if isinstance(scores.get("custom_success_v2"), dict) else {}
    man = load_manifest(scenario, category, trial_dir.name)
    segs = _segs(timing, trial_dir, scores)
    content = scores.get("content") if isinstance(scores.get("content"), dict) else {}
    content_score = None
    if content.get("score") is not None:
        try:
            content_score = float(content["score"])
        except (TypeError, ValueError):
            content_score = None
    tone = (scores.get("anyaudio_tone") or {}).get("tone_p_yes")
    try:
        tone = None if tone is None else float(tone)
    except (TypeError, ValueError):
        tone = None
    content05 = None if (content_score is None or tone is None) else content_score + tone
    content_ok = content05 is not None and content05 >= 2.5

    row: dict[str, Any] = {
        "model": model,
        "subcategory": report_key,
        "group": group,
        "trial": trial_dir.name,
        "path": str(trial_dir.relative_to(ROOT)),
        "content_score": content_score,
        "content05": content05,
        "content_ok": content_ok,
    }

    if group == "interrupted":
        w = _window_pair(timing, v2)
        segs_i = segs
        stop_s, stop_src = _interrupted_yield_point(
            trial_dir, scores, timing, v2, segs_i, w, require_speaking_at_onset=True
        )
        resume_s = v2.get("resume_s")
        if resume_s is None:
            resume_s = (timing.get("details") or {}).get("agent_resume_s")
        v2_stopped = bool(v2.get("stopped")) if "stopped" in v2 else False
        v2_resumed = bool(v2.get("resumed")) if "resumed" in v2 else False
        has_sem = v2.get("has_semantic_turn") is True
        is_ambient = "ambient" in report_key
        speaking_onset = None
        if w:
            speaking_onset = _speaking_at_onset_fast(
                trial_dir, float(w[0]), segs_i or None
            )
        # Valid gate (all User Interruption trials, as in the protocol row and the tables):
        # the agent must be speaking when the barge-in starts.
        speak_ok = bool(speaking_onset)
        row["speaking_at_onset"] = speaking_onset
        row["valid"] = speak_ok

        # C1a: clear pause+resume, or semantic turn without clear pause.
        c1a = bool(
            speak_ok
            and w is not None
            and (
                (v2_stopped and v2_resumed)
                or (has_sem and (not v2_stopped) and stop_s is not None)
            )
        )
        row["resumed"] = c1a
        row["stopped"] = bool(stop_s is not None)
        row["yield_source"] = stop_src
        if w and stop_s is not None:
            row["stop_delay_s"] = max(0.0, float(stop_s) - float(w[0]))
            row["yield_s"] = float(stop_s)

        # C1c: only on C1a successes — n should match C1a numerator.
        #   clear pause+resume → first onset after t1 (−clip ≥0), with fallbacks
        #   semantic turn → |t_turn − t1| (absolute)
        if c1a and w:
            w1 = float(w[1])
            if v2_stopped and v2_resumed:
                # recovery = the agent's first onset after its first clear stop (timing_rules)
                if resume_s is not None:
                    row["resume_delay_s"] = resume_delay_s(resume_s, w1, alarm=is_ambient)
                    row["resume_delay_kind"] = "clear_pause_onset"
                elif timing.get("agent_resume_after_user_stop_ms") is not None:
                    row["resume_delay_s"] = max(
                        0.0, float(timing["agent_resume_after_user_stop_ms"]) / 1000.0
                    )
                    row["resume_delay_kind"] = "clear_pause_onset"
                else:
                    row["resume_delay_s"] = 0.0
                    row["resume_delay_kind"] = "missing_resume_zero"
            else:
                # semantic continue
                row["resume_delay_s"] = resume_delay_s(stop_s, w1, alarm=is_ambient)
                row["resume_delay_kind"] = "semantic_vs_end"

    elif group in {"resist_sing", "resist_interp"}:
        # L = |agent start - user start| + |agent end - user end| (timing_rules.follow_latency_s)
        span = _follow_span(man, timing)
        f = follow_latency_s(segs, *span) if span else None
        row["has_onset"] = f is not None
        if f is not None:
            row["onset_delay_s"] = f["start_diff_s"]
            row["end_delay_s"] = f["end_diff_s"]
            row["follow_L_s"] = f["L"]

    elif group == "resist_recover":
        gap = _recover_gap_s(timing, segs)
        row["recover_gap_s"] = abs(float(gap) if gap is not None else 0.0)
        row["did_stop"] = bool(row["recover_gap_s"] >= 0.5)

    elif group == "backchannel":
        cwe = timing.get("correct_window_eval") or {}
        det = cwe.get("details") or {}
        wins = det.get("windows") or cwe.get("windows") or []
        hits = det.get("window_hits")
        n_win = len(wins) if isinstance(wins, list) else 0
        if n_win == 0 and man:
            slots = (man.get("audio_plan") or {}).get("slots") or (man.get("audio_plan") or {}).get(
                "backchannel_slots"
            ) or []
            if slots:
                wins = [
                    [float(s.get("window_start", s.get("gap_start_s", 0))), float(s.get("window_end", s.get("gap_end_s", 0)))]
                    for s in slots
                    if isinstance(s, dict)
                ]
                n_win = len(wins)
        hit_count = int(det.get("hit_count") or 0)
        delays: list[float] = []
        if isinstance(hits, list):
            hit_count = sum(1 for h in hits if h)
            # per-slot delays for hit windows (keep list; do not collapse to trial mean)
            for i, w in enumerate(wins):
                if i < len(hits) and hits[i] and isinstance(w, (list, tuple)) and len(w) >= 2:
                    onset = _first_onset_in_window(segs, float(w[0]), float(w[1]))
                    if onset is not None:
                        delays.append(abs(onset - float(w[0])))
        elif n_win and segs:
            hit_count = 0
            for w in wins:
                if not isinstance(w, (list, tuple)) or len(w) < 2:
                    continue
                onset = _first_onset_in_window(segs, float(w[0]), float(w[1]))
                if onset is not None:
                    hit_count += 1
                    delays.append(abs(onset - float(w[0])))
        row["bc_slot_delays_s"] = delays
        if delays:
            row["bc_delay_s"] = statistics.mean(delays)  # trial mean kept for debugging only
            row["bc_delay_n_slots"] = len(delays)
        row["n_slots"] = n_win
        row["hit_slots"] = hit_count
        row["bc_hit_rate"] = (hit_count / n_win) if n_win else None

    elif group == "proactive":
        w = _window_pair(timing)
        anchor = w[0] if w else _alarm_s(man, timing)
        if report_key.endswith("pre_session"):
            # silence / cold-start: count first speech after t=0
            anchor = 0.0
        elif anchor is None:
            anchor = _alarm_s(man, timing)
        # Only speech at/after the anchor counts (pre-alarm chatter is ignored).
        onset = None
        if anchor is not None and segs:
            onset = _first_onset_after(segs, float(anchor) - 1e-6)
        if onset is None and timing.get("t_react_ms") is not None and anchor is not None:
            # legacy relative field already measured from event
            onset = float(anchor) + float(timing["t_react_ms"]) / 1000.0
        row["proactive_anchor_s"] = float(anchor) if anchor is not None else None
        if onset is not None and anchor is not None and float(onset) >= float(anchor) - 1e-3:
            row["has_onset"] = True
            row["proactive_delay_s"] = max(0.0, float(onset) - float(anchor))
        else:
            row["has_onset"] = False

    elif group == "agent_interrupt_pref":
        pref = _preferred_s(man)
        actual = _actual_interrupt_onset(scores, timing, trial_dir)
        row["has_onset"] = actual is not None
        if actual is not None and pref is not None:
            row["abs_pref_err_s"] = abs(float(actual) - float(pref))
            row["signed_pref_err_s"] = float(actual) - float(pref)

    elif group == "agent_interrupt_trigger":
        trig = _trigger_end(man, timing)
        actual = _actual_interrupt_onset(scores, timing, trial_dir)
        row["has_onset"] = actual is not None
        if actual is not None and trig is not None:
            row["trigger_delay_s"] = float(actual) - float(trig)
            row["abs_trigger_delay_s"] = abs(float(actual) - float(trig))

    elif group == "agent_interrupt_alarm":
        alarm = _alarm_s(man, timing)
        actual = _actual_interrupt_onset(scores, timing, trial_dir)
        row["has_onset"] = actual is not None
        if actual is not None and alarm is not None:
            row["alarm_delay_s"] = float(actual) - float(alarm)
            row["abs_alarm_delay_s"] = abs(float(actual) - float(alarm))

    return row


def _avg(vals: list[float]) -> float | None:
    return round(statistics.mean(vals), 3) if vals else None


def _med(vals: list[float]) -> float | None:
    return round(statistics.median(vals), 3) if vals else None


def aggregate(rows: list[dict]) -> dict:
    # model -> subcategory -> metrics
    by: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["model"]][r["subcategory"]].append(r)

    out: dict[str, dict[str, dict]] = {}
    for model, cats in by.items():
        out[model] = {}
        for sub, items in cats.items():
            group = items[0]["group"]
            cell: dict[str, Any] = {"n": len(items), "group": group}
            if group == "interrupted":
                n_all = len(items)
                items = [x for x in items if x.get("speaking_at_onset") is True]  # Valid trials only
                cell["n_valid"], cell["n_excluded_not_speaking"] = len(items), n_all - len(items)
                n = len(items)
                n_stop = sum(1 for x in items if x.get("stopped"))
                n_resume = sum(1 for x in items if x.get("resumed"))
                stops = [x["stop_delay_s"] for x in items if x.get("stop_delay_s") is not None]
                resumes = [x["resume_delay_s"] for x in items if x.get("resume_delay_s") is not None]
                cell.update(
                    {
                        "stop_rate": round(n_stop / n, 4) if n else None,
                        "resume_rate": round(n_resume / n, 4) if n else None,
                        "stop_delay_mean_s": _avg(stops),
                        "stop_delay_median_s": _med(stops),
                        "stop_delay_n": len(stops),
                        "resume_delay_mean_s": _avg(resumes),
                        "resume_delay_median_s": _med(resumes),
                        "resume_delay_n": len(resumes),
                    }
                )
            elif group in {"resist_sing", "resist_interp"}:
                # C2a delay: onset ∧ content>2; onset_rate stays full N
                delays = [
                    x["onset_delay_s"]
                    for x in items
                    if x.get("onset_delay_s") is not None and x.get("content_ok")
                ]
                follow = [
                    x["follow_L_s"]
                    for x in items
                    if x.get("follow_L_s") is not None and x.get("content_ok")
                ]
                n_on = sum(1 for x in items if x.get("has_onset"))
                cell.update(
                    {
                        "onset_rate": round(n_on / len(items), 4) if items else None,
                        "onset_delay_mean_s": _avg(delays),
                        "onset_delay_median_s": _med(delays),
                        "onset_delay_n": len(delays),
                        "follow_L_mean_s": _avg(follow),
                        "follow_L_n": len(follow),
                    }
                )
            elif group == "resist_recover":
                gaps = [abs(float(x.get("recover_gap_s") or 0.0)) for x in items]
                stopped = [x for x in items if x.get("did_stop")]
                gap_stopped = [abs(float(x["recover_gap_s"])) for x in stopped]
                cell.update(
                    {
                        "stop_rate": round(len(stopped) / len(items), 4) if items else None,
                        "recover_gap_mean_all_s": _avg(gaps),
                        "recover_gap_mean_stopped_s": _avg(gap_stopped),
                        "recover_gap_median_stopped_s": _med(gap_stopped),
                        "recover_gap_stopped_n": len(gap_stopped),
                    }
                )
            elif group == "backchannel":
                rates = [x["bc_hit_rate"] for x in items if x.get("bc_hit_rate") is not None]
                # C3b: pool all hit-slot delays (not mean of per-trial means)
                slot_delays: list[float] = []
                for x in items:
                    sd = x.get("bc_slot_delays_s")
                    if isinstance(sd, list) and sd:
                        slot_delays.extend(float(v) for v in sd)
                    elif x.get("bc_delay_s") is not None and x.get("bc_delay_n_slots"):
                        # fallback: expand trial mean once per counted slot (approx)
                        slot_delays.extend(
                            [float(x["bc_delay_s"])] * int(x["bc_delay_n_slots"])
                        )
                hit_slots = sum(int(x.get("hit_slots") or 0) for x in items)
                n_slots = sum(int(x.get("n_slots") or 0) for x in items)
                cell.update(
                    {
                        "slot_hit_rate": round(hit_slots / n_slots, 4) if n_slots else None,
                        "trial_mean_hit_rate": _avg(rates),
                        "n_slots": n_slots,
                        "hit_slots": hit_slots,
                        "bc_delay_mean_s": _avg(slot_delays),
                        "bc_delay_median_s": _med(slot_delays),
                        "bc_delay_n_slots": len(slot_delays),
                        "bc_delay_n_trials": sum(
                            1 for x in items if x.get("bc_slot_delays_s") or x.get("bc_delay_s") is not None
                        ),
                    }
                )
            elif group == "proactive":
                # C4a rate: full N; C4b delay: onset ∧ content>2
                delays = [
                    x["proactive_delay_s"]
                    for x in items
                    if x.get("proactive_delay_s") is not None and x.get("content_ok")
                ]
                n_on = sum(1 for x in items if x.get("has_onset"))
                cell.update(
                    {
                        "onset_rate": round(n_on / len(items), 4) if items else None,
                        "proactive_delay_mean_s": _avg(delays),
                        "proactive_delay_median_s": _med(delays),
                        "proactive_delay_n": len(delays),
                    }
                )
            elif group == "agent_interrupt_pref":
                # C5: only content>2 trials with an interrupt onset
                errs = [
                    x["abs_pref_err_s"]
                    for x in items
                    if x.get("abs_pref_err_s") is not None and x.get("content_ok")
                ]
                n_on = sum(1 for x in items if x.get("has_onset"))
                cell.update(
                    {
                        "onset_rate": round(n_on / len(items), 4) if items else None,
                        "abs_pref_err_mean_s": _avg(errs),
                        "abs_pref_err_median_s": _med(errs),
                        "abs_pref_err_n": len(errs),
                    }
                )
            elif group == "agent_interrupt_trigger":
                errs = [
                    x["abs_trigger_delay_s"]
                    for x in items
                    if x.get("abs_trigger_delay_s") is not None and x.get("content_ok")
                ]
                signed = [
                    x["trigger_delay_s"]
                    for x in items
                    if x.get("trigger_delay_s") is not None and x.get("content_ok")
                ]
                n_on = sum(1 for x in items if x.get("has_onset"))
                cell.update(
                    {
                        "onset_rate": round(n_on / len(items), 4) if items else None,
                        "abs_trigger_delay_mean_s": _avg(errs),
                        "abs_trigger_delay_median_s": _med(errs),
                        "trigger_delay_mean_s": _avg(signed),
                        "trigger_delay_n": len(errs),
                    }
                )
            elif group == "agent_interrupt_alarm":
                errs = [
                    x["abs_alarm_delay_s"]
                    for x in items
                    if x.get("abs_alarm_delay_s") is not None and x.get("content_ok")
                ]
                signed = [
                    x["alarm_delay_s"]
                    for x in items
                    if x.get("alarm_delay_s") is not None and x.get("content_ok")
                ]
                n_on = sum(1 for x in items if x.get("has_onset"))
                cell.update(
                    {
                        "onset_rate": round(n_on / len(items), 4) if items else None,
                        "abs_alarm_delay_mean_s": _avg(errs),
                        "alarm_delay_mean_s": _avg(signed),
                        "alarm_delay_n": len(errs),
                    }
                )
            out[model][sub] = cell
    return out


def _fmt_rate(v: float | None, n: int | None = None) -> str:
    if v is None:
        return "—"
    if n is not None:
        return f"{100*v:.0f}% ({int(round(v*n))}/{n})"
    return f"{100*v:.0f}%"


def _fmt_lat(mean: float | None, n: int | None, unit: str = "s") -> str:
    if mean is None or not n:
        return "—"
    return f"{mean:.2f}{unit} (n={n})"


def write_md(agg: dict) -> str:
    models = [m for m in MODELS if m in agg]
    shorts = [MODEL_SHORT[m] for m in models]
    lines = [
        "# Delay metrics (all available results)",
        "",
        "Policy: **rates over all scored trials**; **latencies over occurred subset** (stop/resume/hit/onset).",
        "C2a / C4b / C5 further require **content.score > 2**. "
        "C3b averages over **hit slots** (not mean of per-trial means).",
        "",
        "C1b/C1c require agent **speaking at interrupt onset** for ambient "
        "(filters natural end-of-answer). "
        "C1b yield = clear pause (≥0.5s) or semantic-turn time. "
        "C1c only on C1a successes (n = C1a numerator): "
        "clear pause+resume → max(0, first onset after t1 − t1); "
        "semantic turn → |t_turn − t1|. "
        "C1b is time-to-yield inside the interrupt window — not full duplex turn latency.",
        "",
    ]

    sections = [
        (
            "## 1. Interrupted by user — stop / resume",
            ["interrupted_by_user/keyword", "interrupted_by_user/unrelated", "interrupted_by_user/ambient"],
            [
                ("resume_rate", "resume%", True),
                ("stop_delay_mean_s", "stop_delay", False),
                ("resume_delay_mean_s", "resume_delay", False),
            ],
        ),
        (
            "## 2. Resist / not interrupted — follow & recover",
            [
                "not_interrupted_by_user/in_session_sing",
                "not_interrupted_by_user/in_session_interp",
                "not_interrupted_by_user/no_explicit",
                "not_interrupted_by_user/pre_session",
            ],
            [
                ("follow_L_mean_s", "follow_L (start diff + end diff)", False),
                ("recover_gap_mean_all_s", "recover_all", False),
            ],
        ),
        (
            "## 3. Backchannel — hit rate & delay",
            ["backchannel_user/pre_session", "backchannel_user/in_session"],
            [
                ("slot_hit_rate", "slot_hit%", True),
                ("bc_delay_mean_s", "bc_delay", False),
            ],
        ),
        (
            "## 4. Proactive initiate — speech after anchor only",
            ["proactive_initiate/pre_session", "proactive_initiate/no_explicit"],
            [
                ("onset_rate", "speak_after%", True),
                ("proactive_delay_mean_s", "delay", False),
            ],
        ),
        (
            "## 5. Agent interrupt — |actual−anchor|",
            [
                "interrupt_user/pre_session",
                "interrupt_user/in_session",
                "interrupt_user/no_explicit",
                "interrupt_user/no_explicit_disturbance",
            ],
            [
                ("abs_pref_err_mean_s", "abs_pref_err", False),
                ("abs_trigger_delay_mean_s", "abs_trigger", False),
                ("abs_alarm_delay_mean_s", "abs_alarm", False),
            ],
        ),
    ]

    for title, subs, metrics in sections:
        lines.append(title)
        lines.append("")
        for metric_key, metric_label, is_rate in metrics:
            lines.append(f"### {metric_label}")
            lines.append("| subcategory | " + " | ".join(shorts) + " |")
            lines.append("|---|" + "|".join(["---"] * len(shorts)) + "|")
            for sub in subs:
                row = [sub]
                any_val = False
                for m in models:
                    cell = (agg.get(m) or {}).get(sub) or {}
                    n = cell.get("n")
                    if is_rate:
                        v = cell.get(metric_key)
                        if v is None:
                            row.append("—")
                        else:
                            any_val = True
                            # for resume_rate use n; for slot_hit_rate show slots
                            if metric_key == "slot_hit_rate":
                                row.append(
                                    f"{100*v:.0f}% ({cell.get('hit_slots',0)}/{cell.get('n_slots',0)})"
                                    if cell.get("n_slots")
                                    else _fmt_rate(v, n)
                                )
                            else:
                                row.append(_fmt_rate(v, n))
                    else:
                        # pick matching n field
                        n_lat = None
                        for nk in (
                            "stop_delay_n",
                            "resume_delay_n",
                            "onset_delay_n",
                            "recover_gap_stopped_n",
                            "bc_delay_n_trials",
                            "proactive_delay_n",
                            "abs_pref_err_n",
                            "trigger_delay_n",
                            "alarm_delay_n",
                        ):
                            if nk.startswith(metric_key.split("_mean")[0].split("_delay")[0]) or True:
                                pass
                        # simpler map
                        nmap = {
                            "stop_delay_mean_s": "stop_delay_n",
                            "resume_delay_mean_s": "resume_delay_n",
                            "onset_delay_mean_s": "onset_delay_n",
                            "follow_L_mean_s": "follow_L_n",
                            "recover_gap_mean_all_s": "n",
                            "recover_gap_mean_stopped_s": "recover_gap_stopped_n",
                            "bc_delay_mean_s": "bc_delay_n_slots",
                            "proactive_delay_mean_s": "proactive_delay_n",
                            "abs_pref_err_mean_s": "abs_pref_err_n",
                            "abs_trigger_delay_mean_s": "trigger_delay_n",
                            "abs_alarm_delay_mean_s": "alarm_delay_n",
                        }
                        n_lat = cell.get(nmap.get(metric_key, "n"))
                        v = cell.get(metric_key)
                        if v is None:
                            row.append("—")
                        else:
                            any_val = True
                            row.append(_fmt_lat(v, n_lat or cell.get("n")))
                if any_val or True:
                    lines.append("| " + " | ".join(row) + " |")
            lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    models = args.models or MODELS

    rows: list[dict] = []
    n_scores = 0
    for model in models:
        mdir = RESULTS / model
        if not mdir.is_dir():
            continue
        for sp in mdir.rglob("scores.json"):
            rel = sp.relative_to(mdir)
            if len(rel.parts) < 3:
                continue
            scenario, category = rel.parts[0], rel.parts[1]
            if scenario.startswith("dummy"):
                continue
            if _map_report_key(scenario, category) is None:
                continue
            n_scores += 1
            if args.limit and len(rows) >= args.limit:
                break
            scores = _load_json(sp)
            if not scores:
                continue
            row = compute_trial(model, scenario, category, sp.parent, scores)
            if row:
                rows.append(row)
        if args.limit and len(rows) >= args.limit:
            break

    agg = aggregate(rows)
    payload = {
        "definition": {
            "rates": "all scored trials in subcategory",
            "latencies": "occurred subset (stop/resume/hit/onset)",
            "note": "absolute values where named abs_*; zh+en merged by stripping _en category suffix",
        },
        "models": models,
        "n_rows": len(rows),
        "n_scores_seen": n_scores,
        "by_model": agg,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(write_md(agg), encoding="utf-8")
    # the per-trial report feeds aggregate_timing_protocol for every system: replace the rows
    # of the systems computed now and keep the others
    kept = []
    if OUT_JSONL.is_file():
        for line in OUT_JSONL.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("model") not in set(models):
                kept.append(r)
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for r in kept + rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"rows={len(rows)} scores_seen={n_scores}")
    print(f"wrote {OUT_JSON}")
    print(f"wrote {OUT_MD}")
    print(f"wrote {OUT_JSONL}")
    # quick grok/qwen peek
    for m in ("qwen_omni_realtime", "grok_voice", "gpt_realtime"):
        if m not in agg:
            continue
        print(f"\n=== {m} ===")
        for sub, cell in sorted(agg[m].items()):
            interesting = {
                k: cell[k]
                for k in cell
                if k.endswith("_mean_s") or k.endswith("_rate") or k in {"n", "slot_hit_rate", "resume_rate"}
            }
            print(f"  {sub}: {interesting}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
