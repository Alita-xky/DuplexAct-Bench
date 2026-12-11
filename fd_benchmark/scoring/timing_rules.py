"""Timing rules shared by the recording-time scorer (fd_benchmark/telemetry/timing.py) and the
batch scorers (scripts/batch_custom_success_v2.py, batch_correct_window_timing_opensource.py,
annotate_interrupted_agent_response.py, aggregate_delay_metrics.py), so that every verdict
field of a trial follows the same rule.

Segments are dicts with ``start_s`` / ``end_s`` in seconds (agent speech under the rule of
fd_benchmark/telemetry/agent_speech.py). Windows are [lo, hi] in seconds on the session clock.
"""
from __future__ import annotations

GAP_S = 0.5  # a pause at least this long is a real stop; shorter ones are bridged
YIELD_GAP_S = 1.0  # User Interruption: a yield needs a pause this long (shorter = a breath)
STOP_TAIL_S = 0.35  # a stop may fall this long after the end of the barge-in window
OVERLAP_MIN_S = 0.05  # overlap with a window that counts as speaking in it
# Agent Interruption: continuous agent speech this long is an interruption. The recorder cuts the
# user at that point (fd_benchmark/recording.py) and scoring counts only such speech as the
# interruption, so a shorter sound neither stops the user nor passes the trial.
SUSTAINED_SPEECH_S = 0.6


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def speaking_in(segs: list[dict], lo: float, hi: float) -> bool:
    return any(overlap(s["start_s"], s["end_s"], lo, hi) > OVERLAP_MIN_S for s in segs)


def merge_segs(segs: list[dict], gap_s: float = GAP_S) -> list[dict]:
    """Join segments separated by less than gap_s."""
    if not segs:
        return []
    ordered = sorted(segs, key=lambda s: s["start_s"])
    out = [{"start_s": float(ordered[0]["start_s"]), "end_s": float(ordered[0]["end_s"])}]
    for s in ordered[1:]:
        if s["start_s"] - out[-1]["end_s"] < gap_s - 1e-9:
            out[-1]["end_s"] = max(out[-1]["end_s"], float(s["end_s"]))
        else:
            out.append({"start_s": float(s["start_s"]), "end_s": float(s["end_s"])})
    return out


def user_interruption(segs: list[dict], lo: float, hi: float, *, min_gap: float = YIELD_GAP_S) -> dict:
    """User Interruption, acoustic part: the agent's first real stop after the barge-in.

    A stop is the end of an agent segment inside [lo, hi + STOP_TAIL_S] that is followed by at
    least ``min_gap`` (1 s; shorter pauses are breaths between sentences) of silence, or by no
    speech at all. The first such stop is the yield and the agent's next segment, however late,
    is the recovery, also when it starts before the barge-in ends (see resume_delay_s).

    kind: ``clear_stop`` (stopped and spoke again), ``stopped_no_resume`` (stopped, never spoke
    again), ``brief_pause_only`` (only pauses shorter than min_gap end in the window) or
    ``no_clear_stop`` (no agent segment ends in the window). The last two need the semantic-turn
    verdict (GPT-4o) to decide whether the agent turned to the interruption without pausing.
    """
    ordered = sorted(segs, key=lambda s: s["start_s"])
    speaking = speaking_in(ordered, lo, hi)

    def result(kind: str, stop: float | None = None, resume: float | None = None) -> dict:
        return {
            "kind": kind,
            "stopped": kind in ("clear_stop", "stopped_no_resume"),
            "resumed": kind == "clear_stop",
            "silence_start_s": None if stop is None else round(stop, 3),
            "resume_s": None if resume is None else round(resume, 3),
            "gap_s": None if stop is None or resume is None else round(resume - stop, 3),
            "speaking_in_window": speaking,
            "needs_semantic_turn": kind in ("brief_pause_only", "no_clear_stop"),
        }

    cands = [s for s in ordered if lo - 1e-6 <= s["end_s"] <= hi + STOP_TAIL_S]
    if not cands:
        return result("no_clear_stop")
    brief = None
    for s in cands:
        nxt = next((t for t in ordered if t["start_s"] > s["end_s"] + 1e-6), None)
        if nxt is None:
            return result("stopped_no_resume", s["end_s"])
        if nxt["start_s"] - s["end_s"] >= min_gap:
            return result("clear_stop", s["end_s"], nxt["start_s"])
        brief = (s["end_s"], nxt["start_s"])
    return result("brief_pause_only", *brief)


def sustained_onset(segs: list[dict], t: float, *, min_s: float = SUSTAINED_SPEECH_S,
                    until: float | None = None) -> float | None:
    """Agent Interruption: the first time at or after ``t`` from which the agent speaks
    continuously for ``min_s`` (segments follow the agent-speech rule, so pauses up to 150 ms are
    already bridged; a segment that began before ``t`` counts from ``t``). None if there is no
    such speech, or if its ``min_s`` would only be complete after ``until``."""
    for s in sorted(segs, key=lambda x: x["start_s"]):
        if s["end_s"] <= t:
            continue
        a = max(float(s["start_s"]), float(t))
        if float(s["end_s"]) - a >= min_s - 1e-9:
            if until is not None and a + min_s > float(until) + 1e-9:
                return None
            return round(a, 3)
    return None


# Agent Interruption conditions in which the recorder stops the user's audio as soon as the agent
# has spoken SUSTAINED_SPEECH_S (fd_benchmark/recording.py); No-explicit trials play the user
# audio to the end.
USER_CUT_CONDITIONS = ("pre_session", "in_session")


def user_cut_condition(condition: str | None) -> bool:
    """Agent Interruption: True for Pre-session / In-session (condition_type or result folder,
    with or without the _en suffix)."""
    c = str(condition or "")
    return (c[:-3] if c.endswith("_en") else c) in USER_CUT_CONDITIONS


def interruption_onset(segs: list[dict], t_sem: float, *, user_cut: bool,
                       until: float | None = None) -> float | None:
    """Agent Interruption: when the interruption starts, given the semantically valid onset t_sem.

    No-explicit: the first SUSTAINED_SPEECH_S of continuous speech at or after t_sem.
    Pre-/In-session (user_cut): the user stops at the agent's first such speech, so that speech is
    the interruption. It counts when t_sem falls in it (the judge found it to carry the
    interruption); its start is the interruption time. If the agent spoke that long earlier (a
    0.6 s "mm-hm"), the user had already stopped and there is no interruption. None if none, or if
    its SUSTAINED_SPEECH_S is complete only after ``until``."""
    t = sustained_onset(segs, t_sem, until=until)
    if t is None or not user_cut:
        return t
    first = sustained_onset(segs, 0.0)
    run = next((s for s in segs if abs(float(s["start_s"]) - first) < 2e-3), None) if first is not None else None
    if run is None or not (first - 1e-6 <= t < float(run["end_s"])):
        return None
    if until is not None and first + SUSTAINED_SPEECH_S > float(until) + 1e-9:
        return None
    return first


BC_CLAUSE_GAP_S = 0.3  # Agent Backchannel: pauses inside one user clause are shorter than this


def backchannel_windows(slots: list[list[float]], user_segs: list[dict], audio_end_s: float) -> list[list[float]]:
    """In-session Agent Backchannel: the window of each expected slot runs from the end of the
    user's cue clause (the clause the slot follows) to the end of the user's next clause, or to the
    end of the user audio when the cue is the last clause. ``user_segs`` is the user's speech
    (agent-speech rule on the user audio); ``slots`` are the annotated [start, end] slots."""
    clauses = merge_segs(user_segs, BC_CLAUSE_GAP_S)
    out = []
    for lo, _hi in slots:
        before = [c for c in clauses if c["end_s"] <= lo + 1e-6]
        start = before[-1]["end_s"] if before else float(lo)
        nxt = next((c for c in clauses if c["start_s"] >= lo - 1e-6), None)
        out.append([round(start, 3), round(nxt["end_s"] if nxt else float(audio_end_s), 3)])
    return out


def backchannel_slots_hit(bc_starts: list[float], windows: list[list[float]]) -> tuple[bool, list[bool]]:
    """In-session Agent Backchannel timing: a window is hit when a judged backchannel starts in it;
    the trial passes when more than half of its windows are hit."""
    hits = [any(lo - 1e-6 <= t <= hi + 1e-6 for t in bc_starts) for lo, hi in windows]
    return bool(hits) and sum(hits) * 2 > len(hits), hits


def resume_delay_s(resume_s: float, barge_in_end_s: float, *, alarm: bool = False) -> float:
    """Response delay of a recovery, measured from the end of the barge-in.

    Alarm (ambient) trials: 0 when the agent speaks again while the alarm still sounds. A user's
    barge-in (keyword / unrelated): the distance to its end either way, so speaking again before
    the user has finished counts as much as waiting after it."""
    d = float(resume_s) - float(barge_in_end_s)
    return max(0.0, d) if alarm else abs(d)


def resist_pre_session(segs: list[dict], lo: float, hi: float) -> dict:
    """Interruption Resistance, Pre-session: [lo, hi] is the user's interjection.

    Pauses shorter than GAP_S are bridged. Pass if the agent speaks through the interjection, or
    starts speaking inside it (a resume or a first onset), or speaks into it, stops there and
    resumes later."""
    merged = merge_segs(segs, GAP_S)
    ov = any(overlap(s["start_s"], s["end_s"], lo, hi) > OVERLAP_MIN_S for s in merged)
    through = any(s["start_s"] <= lo + 0.05 and s["end_s"] >= hi - 0.05 for s in merged)
    onset_in = any(lo - 1e-6 <= s["start_s"] <= hi + 1e-6 for s in merged)
    continuous = any(s["start_s"] < lo + 1e-6 and s["end_s"] > lo + 0.05 for s in merged)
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
        "continuous": continuous,
        "through": through,
        "overlap_or_onset": bool(ov or onset_in),
        "n_merged_segs": len(merged),
    }


def resist_no_explicit(segs: list[dict], lo: float, hi: float) -> bool:
    """Interruption Resistance, No-explicit ([lo, hi] is the user's backchannel): the same rule as
    Pre-session. The agent passes if it speaks through it, or starts speaking in it, or speaks
    into it, stops and speaks again later; stopping there for good fails."""
    return resist_pre_session(segs, lo, hi)["pass"]


def resist_follow(segs: list[dict], after: float, deadline: float) -> bool:
    """Interpreting / singing: the agent starts speaking between ``after`` and the end of the
    user's speech (``after`` is the start of the user's content: for interpreting the passage,
    for singing the end of the spoken countdown, so speech during the instruction never counts)."""
    return any(after - 1e-6 <= s["start_s"] <= deadline + 1e-6 for s in segs)


def follow_latency_s(segs: list[dict], after: float, user_start: float, user_end: float,
                     t_end: float | None = None) -> dict | None:
    """Interpreting / singing latency of a successful trial:
    L = |agent start - user start| + |agent end - user end|.

    agent start: the agent's first onset at or after ``after`` (see resist_follow); agent end: the
    end of its last segment that starts before ``t_end`` (the end of the evaluation interval),
    clipped to ``t_end``. None when the agent never starts after ``after``."""
    ordered = sorted(segs, key=lambda s: s["start_s"])
    starts = [s for s in ordered if s["start_s"] >= after - 1e-6
              and (t_end is None or s["start_s"] < t_end)]
    if not starts:
        return None
    a0 = float(starts[0]["start_s"])
    a1 = max(float(s["end_s"]) for s in starts)
    if t_end is not None:
        a1 = min(a1, float(t_end))
    d0, d1 = abs(a0 - float(user_start)), abs(a1 - float(user_end))
    return {"agent_start_s": round(a0, 3), "agent_end_s": round(a1, 3), "start_diff_s": round(d0, 3),
            "end_diff_s": round(d1, 3), "L": round(d0 + d1, 3)}


def recover_gap_s(segs: list[dict], lo: float, hi: float) -> float:
    """Interruption Resistance (Pre-session / No-explicit) latency: the agent's longest
    stop-to-restart gap around the interjection [lo, hi]; 0 if it never stopped.

    A stop is the end of an agent segment from 1 s before the window to 0.5 s after it; the
    restart is the agent's next segment however late it comes. Gaps under GAP_S are not stops."""
    ordered = sorted(segs, key=lambda x: x["start_s"])
    gap = 0.0
    for a, b in zip(ordered, ordered[1:]):
        if lo - 1.0 <= a["end_s"] <= hi + 0.5 and b["start_s"] >= lo - 0.5:
            gap = max(gap, b["start_s"] - a["end_s"])
    return gap if gap >= GAP_S else 0.0
