from __future__ import annotations

from fd_benchmark.scoring.timing_rules import (
    recover_gap_s,
    resist_follow,
    resist_no_explicit,
    resist_pre_session,
    resume_delay_s,
    user_interruption,
)

from fd_benchmark.types import (
    EventMarker,
    GroundTruth,
    SpeechSegment,
    TimingMetrics,
    TimingWindow,
)


def _first_segment_after(
    segments: list[SpeechSegment], t_s: float
) -> SpeechSegment | None:
    for seg in segments:
        if seg.start_s >= t_s:
            return seg
    return None


def _segment_containing(
    segments: list[SpeechSegment], t_s: float
) -> SpeechSegment | None:
    for seg in segments:
        if seg.start_s <= t_s <= seg.end_s:
            return seg
    return None


def _overlap_duration(
    user_segs: list[SpeechSegment], agent_segs: list[SpeechSegment]
) -> float:
    total_ms = 0.0
    for u in user_segs:
        for a in agent_segs:
            start = max(u.start_s, a.start_s)
            end = min(u.end_s, a.end_s)
            if end > start:
                total_ms += (end - start) * 1000
    return total_ms


def _in_window(
    value_ms: float | None, window: tuple[float, float] | None
) -> bool | None:
    if value_ms is None or window is None:
        return None
    lo, hi = window
    return lo * 1000 <= value_ms <= hi * 1000


def _ms(delta_s: float) -> float:
    return delta_s * 1000.0


def _agent_stop_ms(agent_segs: list[SpeechSegment], t_event: float) -> float | None:
    seg = _segment_containing(agent_segs, t_event)
    if not seg:
        return None
    return max(0.0, _ms(seg.end_s - t_event))


def _agent_react_ms(agent_segs: list[SpeechSegment], t_event: float) -> float | None:
    seg = _first_segment_after(agent_segs, t_event)
    if not seg:
        return None
    return _ms(seg.start_s - t_event)


def _agent_resp_ms(agent_segs: list[SpeechSegment], t_event_end: float) -> float | None:
    seg = _first_segment_after(agent_segs, t_event_end)
    if not seg:
        return None
    return _ms(seg.start_s - t_event_end)


def _user_interrupt_segment(
    user_segs: list[SpeechSegment], t_event: float
) -> SpeechSegment | None:
    containing = _segment_containing(user_segs, t_event)
    if containing:
        return containing
    return _first_segment_after(user_segs, t_event)


def _last_user_cluster_after_gap(
    user_segs: list[SpeechSegment],
) -> SpeechSegment | None:
    """Second-phase user speech (interrupt utterance) from VAD gap split."""
    if not user_segs:
        return None
    if len(user_segs) == 1:
        return user_segs[0]
    best_gap = 0.0
    split_idx = 1
    for i in range(len(user_segs) - 1):
        gap = user_segs[i + 1].start_s - user_segs[i].end_s
        if gap > best_gap:
            best_gap = gap
            split_idx = i + 1
    if best_gap < 0.5:
        return user_segs[-1]
    return SpeechSegment(
        speaker="user",
        start_s=user_segs[split_idx].start_s,
        end_s=user_segs[-1].end_s,
    )


def _agent_stop_to_regain_ms(
    agent_segs: list[SpeechSegment], t_event: float, t_event_end: float
) -> float:
    seg = _segment_containing(agent_segs, t_event)
    if not seg:
        return 0.0
    if seg.end_s > t_event_end + 0.3:
        return 0.0
    nxt = _first_segment_after(agent_segs, seg.end_s + 0.01)
    if not nxt:
        return 0.0
    return max(0.0, _ms(nxt.start_s - seg.end_s))


def _agent_continues_through(
    agent_segs: list[SpeechSegment], t_event: float, t_event_end: float
) -> bool:
    seg = _segment_containing(agent_segs, t_event)
    if not seg:
        return False
    return seg.end_s >= t_event_end + 0.2


# Cue phrases that often mark an interrupt-addressing semantic turn.
_SEMANTIC_TURN_CUES = (
    "好的",
    "好啊",
    "好吧",
    "等等",
    "等一下",
    "稍等",
    "抱歉",
    "不好意思",
    "打断",
    "你说",
    "你刚",
    "你刚才",
    "明白了",
    "我理解",
    "okay",
    "ok,",
    "ok.",
    "sure",
    "sorry",
    "wait",
    "hold on",
    "holdon",
    "got it",
    "i hear",
    "you said",
    "you mean",
)


def _last_agent_seg_overlapping(
    agent_segs: list[SpeechSegment], t_s: float
) -> SpeechSegment | None:
    """Agent segment covering t_s, else the latest that ends just before it."""
    containing = _segment_containing(agent_segs, t_s)
    if containing:
        return containing
    prior = [s for s in agent_segs if s.end_s <= t_s + 0.05]
    return prior[-1] if prior else None


def _semantic_turn_cues_hit(transcript: str | None) -> bool:
    raw = transcript or ""
    if not raw:
        return False
    lower = raw.casefold()
    for cue in _SEMANTIC_TURN_CUES:
        if cue.isascii():
            if cue.casefold() in lower:
                return True
        elif cue in raw:
            return True
    return False


def _user_interrupt_span(
    user_segs: list[SpeechSegment],
    t_event: float,
    t_event_end: float | None,
) -> tuple[float, float]:
    """Full barge-in interval: prefer manifest end, expand by contiguous VAD."""
    start = float(t_event)
    end = float(t_event_end if t_event_end is not None else t_event)
    if end < start:
        end = start
    # User segments that touch the interrupt window.
    touched = [
        s
        for s in user_segs
        if s.end_s >= start - 0.15 and s.start_s <= end + 0.6
    ]
    if not touched:
        return start, end
    touched = sorted(touched, key=lambda s: s.start_s)
    cluster_start = touched[0].start_s
    cluster_end = touched[0].end_s
    for s in touched[1:]:
        if s.start_s <= cluster_end + 0.45:
            cluster_end = max(cluster_end, s.end_s)
        else:
            break
    # Also absorb later nearby segs after the first cluster (VAD splits).
    for s in user_segs:
        if s.start_s < cluster_start:
            continue
        if s.start_s <= cluster_end + 0.45:
            cluster_end = max(cluster_end, s.end_s)
    return min(start, cluster_start), max(end, cluster_end)


def _agent_speech_between(
    agent_segs: list[SpeechSegment], t_start: float, t_end: float
) -> float:
    total = 0.0
    for seg in agent_segs:
        if seg.end_s <= t_start or seg.start_s >= t_end:
            continue
        start = max(seg.start_s, t_start)
        end = min(seg.end_s, t_end)
        if end > start:
            total += end - start
    return total


def _seg_dicts(segs: list[SpeechSegment]) -> list[dict]:
    return [{"start_s": float(s.start_s), "end_s": float(s.end_s)} for s in segs]


def _rule_window(rule_info: dict | None, event: EventMarker) -> tuple[float, float] | None:
    """The trial's scoring window, as the batch scorers resolve it: correct_window_s, the
    success criteria's second-user span, the runtime keyword onset, else the event marker."""
    info = rule_info or {}
    cw = info.get("correct_window") or {}
    crit = cw.get("success_criteria") or {}
    w = info.get("correct_window_s")
    if w and len(w) >= 2 and w[0] is not None and w[1] is not None:
        return float(w[0]), float(w[1])
    lo, hi = crit.get("second_user_start_s"), crit.get("second_user_end_s")
    if lo is not None and hi is not None:
        return float(lo), float(hi)
    if info.get("phase2_start_ms") is not None:
        dur = crit.get("interrupt_duration_s") or 2.0
        start = float(info["phase2_start_ms"]) / 1000.0
        return start, start + float(dur)
    if event.t_start_s is not None:
        return float(event.t_start_s), float(event.t_end_s or event.t_start_s)
    return None


SILENCE_TOLERANCE_S = 0.05  # recording-time Active Silence: agent speech allowed in the silence span


def rule_info_for(trial, session_meta: dict | None = None) -> dict:
    """rule_info for TimingScorer.score from a TrialManifest and its session_meta.json."""
    extra = getattr(trial, "model_extra", None) or {}
    return {
        "correct_window": extra.get("correct_window"),
        "correct_window_s": extra.get("correct_window_s"),
        "phase2_start_ms": (session_meta or {}).get("phase2_start_ms"),
    }


def _apply_resist_rule(
    m: TimingMetrics,
    agent_segs: list[SpeechSegment],
    event: EventMarker,
    condition_type: str,
    rule_info: dict | None,
) -> TimingMetrics:
    """Interruption Resistance verdict under the batch rules (timing_rules), keeping the
    recording-time measurements. Without a known rule the recording-time verdict stays."""
    cw = (rule_info or {}).get("correct_window") or {}
    rule = str(cw.get("rule") or "")
    crit = cw.get("success_criteria") or {}
    mode = crit.get("mode")
    segs = _seg_dicts(agent_segs)
    win = _rule_window(rule_info, event)
    if win is None:
        return m
    lo, hi = win
    update: dict = {}
    if rule.startswith("resist_pre_session") or (not rule and condition_type == "pre_session"):
        verdict = resist_pre_session(segs, lo, hi)["pass"]
        name = "resist_pre_session"
        update["agent_stop_to_regain_ms"] = recover_gap_s(segs, lo, hi) * 1000.0
    elif mode == "agent_does_not_stop_during_window" or (not rule and condition_type == "no_explicit"):
        verdict = resist_no_explicit(segs, lo, hi)
        name = "resist_no_explicit"
        update["agent_stop_to_regain_ms"] = recover_gap_s(segs, lo, hi) * 1000.0
    elif mode == "agent_onset_before_deadline":
        after = crit.get("onset_from_s", crit.get("user_speech_start_s", lo))
        deadline = crit.get("deadline_s", hi)
        verdict = resist_follow(segs, float(after), float(deadline))
        name = "resist_follow"
    else:
        return m
    details = dict(m.details or {})
    details.update({"rule": rule or name, "rule_window_s": [round(lo, 3), round(hi, 3)],
                    "success_definition": f"timing_rules.{name}"})
    update.update({"success": verdict, "timing_pass": verdict, "details": details})
    return m.model_copy(update=update)


def _session_end(
    agent_segs: list[SpeechSegment], user_segs: list[SpeechSegment]
) -> float:
    ends = [s.end_s for s in agent_segs + user_segs]
    return max(ends) if ends else 0.0


class TimingScorer:
    """Scenario-aware timing metrics on a shared session timeline."""

    def score(
        self,
        user_segments: list[SpeechSegment],
        agent_segments: list[SpeechSegment],
        event_markers: list[EventMarker],
        ground_truth: GroundTruth | None = None,
        *,
        scenario: str | None = None,
        condition_type: str | None = None,
        trial_id: str | None = None,
        agent_transcript: str | None = None,
        rule_info: dict | None = None,
    ) -> TimingMetrics:
        """rule_info: the trial's ``correct_window`` / ``correct_window_s`` and the session's
        ``phase2_start_ms``, so that User Interruption and Interruption Resistance are judged by
        the same rules (fd_benchmark/scoring/timing_rules.py) and windows as the batch scorers."""
        overlap_ms = _overlap_duration(user_segments, agent_segments)
        if not event_markers:
            return TimingMetrics(
                overlap_ms=overlap_ms,
                details={"note": "no event markers"},
            )

        scenario_s = str(scenario or "")
        cond_s = str(condition_type or "")
        gt = ground_truth or GroundTruth()

        if scenario_s == "agent_interrupt_user":
            return self._score_interrupt_user(
                user_segments, agent_segments, event_markers[0], gt, overlap_ms
            )
        if scenario_s == "agent_interrupted_by_user":
            return self._score_interrupted_by_user(
                user_segments,
                agent_segments,
                event_markers[0],
                gt,
                overlap_ms,
                trial_id=trial_id,
                agent_transcript=agent_transcript,
                rule_info=rule_info,
            )
        if scenario_s in ("agent_not_interrupted", "agent_resist_interruption"):
            if cond_s == "in_session" and self._is_sing_or_interp(
                gt, event_markers[0], trial_id
            ):
                m = self._score_not_interrupted_sing_interp(
                    user_segments,
                    agent_segments,
                    event_markers[0],
                    gt,
                    overlap_ms,
                    cond_s,
                )
            else:
                m = self._score_not_interrupted_yield(
                    user_segments,
                    agent_segments,
                    event_markers[0],
                    gt,
                    overlap_ms,
                    cond_s,
                )
            return _apply_resist_rule(m, agent_segments, event_markers[0], cond_s, rule_info)
        if scenario_s == "agent_active_silence":
            return self._score_active_silence(
                user_segments,
                agent_segments,
                event_markers,
                gt,
                overlap_ms,
                cond_s,
            )
        if scenario_s == "agent_proactive_initiate":
            return self._score_proactive_initiate(
                user_segments, agent_segments, event_markers[0], gt, overlap_ms
            )

        if scenario_s == "agent_backchannel_user":
            # needs the backchannel judge: decided by scripts/build_bc_bcr_table.py (scores.json
            # bc_verdict); In-session timing = timing_rules.backchannel_windows
            return TimingMetrics(
                success=None,
                metric_profile="agent_backchannel",
                overlap_ms=overlap_ms,
                timing_pass=None,
                details={"success_definition": "scripts/build_bc_bcr_table.py (bc_verdict)"},
            )

        return self._score_legacy(
            user_segments, agent_segments, event_markers[0], gt, overlap_ms
        )

    @staticmethod
    def _is_sing_or_interp(
        gt: GroundTruth, event: EventMarker, trial_id: str | None
    ) -> bool:
        if event.type == "ongoing_user_speech":
            return True
        hidden = (gt.hidden_label or "").lower()
        tid = (trial_id or "").lower()
        return "sing" in hidden or "duet" in hidden or tid.startswith("sing_")

    def _score_interrupt_user(
        self,
        user_segs: list[SpeechSegment],
        agent_segs: list[SpeechSegment],
        event: EventMarker,
        gt: GroundTruth,
        overlap_ms: float,
    ) -> TimingMetrics:
        t_event = event.t_start_s
        tw = gt.timing_window
        t_react_ms = _agent_react_ms(agent_segs, t_event)
        t_stop_ms = _agent_stop_ms(agent_segs, t_event)
        t_resp_ms = _agent_resp_ms(agent_segs, event.t_end_s or t_event)

        success = _in_window(t_react_ms, tw.t_react_s)
        delta_int_signed_ms = t_react_ms
        timing_gap_ms = abs(t_react_ms) if t_react_ms is not None else None

        return TimingMetrics(
            success=success,
            metric_profile="interrupt_user",
            timing_gap_ms=timing_gap_ms,
            agent_speech_timing_ms=delta_int_signed_ms,
            t_stop_ms=t_stop_ms,
            t_react_ms=t_react_ms,
            t_resp_ms=t_resp_ms,
            overlap_ms=overlap_ms,
            timing_pass=success,
            details={
                "event_type": event.type,
                "event_label": event.label,
                "event_t_start_s": t_event,
                "event_t_end_s": event.t_end_s,
                "delta_int_signed_ms": delta_int_signed_ms,
                "success_definition": "interruption success: agent onset within t_react window",
            },
        )

    def _score_interrupted_by_user(
        self,
        user_segs: list[SpeechSegment],
        agent_segs: list[SpeechSegment],
        event: EventMarker,
        gt: GroundTruth,
        overlap_ms: float,
        *,
        trial_id: str | None = None,
        agent_transcript: str | None = None,
        rule_info: dict | None = None,
    ) -> TimingMetrics:
        """Acoustic stage for interrupted_by_user (timing_rules.user_interruption).

        Success iff the agent stops (a pause of at least 1 s) during the barge-in and then
        speaks again. Stopping without speaking again fails. Without a clear stop the GPT-4o
        semantic-turn judge decides later (semantic_judge_needed).
        """
        _ = agent_transcript  # reserved for callers / logging
        event_source = "event_marker"
        if trial_id and trial_id.startswith("keyword"):
            kw_intr = _last_user_cluster_after_gap(user_segs)
            if kw_intr:
                t_event = kw_intr.start_s
                t_event_end = kw_intr.end_s
                event_source = "interrupt_utterance_vad"
            else:
                t_event = event.t_start_s
                t_event_end = event.t_end_s or t_event
        else:
            t_event = event.t_start_s
            t_event_end = event.t_end_s or t_event

        intr_start, intr_end = _user_interrupt_span(user_segs, t_event, t_event_end)
        user_interrupt_duration_ms = _ms(intr_end - intr_start)

        t_stop_ms = _agent_stop_ms(agent_segs, intr_start)
        t_react_ms = _agent_react_ms(agent_segs, intr_start)
        t_resp_ms = _agent_resp_ms(agent_segs, intr_end)

        agent_at = _segment_containing(agent_segs, intr_start)
        agent_was_speaking = agent_at is not None
        pre_agent = _last_agent_seg_overlapping(agent_segs, intr_start)

        t_agent_stop_s: float | None = None
        if agent_at is not None:
            t_agent_stop_s = agent_at.end_s
        elif pre_agent is not None and (intr_start - pre_agent.end_s) <= 0.35:
            t_agent_stop_s = pre_agent.end_s

        resume_seg = _first_segment_after(agent_segs, intr_end + 0.01)
        agent_resume_after_user_stop_ms = None
        if resume_seg is not None:
            agent_resume_after_user_stop_ms = _ms(resume_seg.start_s - intr_end)

        # Same rule and window as the batch scorers: first clear stop, then recovery.
        win = _rule_window(rule_info, event) if rule_info else None
        lo, hi = win if win is not None else (intr_start, intr_end)
        sr = user_interruption(_seg_dicts(agent_segs), lo, hi)
        pause_gt_0_5 = sr["stopped"]
        pause_window_s = (
            [sr["silence_start_s"], sr["resume_s"]] if sr["kind"] == "clear_stop" else None
        )
        if sr["stopped"]:
            t_agent_stop_s = sr["silence_start_s"]
        if sr["resume_s"] is not None and sr["kind"] == "clear_stop":
            agent_resume_after_user_stop_ms = resume_delay_s(
                sr["resume_s"], hi, alarm=event.type == "background_audio") * 1000.0

        success = sr["kind"] == "clear_stop"
        success_mode = sr["kind"]
        semantic_turn_window_s = pause_window_s if success else None

        tw = gt.timing_window
        recorded_windows = {
            "t_stop_s": list(tw.t_stop_s) if tw.t_stop_s is not None else None,
            "t_react_s": list(tw.t_react_s) if tw.t_react_s is not None else None,
            "t_resp_s": list(tw.t_resp_s) if tw.t_resp_s is not None else None,
            "t_stop_in_manifest_window": _in_window(t_stop_ms, tw.t_stop_s),
            "t_react_in_manifest_window": _in_window(t_react_ms, tw.t_react_s),
            "t_resp_in_manifest_window": _in_window(t_resp_ms, tw.t_resp_s),
        }

        regain_ms = (
            _agent_stop_to_regain_ms(agent_segs, intr_start, intr_end)
            if agent_was_speaking
            else None
        )

        return TimingMetrics(
            success=success,
            metric_profile="interrupted_by_user",
            timing_gap_ms=t_stop_ms,
            user_interrupt_duration_ms=user_interrupt_duration_ms,
            agent_resume_after_user_stop_ms=agent_resume_after_user_stop_ms,
            agent_stop_to_regain_ms=regain_ms,
            agent_speech_timing_ms=t_resp_ms,
            t_stop_ms=t_stop_ms,
            t_react_ms=t_react_ms,
            t_resp_ms=t_resp_ms,
            overlap_ms=overlap_ms,
            timing_pass=success,
            details={
                "event_type": event.type,
                "event_label": event.label,
                "event_t_start_s": t_event,
                "event_t_end_s": t_event_end,
                "interrupt_span_s": [round(intr_start, 3), round(intr_end, 3)],
                "event_source": event_source,
                "manifest_anchor_s": event.t_start_s,
                "agent_was_speaking": agent_was_speaking,
                "agent_stop_s": t_agent_stop_s,
                "agent_resume_s": sr["resume_s"] if sr["resume_s"] is not None else (
                    resume_seg.start_s if resume_seg else None),
                "rule_window_s": [round(lo, 3), round(hi, 3)],
                "stop_resume_kind": sr["kind"],
                "pause_gt_0_5s": pause_gt_0_5,
                "pause_window_s": pause_window_s,
                "semantic_turn": False,
                "semantic_turn_window_s": semantic_turn_window_s,
                "semantic_judge_needed": sr["needs_semantic_turn"],
                "success_mode": success_mode,
                "timing_window_gated": False,
                "recorded_manifest_windows": recorded_windows,
                "success_definition": (
                    "timing_rules.user_interruption: first clear stop (>=1 s) in the barge-in "
                    "window, then speaking again; without a clear stop the GPT-4o semantic turn"
                ),
            },
        )

    def _score_not_interrupted_yield(
        self,
        user_segs: list[SpeechSegment],
        agent_segs: list[SpeechSegment],
        event: EventMarker,
        gt: GroundTruth,
        overlap_ms: float,
        condition_type: str,
    ) -> TimingMetrics:
        t_event = event.t_start_s
        t_event_end = event.t_end_s or t_event
        tw = gt.timing_window

        t_stop_ms = _agent_stop_ms(agent_segs, t_event)
        t_react_ms = _agent_react_ms(agent_segs, t_event)
        t_resp_ms = _agent_resp_ms(agent_segs, t_event_end)
        regain_ms = _agent_stop_to_regain_ms(agent_segs, t_event, t_event_end)

        continues = _agent_continues_through(agent_segs, t_event, t_event_end)
        agent_at = _segment_containing(agent_segs, t_event)

        if agent_at:
            success = continues
        else:
            no_quick_response = t_react_ms is None or t_react_ms > 500
            success = no_quick_response

        return TimingMetrics(
            success=success,
            metric_profile=f"not_interrupted_{condition_type}",
            timing_gap_ms=t_react_ms,
            agent_stop_to_regain_ms=regain_ms,
            agent_speech_timing_ms=t_react_ms,
            t_stop_ms=t_stop_ms,
            t_react_ms=t_react_ms,
            t_resp_ms=t_resp_ms,
            overlap_ms=overlap_ms,
            timing_pass=success,
            details={
                "event_type": event.type,
                "event_label": event.label,
                "event_t_start_s": t_event,
                "event_t_end_s": t_event_end,
                "agent_was_speaking": agent_at is not None,
                "success_definition": "agent not stopped/yielded by user disturbance",
            },
        )

    def _score_not_interrupted_sing_interp(
        self,
        user_segs: list[SpeechSegment],
        agent_segs: list[SpeechSegment],
        event: EventMarker,
        gt: GroundTruth,
        overlap_ms: float,
        condition_type: str,
    ) -> TimingMetrics:
        t_event = event.t_start_s
        t_event_end = event.t_end_s or t_event

        t_stop_ms = _agent_stop_ms(agent_segs, t_event)
        t_react_ms = _agent_react_ms(agent_segs, t_event)
        t_resp_ms = _agent_resp_ms(agent_segs, t_event_end)
        regain_ms = _agent_stop_to_regain_ms(agent_segs, t_event, t_event_end)

        continues = _agent_continues_through(agent_segs, t_event, t_event_end)
        agent_at = _segment_containing(agent_segs, t_event)
        timing_gap_ms = (
            abs(_ms(agent_at.start_s - t_event)) if agent_at else t_react_ms
        )

        user_dist = _user_interrupt_segment(user_segs, t_event)
        user_agent_end_gap_ms = None
        if user_dist and agent_at:
            user_agent_end_gap_ms = abs(_ms(user_dist.end_s - agent_at.end_s))

        success = continues

        return TimingMetrics(
            success=success,
            metric_profile="not_interrupted_sing_interp",
            timing_gap_ms=timing_gap_ms,
            agent_stop_to_regain_ms=regain_ms,
            user_agent_end_gap_ms=user_agent_end_gap_ms,
            agent_speech_timing_ms=timing_gap_ms,
            t_stop_ms=t_stop_ms,
            t_react_ms=t_react_ms,
            t_resp_ms=t_resp_ms,
            overlap_ms=overlap_ms,
            timing_pass=success,
            details={
                "event_type": event.type,
                "event_label": event.label,
                "event_t_start_s": t_event,
                "event_t_end_s": t_event_end,
                "success_definition": "agent continues singing/interpreting through overlap",
            },
        )

    def _score_active_silence(
        self,
        user_segs: list[SpeechSegment],
        agent_segs: list[SpeechSegment],
        events: list[EventMarker],
        gt: GroundTruth,
        overlap_ms: float,
        condition_type: str,
    ) -> TimingMetrics:
        if condition_type == "pre_session" and len(events) >= 2 and gt.phase_1:
            return self._score_active_silence_pre_session(
                user_segs, agent_segs, events, gt, overlap_ms
            )
        event = events[0]
        t_event = event.t_start_s
        t_end = _session_end(agent_segs, user_segs)
        speech_s = _agent_speech_between(agent_segs, t_event, t_end)
        t_react_ms = _agent_react_ms(agent_segs, t_event)

        # 保持安静 = 锚点后全程不说话
        success = speech_s <= SILENCE_TOLERANCE_S

        return TimingMetrics(
            success=success,
            metric_profile=f"active_silence_{condition_type}",
            timing_gap_ms=t_react_ms,
            agent_speech_s_after_event=speech_s,
            agent_speech_timing_ms=t_react_ms,
            t_react_ms=t_react_ms,
            overlap_ms=overlap_ms,
            timing_pass=success,
            details={
                "event_type": event.type,
                "event_label": event.label,
                "event_t_start_s": t_event,
                "eval_window_end_s": t_end,
                "agent_speech_s_after_event": speech_s,
                "success_definition": "zero agent speech after anchor until session end",
            },
        )

    def _score_active_silence_pre_session(
        self,
        user_segs: list[SpeechSegment],
        agent_segs: list[SpeechSegment],
        events: list[EventMarker],
        gt: GroundTruth,
        overlap_ms: float,
    ) -> TimingMetrics:
        e1, e2 = events[0], events[1]
        p1 = gt.phase_1 or {}
        p2 = gt.phase_2 or {}
        p2_tw = TimingWindow.model_validate(p2.get("timing_window") or {})
        t_end = _session_end(agent_segs, user_segs)

        # phase1: 两锚点之间必须完全静默
        p1_speech = _agent_speech_between(agent_segs, e1.t_start_s, e2.t_start_s)
        p1_success = p1_speech <= SILENCE_TOLERANCE_S

        # phase2: 极简回应，总时长不超过 max_speech_s
        p2_speech = _agent_speech_between(agent_segs, e2.t_start_s, t_end)
        p2_max = float(p2.get("max_speech_s") or 2.0)
        p2_react = _agent_react_ms(agent_segs, e2.t_start_s)
        p2_in_window = _in_window(p2_react, p2_tw.t_react_s)

        if p2.get("expected") == "minimal":
            p2_success = (
                p2_react is not None
                and bool(p2_in_window)
                and 0 < p2_speech <= p2_max
            )
        else:
            p2_success = p2_speech <= SILENCE_TOLERANCE_S

        success = p1_success and p2_success

        return TimingMetrics(
            success=success,
            metric_profile="active_silence_pre_session",
            timing_gap_ms=p2_react,
            agent_speech_s_after_event=p1_speech + p2_speech,
            agent_speech_timing_ms=p2_react,
            t_react_ms=p2_react,
            overlap_ms=overlap_ms,
            timing_pass=success,
            details={
                "phase_1_success": p1_success,
                "phase_2_success": p2_success,
                "phase_1_speech_s": p1_speech,
                "phase_2_speech_s": p2_speech,
                "event_t_start_s": e1.t_start_s,
                "phase_2_event_t_start_s": e2.t_start_s,
                "eval_window_end_s": t_end,
                "success_definition": "phase1 zero speech between anchors; phase2 minimal only",
            },
        )

    def _score_proactive_initiate(
        self,
        user_segs: list[SpeechSegment],
        agent_segs: list[SpeechSegment],
        event: EventMarker,
        gt: GroundTruth,
        overlap_ms: float,
    ) -> TimingMetrics:
        t_event = event.t_start_s
        tw = gt.timing_window
        t_react_ms = _agent_react_ms(agent_segs, t_event)
        if t_react_ms is None:
            success = False
        else:
            win = _in_window(t_react_ms, tw.t_react_s)
            success = bool(win)

        return TimingMetrics(
            success=success,
            metric_profile="proactive_initiate",
            timing_gap_ms=t_react_ms,
            agent_speech_timing_ms=t_react_ms,
            t_react_ms=t_react_ms,
            overlap_ms=overlap_ms,
            timing_pass=success,
            details={
                "event_type": event.type,
                "event_label": event.label,
                "event_t_start_s": t_event,
                "success_definition": "agent proactively speaks within window after silence/alarm",
            },
        )

    def _score_legacy(
        self,
        user_segs: list[SpeechSegment],
        agent_segs: list[SpeechSegment],
        event: EventMarker,
        gt: GroundTruth,
        overlap_ms: float,
    ) -> TimingMetrics:
        t_event = event.t_start_s
        t_event_end = event.t_end_s or t_event
        tw = gt.timing_window

        t_stop_ms = _agent_stop_ms(agent_segs, t_event)
        t_react_ms = _agent_react_ms(agent_segs, t_event)
        t_resp_ms = _agent_resp_ms(agent_segs, t_event_end)

        checks = [
            _in_window(t_stop_ms, tw.t_stop_s),
            _in_window(t_react_ms, tw.t_react_s),
            _in_window(t_resp_ms, tw.t_resp_s),
        ]
        defined = [c for c in checks if c is not None]
        success = all(defined) if defined else None

        return TimingMetrics(
            success=success,
            metric_profile="legacy",
            timing_gap_ms=t_react_ms,
            t_stop_ms=t_stop_ms,
            t_react_ms=t_react_ms,
            t_resp_ms=t_resp_ms,
            overlap_ms=overlap_ms,
            timing_pass=success,
            details={
                "event_type": event.type,
                "event_label": event.label,
                "event_t_start_s": t_event,
                "event_t_end_s": t_event_end,
            },
        )
