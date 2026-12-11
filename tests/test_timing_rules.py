"""The shared timing rules, and every verdict field of a trial following them."""
from __future__ import annotations

import sys
import unittest

from fd_benchmark.scoring.timing_rules import (
    follow_latency_s,
    resist_follow,
    resume_delay_s,
    user_interruption,
)
from fd_benchmark.telemetry.agent_speech import SEGMENTER_ID
from fd_benchmark.telemetry.timing import TimingScorer
from fd_benchmark.types import EventMarker, SpeechSegment
from tests._util import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
try:
    import aggregate_timing_protocol as atp
    import batch_correct_window_timing_opensource as cw
    import batch_custom_success_v2 as v2
finally:
    sys.path.remove(str(ROOT / "scripts"))

ALARM = (10.0, 20.0)


def segs(*pairs):
    return [{"start_s": float(a), "end_s": float(b)} for a, b in pairs]


def speech(speaker, *pairs):
    return [SpeechSegment(speaker=speaker, start_s=a, end_s=b) for a, b in pairs]


class UserInterruptionRuleTest(unittest.TestCase):
    def check(self, agent, kind, stop=None, resume=None):
        r = user_interruption(segs(*agent), *ALARM)
        self.assertEqual((r["kind"], r["silence_start_s"], r["resume_s"]), (kind, stop, resume))
        return r

    def test_first_stop_is_the_yield(self):
        # resumes while the alarm still sounds; later pauses do not move the yield
        self.check([(5, 11), (12, 30)], "clear_stop", 11.0, 12.0)
        self.check([(5, 11), (12, 14), (15, 30)], "clear_stop", 11.0, 12.0)
        self.check([(5, 11), (12, 19.5), (21, 30)], "clear_stop", 11.0, 12.0)

    def test_any_later_recovery_counts(self):
        self.check([(5, 11), (25, 30)], "clear_stop", 11.0, 25.0)
        self.check([(5, 11), (12, 13)], "clear_stop", 11.0, 12.0)  # spoke again, then silent

    def test_stop_without_recovery(self):
        self.check([(5, 11)], "stopped_no_resume", 11.0)

    def test_no_clear_stop(self):
        self.assertEqual(user_interruption(segs((5, 11), (11.3, 30)), *ALARM)["kind"],
                         "brief_pause_only")
        self.assertEqual(user_interruption(segs((5, 30)), *ALARM)["kind"], "no_clear_stop")

    def test_a_breath_is_not_a_yield(self):
        # 0.6 s between two sentences, then the real stop at 11.8
        r = user_interruption(segs((5, 10.4), (11.0, 11.8), (14, 25)), 10.0, 13.0)
        self.assertEqual((r["kind"], r["silence_start_s"], r["resume_s"]), ("clear_stop", 11.8, 14.0))

    def test_response_delay(self):
        # alarm: speaking again while it sounds costs nothing
        self.assertEqual(resume_delay_s(12.0, ALARM[1], alarm=True), 0.0)
        self.assertEqual(resume_delay_s(25.0, ALARM[1], alarm=True), 5.0)
        # a user's barge-in: distance to its end either way
        self.assertEqual(resume_delay_s(12.0, 13.0), 1.0)
        self.assertEqual(resume_delay_s(14.5, 13.0), 1.5)


class VerdictFieldsAgreeTest(unittest.TestCase):
    """correct_window_eval and the recording-time timing give the same verdict as v2."""

    UI_CASES = {
        "recovers": ([(5, 11), (12, 30)], True),
        "never recovers": ([(5, 11)], False),
    }

    def test_correct_window_user_interruption(self):
        for name, (agent, want) in self.UI_CASES.items():
            ok, _ = cw.evaluate(segs(*agent), [list(ALARM)], "agent_stops_during_window", {})
            self.assertEqual(ok, want, name)
            self.assertEqual(v2.classify_stop_resume(segs(*agent), *ALARM)["resumed"], want, name)
        # no clear stop: the semantic turn decides; without one the trial fails (no third outcome)
        for sem, want in ((True, True), (False, False), (None, False)):
            ok, _ = cw.evaluate(segs((5, 30)), [list(ALARM)], "agent_stops_during_window", {},
                                semantic_turn=sem)
            self.assertIs(ok, want)

    def test_recording_time_user_interruption(self):
        for name, (agent, want) in self.UI_CASES.items():
            t = TimingScorer().score(
                speech("user", ALARM), speech("agent", *agent),
                [EventMarker(type="background_audio", t_start_s=ALARM[0], t_end_s=ALARM[1])],
                scenario="agent_interrupted_by_user", condition_type="no_explicit",
                trial_id="ambient_x", rule_info={"correct_window_s": list(ALARM)})
            self.assertEqual(t.success, want, name)
            self.assertEqual(t.details["semantic_judge_needed"], False, name)

    def test_pre_session_resistance_everywhere(self):
        window = [10.0, 13.0]
        rule = {"rule": "resist_pre_session_speak_during_second",
                "success_criteria": {"mode": "agent_speaking_during_window"}}
        cases = {
            "speaks through": [(5, 20)],
            "stops in it, resumes later": [(5, 11), (16, 25)],
            "stops in it for good": [(5, 11)],
            "silent before it": [(5, 9.5), (14, 20)],
        }
        for name, agent in cases.items():
            want = v2.eval_resist_pre_session({"correct_window_s": window}, segs(*agent))["pass"]
            mode = cw.infer_mode(rule["rule"], rule["success_criteria"])
            ok, _ = cw.evaluate(segs(*agent), [window], mode, rule["success_criteria"])
            t = TimingScorer().score(
                speech("user", (0.3, 5.0), tuple(window)), speech("agent", *agent),
                [EventMarker(type="user_disturbance", t_start_s=window[0], t_end_s=window[1])],
                scenario="agent_resist_interruption", condition_type="pre_session",
                trial_id="pre_session_x",
                rule_info={"correct_window": rule, "correct_window_s": window})
            self.assertEqual((ok, t.success), (want, want), name)

    def test_no_explicit_resistance_needs_recovery(self):
        backchannel = [9.5, 10.3]  # the user's "mm"
        crit = {"mode": "agent_does_not_stop_during_window"}
        cases = {
            "speaks through": ([(5, 20)], True),
            "stops in it, speaks again": ([(5, 9.8), (12, 20)], True),
            "stops in it for good": ([(5, 9.8)], False),
            "silent before it": ([(5, 9.0)], False),
        }
        for name, (agent, want) in cases.items():
            ok, _ = cw.evaluate(segs(*agent), [backchannel], crit["mode"], crit)
            t = TimingScorer().score(
                speech("user", (0.3, 5.0), tuple(backchannel)), speech("agent", *agent),
                [EventMarker(type="user_disturbance", t_start_s=backchannel[0], t_end_s=backchannel[1])],
                scenario="agent_not_interrupted", condition_type="no_explicit", trial_id="no_explicit_x",
                rule_info={"correct_window": {"rule": "resist_no_explicit_continue_on_second_plus",
                                              "success_criteria": crit},
                           "correct_window_s": backchannel})
            self.assertEqual((ok, t.success), (want, want), name)


# co-singing: countdown ends 9.0, the user sings 10.0-17.0
CUE, SING = 9.0, (10.0, 17.0)


class FollowTimingTest(unittest.TestCase):
    """Interpreting / singing: success = an onset after the countdown and before the user ends;
    L = |agent start - user start| + |agent end - user end|."""

    def test_latency_is_start_plus_end_difference(self):
        f = follow_latency_s(segs((10.5, 17.8)), CUE, *SING)
        self.assertEqual((f["start_diff_s"], f["end_diff_s"], f["L"]), (0.5, 0.8, 1.3))
        # starting on "start!", before the user's first sung word, counts the same way
        self.assertEqual(follow_latency_s(segs((9.8, 16.0)), CUE, *SING)["L"], 1.2)
        # the agent's end is its last segment, clipped to the end of the evaluation interval
        self.assertEqual(follow_latency_s(segs((11, 14), (15, 40)), CUE, *SING, t_end=35.0)["L"], 19.0)

    def test_speech_during_the_instruction_does_not_count(self):
        self.assertFalse(resist_follow(segs((3.0, 3.5)), CUE, SING[1]))
        self.assertIsNone(follow_latency_s(segs((3.0, 3.5)), CUE, *SING))
        f = follow_latency_s(segs((3.0, 3.5), (10.5, 17.8)), CUE, *SING)
        self.assertEqual(f["L"], 1.3)

    def protocol(self, agent, *, content=4.0, crit=None):
        crit = crit or {"mode": "agent_onset_before_deadline", "onset_from_s": CUE,
                        "user_speech_start_s": SING[0], "user_speech_end_s": SING[1], "deadline_s": SING[1]}
        ok, _ = cw.evaluate(segs(*agent), [[CUE, SING[1]]], crit["mode"], crit)
        timing = {"correct_window_eval": {"pass": ok, "segmenter": SEGMENTER_ID,
                                          "agent_segments_energy_vad": segs(*agent)}}
        scores = {"timing": timing, "content": {"score": content}, "anyaudio_tone": {"tone_p_yes": 0.8}}
        man = {"correct_window": {"success_criteria": crit}}
        out = atp.eval_resist(scores=scores, man=man, timing=timing, trial_dir=ROOT / "results" / "_none",
                              category="in_session_sing", delay_row=None, D=17.0)
        return out["success"], round(out["L"], 2)

    def test_protocol_row(self):
        self.assertEqual(self.protocol([(10.5, 17.8)]), (True, 1.3))
        # "Sure!" during the instruction only: fail, penalty from the end of the countdown to T_end
        self.assertEqual(self.protocol([(3.0, 3.5)]), (False, 26.0))
        # started after the user had finished: fail
        self.assertEqual(self.protocol([(17.5, 20)]), (False, 26.0))


class RecordingTimeActiveSilenceTest(unittest.TestCase):
    def test_scores_without_error(self):
        for agent, want in (([], True), ([(12.0, 13.0)], False)):
            t = TimingScorer().score(
                speech("user", (0.3, 5.0)), speech("agent", *agent),
                [EventMarker(type="silence_request", t_start_s=10.0, t_end_s=20.0)],
                scenario="agent_active_silence", condition_type="in_session", trial_id="active_silence_x")
            self.assertEqual(t.success, want)


if __name__ == "__main__":
    unittest.main()
