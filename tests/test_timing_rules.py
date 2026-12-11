"""The shared timing rules, and every verdict field of a trial following them."""
from __future__ import annotations

import sys
import unittest

from fd_benchmark.scoring.timing_rules import resume_delay_s, user_interruption
from fd_benchmark.telemetry.timing import TimingScorer
from fd_benchmark.types import EventMarker, SpeechSegment
from tests._util import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
try:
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


if __name__ == "__main__":
    unittest.main()
