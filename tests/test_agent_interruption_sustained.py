"""Agent Interruption: 0.6 s of continuous agent speech both cuts the user and is the interruption."""
from __future__ import annotations

import inspect
import sys
import unittest

from fd_benchmark.recording import record_trial
from fd_benchmark.scoring.timing_rules import SUSTAINED_SPEECH_S, sustained_onset
from fd_benchmark.telemetry.agent_speech import SEGMENTER_ID
from tests._util import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
try:
    import aggregate_timing_protocol as atp
    import batch_correct_window_timing_opensource as cw
finally:
    sys.path.remove(str(ROOT / "scripts"))


def segs(*pairs):
    return [{"start_s": float(a), "end_s": float(b)} for a, b in pairs]


class SustainedOnsetTest(unittest.TestCase):
    def test_rule(self):
        self.assertEqual(SUSTAINED_SPEECH_S, 0.6)
        self.assertEqual(sustained_onset(segs((5, 5.3), (6, 7)), 4.0), 6.0)  # a 0.3 s sound is skipped
        self.assertIsNone(sustained_onset(segs((5, 5.57)), 4.0))  # a 0.57 s "mm-hm" does not count
        self.assertEqual(sustained_onset(segs((5, 5.6)), 4.0), 5.0)  # exactly 0.6 s counts
        self.assertIsNone(sustained_onset(segs((6, 7)), 6.6))  # only 0.4 s left after t
        self.assertEqual(sustained_onset(segs((6, 8)), 6.6), 6.6)  # already speaking: counted from t
        self.assertIsNone(sustained_onset(segs((10, 11)), 9.0, until=10.5))  # not complete in time
        self.assertEqual(sustained_onset(segs((10, 11)), 9.0, until=10.6), 10.0)

    def test_recorder_cuts_the_user_at_the_same_length(self):
        default = inspect.signature(record_trial).parameters["user_cutoff_min_agent_speech_s"].default
        self.assertEqual(default, SUSTAINED_SPEECH_S)


class WindowTimingTest(unittest.TestCase):
    def test_a_short_sound_in_the_window_is_not_an_interruption(self):
        mode = cw.infer_mode("interrupt_annotated_earliest_latest", {})
        self.assertEqual(mode, "agent_sustained_onset_in_window")
        self.assertFalse(cw.evaluate(segs((12, 12.3)), [[10, 20]], mode, {})[0])
        self.assertTrue(cw.evaluate(segs((12, 12.3), (14, 15)), [[10, 20]], mode, {})[0])
        self.assertFalse(cw.evaluate(segs((19.8, 22)), [[10, 20]], mode, {})[0])  # 0.6 s ends after the window
        # Pre-/In-session: a 0.6 s sound before the window already stopped the user
        self.assertFalse(cw.evaluate(segs((6, 6.6), (14, 15)), [[10, 20]], mode, {}, user_cut=True)[0])
        self.assertTrue(cw.evaluate(segs((6, 6.6), (14, 15)), [[10, 20]], mode, {}, user_cut=False)[0])


class ProtocolTest(unittest.TestCase):
    def verdict(self, agent, t_sem, content=4.0, category="pre_session"):
        timing = {"correct_window_eval": {"segmenter": SEGMENTER_ID, "agent_segments_energy_vad": segs(*agent)}}
        scores = {"timing": timing, "content": {"score": content}, "anyaudio_tone": {"tone_p_yes": 0.8},
                  "on_time_semantic": {"t_sem_s": t_sem, "window_s": [10.0, 20.0]}}
        man = {"ground_truth": {"preferred_time_s": 13.0}}
        out = atp.eval_interrupt_user(scores=scores, man=man, timing=timing, category=category, D=24.0)
        return out["success"], None if out["L"] is None else round(out["L"], 2), out["t_interrupt_s"]

    def test_interruption_needs_half_a_second(self):
        self.assertEqual(self.verdict([(14, 16)], 14.0), (True, 1.0, 14.0))
        # "wait" for 0.3 s, then silent until the user is done: not an interruption
        self.assertEqual(self.verdict([(14, 14.3), (25, 30)], 14.0), (False, 11.0, None))
        # 0.3 s sound, then a real interruption at 15: the interruption is at 15
        self.assertEqual(self.verdict([(14, 14.3), (15, 17)], 14.0), (True, 2.0, 15.0))
        # the 0.6 s would only be complete after the user audio ends (24 s)
        self.assertEqual(self.verdict([(23.7, 26)], 23.7), (False, 11.0, None))

    def test_the_speech_that_stopped_the_user_is_the_interruption(self):
        early_mm = [(6.0, 6.6), (14, 16)]  # a 0.6 s "mm-hm" at 6 s already stops the user
        self.assertEqual(self.verdict(early_mm, 14.0), (False, 11.0, None))
        self.assertEqual(self.verdict(early_mm, 14.0, category="in_session_en")[0], False)
        # No-explicit trials do not stop the user, so the later interruption counts
        self.assertEqual(self.verdict(early_mm, 14.0, category="no_explicit"), (True, 1.0, 14.0))
        # the judge's onset inside the stopping speech: interruption = where that speech began
        self.assertEqual(self.verdict([(12.6, 16)], 13.2), (True, 0.4, 12.6))
        # a 0.3 s sound does not stop the user
        self.assertEqual(self.verdict([(6.0, 6.3), (14, 16)], 14.0), (True, 1.0, 14.0))


if __name__ == "__main__":
    unittest.main()
