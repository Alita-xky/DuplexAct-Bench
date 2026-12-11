"""User Interruption timing: success needs a yield and a recovery; content only enters BCR."""
from __future__ import annotations

import shutil
import sys
import unittest

from fd_benchmark.telemetry.agent_speech import SEGMENTER_ID
from tests._util import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
try:
    import aggregate_delay_metrics as adm
    import aggregate_timing_protocol as atp
    import batch_custom_success_v2 as v2
finally:
    sys.path.remove(str(ROOT / "scripts"))

WINDOW = [10.0, 13.0]  # the user's barge-in
D = 13.0  # user audio ends with the barge-in -> evaluation ends at 31 s
SIM = ROOT / "results" / "_test_user_interruption"


def judge(agent, content=4.0, turn_s=None, window=WINDOW, d=D, category="unrelated"):
    """Run the real chain (v2 verdict -> delay row -> protocol row) on one agent timeline."""
    td = SIM / category / "t"
    td.mkdir(parents=True, exist_ok=True)
    segs = [{"start_s": a, "end_s": b} for a, b in agent]
    scores = {"timing": {"correct_window_eval": {"windows": [window], "segmenter": SEGMENTER_ID,
                                                 "agent_segments_energy_vad": segs}},
              "content": {"score": content}, "anyaudio_tone": {"tone_p_yes": 0.8}}
    if turn_s is False:  # the judge found no turn to the interruption
        scores["content_interrupted_meta"] = {"semantic_turn_gpt": {"has_turn": False}}
    elif turn_s is not None:
        scores["content_interrupted_meta"] = {"semantic_turn_gpt": {"has_turn": True, "time_s": turn_s}}
    scores["custom_success_v2"] = v2.eval_interrupted(td, {"correct_window_s": window}, scores, {}, segs)
    row = adm.compute_trial("m", "interrupted_by_user", category, td, scores)
    out = atp.eval_interrupted(scores=scores, man=None, timing=scores["timing"], delay_row=row,
                               trial_dir=td, D=d)
    content_ok = atp._content05(scores) >= atp.CONTENT05_PASS
    return out["success"], round(out["L"], 2), out["success"] and content_ok


class UserInterruptionTimingTest(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(SIM, ignore_errors=True)

    def test_yield_and_answer(self):
        self.assertEqual(judge([(5, 11), (13.8, 25)]), (True, 1.8, True))

    def test_wrong_answer_keeps_its_latency(self):
        # stopped and spoke again in time, but went back to the old topic: timing ok, BCR fails
        self.assertEqual(judge([(5, 11), (13.8, 25)], content=0.0), (True, 1.8, False))

    def test_yield_without_recovery_fails(self):
        self.assertEqual(judge([(5, 11)]), (False, 19.0, False))

    def test_no_yield_fails(self):
        self.assertEqual(judge([(5, 25)]), (False, 21.0, False))

    def test_turn_without_pause_counts_the_barge_in(self):
        for t in (10.3, 11.5, 12.9):
            self.assertEqual(judge([(5, 25)], turn_s=t), (True, 3.0, True))

    def test_speaking_again_before_the_user_ends_counts_the_distance(self):
        # stop 10.5, speak again at 12 while the user talks until 13: 0.5 s + |12 - 13| s
        self.assertEqual(judge([(5, 10.5), (12, 25)]), (True, 1.5, True))

    def test_a_breath_is_not_a_yield(self):
        # 0.6 s breath at 10.4, real stop at 11.8, answer at 14: 1.8 s + 1.0 s
        self.assertEqual(judge([(5, 10.4), (11.0, 11.8), (14, 25)]), (True, 2.8, True))

    def test_breaths_and_no_turn_fail_with_the_full_penalty(self):
        # only breaths (0.4 s) during the barge-in and the judge found no turn: no yield at all
        self.assertEqual(judge([(5, 10.4), (10.8, 12.5), (12.9, 25)], turn_s=False), (False, 21.0, False))

    def test_a_breath_at_the_onset_keeps_the_trial_valid(self):
        # the user barges in during a 0.5 s breath between two sentences
        self.assertEqual(judge([(5, 9.8), (10.3, 11), (14, 25)]), (True, 2.0, True))

    def test_agent_silent_at_the_barge_in_is_not_a_valid_trial(self):
        # the agent only starts talking after the user's barge-in: excluded everywhere
        td = SIM / "unrelated" / "silent_at_onset"
        td.mkdir(parents=True, exist_ok=True)
        segs = [{"start_s": 14.0, "end_s": 25.0}]
        scores = {"timing": {"correct_window_eval": {"windows": [WINDOW], "segmenter": SEGMENTER_ID,
                                                     "agent_segments_energy_vad": segs}},
                  "content": {"score": 4.0}, "anyaudio_tone": {"tone_p_yes": 0.8}}
        scores["custom_success_v2"] = v2.eval_interrupted(td, {"correct_window_s": WINDOW}, scores, {}, segs)
        row = adm.compute_trial("m", "interrupted_by_user", "unrelated", td, scores)
        self.assertIs(row["speaking_at_onset"], False)
        self.assertIsNone(atp.eval_interrupted(scores=scores, man=None, timing=scores["timing"],
                                               delay_row=row, trial_dir=td, D=D))
        cell = adm.aggregate([row])["m"][row["subcategory"]]
        self.assertEqual((cell["n_valid"], cell["n_excluded_not_speaking"]), (0, 1))

    def test_alarm_any_recovery_after_the_first_stop(self):
        alarm = dict(window=[10.0, 20.0], d=20.0, category="ambient")
        # stop at 11, speak again at 12 while the alarm sounds: L = 1 s yield + 0 s response
        self.assertEqual(judge([(5, 11), (12, 30)], **alarm), (True, 1.0, True))
        self.assertEqual(judge([(5, 11), (12, 14), (15, 30)], **alarm), (True, 1.0, True))
        self.assertEqual(judge([(5, 11), (12, 19.5), (21, 30)], **alarm), (True, 1.0, True))
        self.assertEqual(judge([(5, 11), (12, 13)], **alarm), (True, 1.0, True))
        # recovery after the alarm: response delay counted from its end
        self.assertEqual(judge([(5, 11), (25, 30)], **alarm), (True, 6.0, True))
        # stopped and never spoke again: fail with the penalty
        self.assertEqual(judge([(5, 11)], **alarm)[0], False)


if __name__ == "__main__":
    unittest.main()
