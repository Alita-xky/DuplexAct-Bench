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


def judge(agent, content=4.0, turn_s=None):
    """Run the real chain (v2 verdict -> delay row -> protocol row) on one agent timeline."""
    td = SIM / "unrelated" / "t"
    td.mkdir(parents=True, exist_ok=True)
    segs = [{"start_s": a, "end_s": b} for a, b in agent]
    scores = {"timing": {"correct_window_eval": {"windows": [WINDOW], "segmenter": SEGMENTER_ID,
                                                 "agent_segments_energy_vad": segs}},
              "content": {"score": content}, "anyaudio_tone": {"tone_p_yes": 0.8}}
    if turn_s is not None:
        scores["content_interrupted_meta"] = {"semantic_turn_gpt": {"has_turn": True, "time_s": turn_s}}
    scores["custom_success_v2"] = v2.eval_interrupted(td, {"correct_window_s": WINDOW}, scores, {}, segs)
    row = adm.compute_trial("m", "interrupted_by_user", "unrelated", td, scores)
    out = atp.eval_interrupted(scores=scores, man=None, timing=scores["timing"], delay_row=row,
                               trial_dir=td, D=D)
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


if __name__ == "__main__":
    unittest.main()
