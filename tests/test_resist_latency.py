"""Interruption Resistance latency: a late restart counts the whole pause, a failure the penalty."""
from __future__ import annotations

import sys
import unittest

from tests._util import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
try:
    import aggregate_delay_metrics as adm
    import aggregate_timing_protocol as atp
    import batch_custom_success_v2 as v2
finally:
    sys.path.remove(str(ROOT / "scripts"))

WINDOW = [10.0, 13.0]  # the user's interjection
D = 20.0  # user audio duration -> evaluation ends at D + 18 s


def latency(agent: list[tuple[float, float]]) -> tuple[bool, float]:
    """Pre-session trial: v2 verdict, then L as aggregate_timing_protocol computes it."""
    segs = [{"start_s": a, "end_s": b} for a, b in agent]
    verdict = v2.eval_resist_pre_session({"correct_window_s": WINDOW}, segs)
    timing = {"correct_window_eval": {"windows": [WINDOW]}}
    gap = adm._recover_gap_s(timing, segs)
    row = atp.eval_resist(
        scores={"custom_success_v2": verdict}, man=None, timing=timing, trial_dir=ROOT,
        category="pre_session", delay_row={"recover_gap_s": gap, "did_stop": gap >= 0.5}, D=D)
    return row["success"], row["L"]


class ResistLatencyTest(unittest.TestCase):
    def test_no_stop_is_zero(self):
        self.assertEqual(latency([(5, 20)]), (True, 0.0))

    def test_restart_soon_after_the_interjection(self):
        self.assertEqual(latency([(5, 11), (13.5, 20)]), (True, 2.5))

    def test_late_restart_counts_the_whole_pause(self):
        self.assertEqual(latency([(5, 11), (16, 25)]), (True, 5.0))
        self.assertEqual(latency([(5, 11), (25, 30)]), (True, 14.0))

    def test_short_pause_is_not_a_stop(self):
        self.assertEqual(latency([(5, 11), (11.3, 20)]), (True, 0.0))

    def test_never_restarting_fails_with_the_penalty(self):
        self.assertEqual(latency([(5, 11)]), (False, 18.0))


if __name__ == "__main__":
    unittest.main()
