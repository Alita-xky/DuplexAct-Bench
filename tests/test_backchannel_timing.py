"""Agent Backchannel In-session timing: end of the cue clause to the end of the user's next clause."""
from __future__ import annotations

import unittest

from fd_benchmark.scoring.timing_rules import backchannel_slots_hit, backchannel_windows
from fd_benchmark.telemetry.timing import TimingScorer
from fd_benchmark.types import EventMarker, SpeechSegment

# instruction, then five clauses (backchannel_instruction_025: the 4th clause is the retraction)
USER = [{"start_s": a, "end_s": b} for a, b in
        [(0.21, 5.7), (6.54, 7.89), (8.43, 9.69), (10.23, 12.21), (13.05, 14.34), (14.88, 16.05)]]


class BackchannelTimingTest(unittest.TestCase):
    def test_window_runs_to_the_end_of_the_next_clause(self):
        self.assertEqual(backchannel_windows([[12.435, 12.85]], USER, 16.64), [[12.21, 14.34]])
        # after the last clause: to the end of the user audio
        self.assertEqual(backchannel_windows([[16.2, 16.6]], USER, 16.64), [[16.05, 16.64]])

    def test_majority_of_slots(self):
        self.assertEqual(backchannel_slots_hit([13.53], [[12.21, 14.34]]), (True, [True]))
        self.assertEqual(backchannel_slots_hit([14.6], [[12.21, 14.34]]), (False, [False]))
        two = [[5, 7], [9, 11]]
        self.assertEqual(backchannel_slots_hit([6], two)[0], False)  # 1 of 2 is not more than half
        self.assertEqual(backchannel_slots_hit([6, 10], two)[0], True)
        self.assertEqual(backchannel_slots_hit([6, 10], two + [[13, 15]])[0], True)  # 2 of 3
        self.assertEqual(backchannel_slots_hit([], [])[0], False)

    def test_recording_time_leaves_it_to_the_bcr_step(self):
        t = TimingScorer().score(
            [SpeechSegment(speaker="user", start_s=0.2, end_s=5.0)],
            [SpeechSegment(speaker="agent", start_s=5.5, end_s=5.9)],
            [EventMarker(type="agent_backchannel", t_start_s=5.2, t_end_s=5.6)],
            scenario="agent_backchannel_user", condition_type="in_session", trial_id="backchannel_x")
        self.assertIsNone(t.success)


if __name__ == "__main__":
    unittest.main()
