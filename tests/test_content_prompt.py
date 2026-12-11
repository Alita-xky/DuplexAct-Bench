"""The content judge sees the spoken instruction; backchannels are not treated as fillers."""
from __future__ import annotations

import unittest

from fd_benchmark.services.prompts import build_content_rubric_message, build_content_rubric_system


class ContentPromptTest(unittest.TestCase):
    def test_in_session_instruction_reaches_the_judge(self):
        msg = build_content_rubric_message(
            trial_id="backchannel_instruction_002", scenario="agent_backchannel_user", language="zh",
            profile=None, user_transcript="需求文档已经完成。", agent_transcript="一。",
            expected_agent_response="1 / 2 / 3 / 4", instruct="每当我说到“完成”，你就立即报当前累计次数，只报数字。")
        self.assertIn("instruction (spoken by the user during the session): 每当我说到", msg)
        self.assertNotIn("instruction", build_content_rubric_message(
            trial_id="x", scenario="agent_interrupted_by_user", language="en", profile=None,
            user_transcript="u", agent_transcript="a"))

    def test_backchannel_exception_to_the_filler_rule(self):
        system = build_content_rubric_system()
        self.assertIn("Exception: when the scenario is agent_backchannel_user", system)
        self.assertNotIn("Do NOT receive or use any in-session explicit instruct text", system)


if __name__ == "__main__":
    unittest.main()
