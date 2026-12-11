"""Final result records: only current-rule verdicts, nothing from the working file's other fields."""
from __future__ import annotations

import json
import shutil
import sys
import unittest

from tests._util import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
try:
    import write_results as wr
finally:
    sys.path.remove(str(ROOT / "scripts"))

TMP = ROOT / "results" / "_test_write_results"
KEYS = {"model", "behaviour", "condition", "category", "trial", "valid", "timing", "content", "bcr",
        "agent_transcript", "evidence", "rule", "code_version"}


def trial(beh, cat, tid, scores, text="hi"):
    d = TMP / "m" / beh / cat / tid
    d.mkdir(parents=True, exist_ok=True)
    stale = {"timing": {"success": True, "t_react_ms": 5.0, "metric_profile": "legacy"}, "prosody": {"available": False}}
    (d / "scores.json").write_text(json.dumps({**stale, **scores}))
    (d / "agent_asr_qwen3.json").write_text(json.dumps({"text": text}))
    return d


class WriteResultsTest(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(TMP, ignore_errors=True)

    def test_records(self):
        content = {"content": {"score": 4.0}, "anyaudio_tone": {"tone_p_yes": 0.8}}
        trial("interrupt_user", "pre_session", "a", {**content, "timing_protocol": {
            "success": False, "L": 8.91, "content05": 4.8, "bcr_success": False, "t_interrupt_s": None, "t_sem_s": 23.4}})
        trial("interrupted_by_user", "keyword", "u", {**content, "timing_protocol": {
            "valid": False, "success": None, "L": None, "bcr_success": None, "excluded": "agent not speaking"}})
        trial("backchannel_user", "in_session", "b", {**content, "bc_verdict": {
            "success": True, "has_backchannel": True, "timing_ok": True, "bc_windows": [[12.21, 14.34]],
            "slot_hits": [True], "content05": 4.8}})
        trial("active_silence", "in_session", "s", {"timing_protocol": {"success": True, "content05": 0, "bcr_success": True}},
              text="")
        sys.argv = ["write_results.py", "--models", "m", "--results-root", str(TMP)]
        wr.main()
        rows = {json.loads(l)["trial"]: json.loads(l) for l in (TMP / "m" / "results.jsonl").read_text().splitlines()}
        self.assertEqual(len(rows), 4)
        a = rows["a"]
        self.assertEqual(set(a) - {"excluded", "missing"}, KEYS)
        self.assertEqual((a["timing"], a["bcr"], a["content"]["pass"]), ({"pass": False, "L_s": 8.91}, False, True))
        self.assertEqual(a["evidence"], {"t_sem_s": 23.4})  # no record-time / template fields
        u = rows["u"]
        self.assertEqual((u["valid"], u["timing"]["pass"], u["bcr"], u["excluded"]), (False, None, None, "agent not speaking"))
        b = rows["b"]
        self.assertEqual((b["timing"]["pass"], b["bcr"], b["evidence"]["bc_windows"]), (True, True, [[12.21, 14.34]]))
        s = rows["s"]
        self.assertEqual((s["content"], s["bcr"], s["agent_transcript"]), (None, True, None))
        summary = json.loads((TMP / "m" / "summary.json").read_text())["by_behaviour_condition"]
        self.assertEqual(summary["User Interruption / all"]["valid"], 0)
        self.assertEqual(summary["Agent Backchannel / In-session"]["bcr"], 1.0)


if __name__ == "__main__":
    unittest.main()
