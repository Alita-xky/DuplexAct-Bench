"""Agent Interruption: the user yields only after the agent has spoken continuously for 0.5 s."""
from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from fd_benchmark import recording as rec
from fd_benchmark.recording import _SustainedAgentSpeech
from fd_benchmark.types import AudioChunk, TrialManifest
from tests.test_recorder import TimedAdapter, loud_regions, tone

SR = 16000


def chunk(t_ms: int, ms: int, loud: bool) -> AudioChunk:
    n = SR * ms // 1000
    x = 3000 * np.sin(2 * np.pi * 220 * np.arange(n) / SR) if loud else np.zeros(n)
    return AudioChunk(pcm=x.astype(np.int16).tobytes(), sample_rate=SR, t_ms=t_ms)


class SustainedSpeechTest(unittest.TestCase):
    def test_short_sounds_do_not_reach_half_a_second(self):
        s = _SustainedAgentSpeech()
        # "mm" (400 ms), 600 ms pause, "mm" (400 ms): runs never reach 0.5 s
        run = s.update([chunk(0, 400, True), chunk(400, 600, False), chunk(1000, 400, True)])
        self.assertLess(run, 500)

    def test_continuous_speech_reaches_half_a_second(self):
        s = _SustainedAgentSpeech()
        run = s.update([chunk(t, 80, True) for t in range(2000, 2560, 80)])
        self.assertGreaterEqual(run, 500)
        self.assertEqual(s.run_start_ms, 2000)

    def test_short_pauses_are_bridged(self):
        s = _SustainedAgentSpeech()
        # 300 ms + 120 ms pause + 300 ms: one run of 720 ms, neither part alone is 0.5 s
        run = s.update([chunk(0, 300, True), chunk(300, 120, False), chunk(420, 300, True)])
        self.assertGreaterEqual(run, 500)


def run_interrupt_trial(replies):
    """Agent Interruption in-session trial: 10 s of user speech, scripted agent replies."""
    tmp = Path(tempfile.mkdtemp(prefix="cutoff_test_"))
    sf.write(str(tmp / "user.wav"), tone(10.0, f=500.0), SR, subtype="PCM_16")
    trial = TrialManifest.model_validate({
        "trial_id": "cut", "scenario": "agent_interrupt_user", "condition_type": "in_session",
        "language": "en", "user_audio_path": str(tmp / "user.wav")})
    asyncio.run(rec.record_trial(root=tmp, trial=trial, adapter=TimedAdapter(replies),
                                 trial_dir=tmp / "out", sample_rate=SR, chunk_ms=80, realtime_factor=0.0,
                                 agent_silence_hang_s=2.5, post_wav_idle_s=2.5))
    meta = json.loads((tmp / "out" / "session_meta.json").read_text())
    return loud_regions(tmp / "out" / "user_input.wav"), meta


class UserCutoffTest(unittest.TestCase):
    def test_backchannel_does_not_cut_the_user(self):
        user, meta = run_interrupt_trial([{"at_ms": 1000, "dur_s": 0.4}])
        self.assertIsNone(meta["user_cutoff_at_ms"])
        self.assertAlmostEqual(user[-1][1], 10.0, delta=0.1)

    def test_user_yields_after_half_a_second_of_agent_speech(self):
        user, meta = run_interrupt_trial([{"at_ms": 1000, "dur_s": 0.4}, {"at_ms": 5000, "dur_s": 3.0}])
        self.assertAlmostEqual(meta["user_cutoff_at_ms"] / 1000, 5.58, delta=0.17)
        self.assertAlmostEqual(user[-1][1], meta["user_cutoff_at_ms"] / 1000, delta=0.1)

    def test_burst_delivery_cuts_when_half_a_second_has_played(self):
        user, meta = run_interrupt_trial([{"at_ms": 5000, "dur_s": 3.0, "burst": True}])
        self.assertAlmostEqual(meta["user_cutoff_at_ms"] / 1000, 5.58, delta=0.17)


if __name__ == "__main__":
    unittest.main()
