"""fd_benchmark.telemetry.agent_speech: the one agent-speech rule used by telemetry and the batch scorers."""
from __future__ import annotations

import math
import random
import sys
import unittest

import numpy as np

from fd_benchmark.telemetry.agent_speech import (
    SEGMENTER_ID,
    agent_speech_segments,
    segments_current,
)
from tests._util import ROOT

SR = 16000
FRAME = 480  # 30 ms


def track(*parts: tuple[str, int]) -> np.ndarray:
    """("s", n) = n frames of speech-level tone, ("q", n) = n frames of silence."""
    out = []
    for kind, n in parts:
        t = np.arange(n * FRAME) / SR
        out.append(3000 * np.sin(2 * np.pi * 220 * t) if kind == "s" else np.zeros(n * FRAME))
    return np.concatenate(out).astype(np.int64)


def legacy_energy_vad(samples, sr, min_frames):
    """The per-script copy the rule replaced (frame count given directly)."""
    frame = int(sr * 0.03)
    energies = [math.sqrt(sum(v * v for v in samples[i:i + frame]) / len(samples[i:i + frame]))
                for i in range(0, len(samples), frame)]
    speech = [e >= 400.0 for e in energies]
    segs, i, n = [], 0, len(speech)
    while i < n:
        if not speech[i]:
            i += 1
            continue
        j = i
        while j < n and speech[j]:
            j += 1
        k = j
        while k < n:
            s0 = k
            while k < n and not speech[k]:
                k += 1
            if k - s0 <= 5 and k < n and speech[k]:
                while k < n and speech[k]:
                    k += 1
                j = k
            else:
                break
        if j - i >= min_frames:
            segs.append({"start_s": round(i * frame / sr, 3), "end_s": round(j * frame / sr, 3)})
        i = max(j, i + 1)
    return segs


class AgentSpeechTest(unittest.TestCase):
    def test_minimum_length_is_120_ms(self):
        self.assertEqual(agent_speech_segments(track(("q", 10), ("s", 4), ("q", 10)), SR),
                         [{"start_s": 0.3, "end_s": 0.42}])
        self.assertEqual(agent_speech_segments(track(("q", 10), ("s", 3), ("q", 10)), SR), [])

    def test_silences_up_to_150_ms_are_bridged(self):
        one = agent_speech_segments(track(("s", 4), ("q", 5), ("s", 4), ("q", 3)), SR)
        self.assertEqual(one, [{"start_s": 0.0, "end_s": 0.39}])
        two = agent_speech_segments(track(("s", 4), ("q", 6), ("s", 4), ("q", 3)), SR)
        self.assertEqual(len(two), 2)

    def test_same_algorithm_as_the_old_scorer_copies(self):
        rng = random.Random(0)
        for _ in range(20):
            parts = [(rng.choice("sq"), rng.randint(1, 9)) for _ in range(12)]
            x = track(*parts)
            x[: rng.randint(0, FRAME)] = 0
            x = np.concatenate([x, np.full(rng.randint(1, FRAME - 1), 900, dtype=np.int64)])  # partial frame
            for frames, ms in ((6, 180), (4, 120)):
                self.assertEqual(agent_speech_segments(x, SR, min_speech_ms=ms),
                                 legacy_energy_vad(list(map(int, x)), SR, frames))

    def test_batch_scorer_uses_the_shared_rule(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        try:
            import batch_correct_window_timing_opensource as cw
        finally:
            sys.path.remove(str(ROOT / "scripts"))
        x = track(("q", 5), ("s", 4), ("q", 8), ("s", 20))
        self.assertEqual(cw.energy_vad(list(map(int, x)), SR),
                         [{"speaker": "agent", **s} for s in agent_speech_segments(x, SR)])

    def test_cache_tag(self):
        self.assertTrue(segments_current({"segmenter": SEGMENTER_ID}))
        self.assertFalse(segments_current({"segments": []}))
        self.assertFalse(segments_current(None))


if __name__ == "__main__":
    unittest.main()
