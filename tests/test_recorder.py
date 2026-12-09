"""Offline tests of fd_benchmark.recording.record_trial (fake adapters, no network, no sleeping).

The feeder runs with realtime_factor 0: fake adapters key their behaviour on the feeder time of
the user chunks they receive (chunk.t_ms), exactly as a model would see time.
"""
from __future__ import annotations

import asyncio
import base64
import json
import tempfile
import unittest
from collections import deque
from pathlib import Path

import numpy as np
import soundfile as sf

from fd_benchmark import recording as rec
from fd_benchmark.adapters.realtime_playback import RealtimePlaybackMixin
from fd_benchmark.types import AudioChunk, TrialManifest

SR = 16000


def tone(dur_s: float, f: float = 330.0, amp: int = 6000) -> np.ndarray:
    t = np.arange(int(round(dur_s * SR))) / SR
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.int16)


def loud_regions(path: Path, thr: float = 800.0, win_s: float = 0.02):
    x, sr = sf.read(str(path), dtype="int16")
    x = x.astype(np.float32)
    n = int(sr * win_s)
    regs, cur = [], None
    for i in range(0, len(x) - n + 1, n):
        loud = float(np.sqrt(np.mean(x[i: i + n] ** 2))) >= thr
        t = i / sr
        if loud and cur is None:
            cur = t
        if not loud and cur is not None:
            regs.append((round(cur, 2), round(t, 2)))
            cur = None
    if cur is not None:
        regs.append((round(cur, 2), round(len(x) / sr, 2)))
    return regs


class TimedAdapter:
    """Emits scripted replies at given feeder times; burst=True delivers a reply at once."""

    name = "timed_fake"

    def __init__(self, replies, jitter_pattern=None):
        self.replies = sorted(replies, key=lambda r: r["at_ms"])
        self.jitter_pattern = jitter_pattern  # e.g. [1, 0, 2]: chunks released per send

    async def start_session(self, profile=None):
        self._pending, self._stream, self._released, self._n = [], [], [], 0

    async def send_input(self, chunk: AudioChunk):
        for r in list(self.replies):
            if chunk.t_ms >= r["at_ms"]:
                self.replies.remove(r)
                audio = tone(r["dur_s"])
                pieces = [audio[i: i + 1280] for i in range(0, len(audio), 1280)]
                (self._pending if r.get("burst") else self._stream).extend(pieces)
        if self._stream:
            if self.jitter_pattern:
                k = self.jitter_pattern[self._n % len(self.jitter_pattern)]
                self._n += 1
                self._released.extend(self._stream[:1])
                self._stream = self._stream[1:]
                if k == 0:
                    return  # hold back: delivered with the next chunk
                self._pending.extend(self._released)
                self._released = []
            else:
                self._pending.append(self._stream.pop(0))

    async def drain_output(self):
        out = [AudioChunk(pcm=p.tobytes(), sample_rate=SR, t_ms=0) for p in self._pending]
        self._pending = []
        return out

    async def end_session(self):
        pass


class _FakeWS:
    def __init__(self):
        self.sent = []

    async def send(self, data):
        self.sent.append(json.loads(data))


class FakeRealtime(RealtimePlaybackMixin):
    """Plays scripted OpenAI-Realtime server events through the shared playback model."""

    name = "fake_realtime"

    def __init__(self, events):
        self.events = sorted(events, key=lambda e: e[0])  # (at_ms, message)
        self.sample_rate = SR
        self.output_sample_rate = SR
        self._pending_output = deque()
        self._ws = _FakeWS()

    async def start_session(self, profile=None):
        self._reset_playback_state()

    async def send_input(self, chunk):
        while self.events and chunk.t_ms >= self.events[0][0]:
            _, msg = self.events.pop(0)
            if self._playback_filter(msg, msg["type"]):
                continue
            if msg["type"] == "response.output_audio.delta":
                pcm = np.frombuffer(base64.b64decode(msg["delta"]), dtype=np.int16)
                self._pending_output.append(AudioChunk(pcm=pcm.tobytes(), sample_rate=SR, t_ms=0))

    async def drain_output(self):
        out = list(self._pending_output)
        self._pending_output.clear()
        return out

    async def end_session(self):
        pass


def delta(item: str, dur_s: float) -> dict:
    return {"type": "response.output_audio.delta", "item_id": item, "response_id": "r_" + item,
            "delta": base64.b64encode(tone(dur_s).tobytes()).decode("ascii")}


def run_trial(adapter, user_pcm: np.ndarray, **session):
    tmp = Path(tempfile.mkdtemp(prefix="rec_test_"))
    sf.write(str(tmp / "user.wav"), user_pcm, SR, subtype="PCM_16")
    trial = TrialManifest.model_validate({
        "trial_id": "t", "scenario": "agent_active_silence", "condition_type": "in_session",
        "language": "en", "user_audio_path": str(tmp / "user.wav")})
    params = dict(sample_rate=SR, chunk_ms=80, realtime_factor=0.0, user_cutoff_after_agent_s=0.0,
                  agent_silence_hang_s=2.5, post_wav_idle_s=2.5)
    params.update(session)
    asyncio.run(rec.record_trial(root=tmp, trial=trial, adapter=adapter, trial_dir=tmp / "out", **params))
    meta = json.loads((tmp / "out" / "session_meta.json").read_text())
    return loud_regions(tmp / "out" / "agent_output.wav"), meta


def quiet(dur_s: float) -> np.ndarray:
    return np.zeros(int(dur_s * SR), dtype=np.int16)


class RecorderTests(unittest.TestCase):
    def assertRegions(self, got, want, tol=0.12):
        self.assertEqual(len(got), len(want), f"regions {got} vs {want}")
        for (a, b), (c, d) in zip(got, want):
            self.assertAlmostEqual(a, c, delta=tol, msg=f"{got} vs {want}")
            self.assertAlmostEqual(b, d, delta=tol, msg=f"{got} vs {want}")

    def test_gap_between_responses_is_kept(self):
        regs, meta = run_trial(
            TimedAdapter([{"at_ms": 5000, "dur_s": 1.0, "burst": True},
                          {"at_ms": 25000, "dur_s": 1.0, "burst": True}]), quiet(30.0))
        self.assertRegions(regs, [(5.0, 6.0), (25.0, 26.0)])
        self.assertEqual(meta["agent_playback_model"], "arrival_clock_v2")

    def test_jitter_within_tolerance_stays_contiguous(self):
        regs, _ = run_trial(TimedAdapter([{"at_ms": 5000, "dur_s": 2.0}], jitter_pattern=[1, 0, 1, 1]),
                            quiet(10.0))
        self.assertRegions(regs, [(5.0, 7.0)])

    def test_barge_in_cuts_unplayed_audio_and_truncates(self):
        adapter = FakeRealtime([
            (2000, {"type": "response.created"}),
            *[(2000, delta("item_1", 1.0)) for _ in range(10)],       # 10 s delivered at once
            (4000, {"type": "input_audio_buffer.speech_started", "audio_start_ms": 4000}),
            (4500, delta("item_1", 1.0)),                             # late audio of the cut item
            (6000, {"type": "response.created"}),
            (6000, delta("item_2", 1.0)),                             # the reply after the barge-in
        ])
        regs, meta = run_trial(adapter, quiet(9.0))
        self.assertRegions(regs, [(2.0, 4.0), (6.0, 7.0)])
        cuts = [b for b in meta["barge_in"] if b["dropped_ms"] > 0]
        self.assertEqual(len(cuts), 1)
        self.assertAlmostEqual(cuts[0]["dropped_ms"], 8000, delta=100)
        trunc = [m for m in adapter._ws.sent if m["type"] == "conversation.item.truncate"]
        self.assertEqual(len(trunc), 1)
        self.assertEqual(trunc[0]["item_id"], "item_1")
        self.assertAlmostEqual(trunc[0]["audio_end_ms"], 2000, delta=100)

    def test_silent_agent_is_untouched(self):
        adapter = FakeRealtime([
            (1000, {"type": "input_audio_buffer.speech_started", "audio_start_ms": 1000}),
            (2000, {"type": "response.created"}),
            (2000, delta("item_1", 1.0)),
            (5000, {"type": "input_audio_buffer.speech_started", "audio_start_ms": 5000}),
        ])
        regs, meta = run_trial(adapter, quiet(8.0))
        self.assertRegions(regs, [(2.0, 3.0)])
        self.assertTrue(meta["barge_in"], "events must be logged")
        self.assertTrue(all(b["dropped_ms"] == 0 for b in meta["barge_in"]))
        self.assertFalse([m for m in adapter._ws.sent if m["type"] == "conversation.item.truncate"])


if __name__ == "__main__":
    unittest.main()
