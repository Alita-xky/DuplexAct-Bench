"""Recorder / adapter robustness: repeated barge-ins, exact audio placement, missing inputs,
unknown adapter types."""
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
from fd_benchmark.adapters.factory import build_adapter
from fd_benchmark.adapters.realtime_playback import RealtimePlaybackMixin
from fd_benchmark.types import AudioChunk, TrialManifest

SR = 16000


class _WS:
    def __init__(self):
        self.sent = []

    async def send(self, m):
        self.sent.append(json.loads(m))


class _Realtime(RealtimePlaybackMixin):
    name = "fake"
    sample_rate = SR
    output_sample_rate = SR

    def __init__(self):
        self._pending_output = deque()
        self._ws = _WS()
        self._reset_playback_state()

    def deliver(self, item, secs):
        pcm = (np.ones(int(SR * secs)) * 3000).astype(np.int16).tobytes()
        msg = {"type": "response.output_audio.delta", "item_id": item,
               "delta": base64.b64encode(pcm).decode()}
        if not self._playback_filter(msg, msg["type"]):
            self._pending_output.append(AudioChunk(pcm=pcm, sample_rate=SR, t_ms=0))

    async def drain_output(self):
        out = list(self._pending_output)
        self._pending_output.clear()
        return out


class _OddChunks:
    """One 3 s reply in chunks of 1355 samples (not a whole number of milliseconds)."""
    name = "odd"

    async def start_session(self, profile=None):
        self._sent = False

    async def send_input(self, chunk):
        self._at = chunk.t_ms

    async def drain_output(self):
        if self._sent or self._at < 1000:
            return []
        self._sent = True
        x = (3000 * np.sin(2 * np.pi * 220 * np.arange(3 * SR) / SR)).astype(np.int16)
        return [AudioChunk(pcm=x[i:i + 1355].tobytes(), sample_rate=SR, t_ms=0) for i in range(0, len(x), 1355)]

    async def end_session(self):
        pass


def _trial(tmp: Path, **kw) -> TrialManifest:
    base = {"trial_id": "t", "scenario": "agent_active_silence", "condition_type": "in_session",
            "language": "en"}
    base.update(kw)
    return TrialManifest.model_validate(base)


class RobustnessTest(unittest.TestCase):
    def test_second_barge_in_truncates_the_reply_being_played(self):
        async def run():
            a, chunks = _Realtime(), []
            a.deliver("A", 10.0)
            await rec._drain_adapter_output(a, chunks, session_t_ms=0)
            a._barge_in_events.append({"type": "speech_started"})
            await rec._apply_barge_in(a, chunks, now_ms=3000)
            a.deliver("B", 6.0)
            await rec._drain_adapter_output(a, chunks, session_t_ms=10000)
            a._barge_in_events.append({"type": "speech_started"})
            await rec._apply_barge_in(a, chunks, now_ms=12000)
            return [(m["item_id"], m["audio_end_ms"]) for m in a._ws.sent]
        self.assertEqual(asyncio.run(run()), [("A", 3000), ("B", 2000)])

    def test_odd_chunk_sizes_leave_no_gaps(self):
        tmp = Path(tempfile.mkdtemp(prefix="odd_"))
        sf.write(str(tmp / "u.wav"), np.zeros(SR * 2, dtype=np.int16), SR, subtype="PCM_16")
        asyncio.run(rec.record_trial(root=tmp, trial=_trial(tmp, user_audio_path=str(tmp / "u.wav")),
                                     adapter=_OddChunks(), trial_dir=tmp / "out", sample_rate=SR,
                                     chunk_ms=80, realtime_factor=0.0, agent_silence_hang_s=1.0,
                                     post_wav_idle_s=1.0))
        y, _ = sf.read(str(tmp / "out" / "agent_output.wav"), dtype="int16")
        nz = np.flatnonzero(y)
        body = y[nz[0]: nz[-1] + 1]
        self.assertEqual(len(body), 3 * SR - 1)  # contiguous: no inserted or dropped samples
        x = (3000 * np.sin(2 * np.pi * 220 * np.arange(3 * SR) / SR)).astype(np.int16)
        start = nz[0] - 1  # the tone starts with a zero sample
        self.assertTrue(np.array_equal(y[start: start + 3 * SR], x))

    def test_missing_user_audio_is_an_error(self):
        tmp = Path(tempfile.mkdtemp(prefix="miss_"))
        with self.assertRaises(FileNotFoundError):
            asyncio.run(rec.record_trial(root=tmp, trial=_trial(tmp, user_audio_path="data/missing.wav"),
                                         adapter=_OddChunks(), trial_dir=tmp / "out", sample_rate=SR,
                                         realtime_factor=0.0))

    def test_unknown_adapter_type_is_an_error(self):
        with self.assertRaises(ValueError):
            build_adapter({"adapter": {"type": "qwen_audio"}})


if __name__ == "__main__":
    unittest.main()


class TranscriptTest(unittest.TestCase):
    def test_deltas_keep_spaces_and_done_is_not_duplicated(self):
        from fd_benchmark.adapters.transcript import TranscriptAssembler
        t = TranscriptAssembler()
        for d in ("Hello", " there,", " friend."):
            t.delta({"item_id": "a", "delta": d}, "response.output_audio_transcript.delta")
        t.done({"item_id": "a", "transcript": "Hello there, friend."}, "response.output_audio_transcript.done")
        t.delta({"item_id": "b", "delta": "Second."}, "response.output_audio_transcript.delta")
        t.delta({"item_id": "b", "delta": "ignored text channel"}, "response.output_text.delta")
        self.assertEqual(t.text(), "Hello there, friend. Second.")


class EnvLocalTest(unittest.TestCase):
    def test_cli_loads_env_local_next_to_config(self):
        import os
        from fd_benchmark.cli import _load_env_local
        tmp = Path(tempfile.mkdtemp(prefix="env_"))
        (tmp / "m.env.local").write_text('# key\nexport FDB_TEST_KEY_X="abc"\n')
        os.environ.pop("FDB_TEST_KEY_X", None)
        _load_env_local(tmp / "m_bc_noidle.yaml")
        self.assertEqual(os.environ.get("FDB_TEST_KEY_X"), "abc")
