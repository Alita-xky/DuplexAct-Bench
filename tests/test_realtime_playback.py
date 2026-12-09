"""realtime_playback: which item is truncated, at which audio_end_ms, and what is dropped."""
from __future__ import annotations

import asyncio
import base64
import json
import unittest
from collections import deque

import numpy as np

from fd_benchmark.adapters.realtime_playback import RealtimePlaybackMixin


class _WS:
    def __init__(self):
        self.sent = []

    async def send(self, data):
        self.sent.append(json.loads(data))


class Player(RealtimePlaybackMixin):
    name = "player"

    def __init__(self, out_sr=24000, supports_truncate=True):
        self.sample_rate = 16000
        self.output_sample_rate = out_sr
        self._pending_output = deque()
        self._ws = _WS()
        self._supports_truncate = supports_truncate
        self._reset_playback_state()

    def delta(self, ms: float, item: str | None = None, resp: str | None = None) -> bool:
        n = int(self.output_sample_rate * ms / 1000)
        msg = {"type": "response.output_audio.delta",
               "delta": base64.b64encode(np.zeros(n, dtype=np.int16).tobytes()).decode()}
        if item:
            msg["item_id"] = item
        if resp:
            msg["response_id"] = resp
        return self._playback_filter(msg, msg["type"])


def run(coro):
    return asyncio.run(coro)


class TruncateMappingTests(unittest.TestCase):
    def test_cut_inside_second_item(self):
        p = Player()
        p.delta(2000, item="A")
        p.delta(1000, item="B")
        res = run(p.on_playback_interrupted(played_total_samples=int(2.5 * 16000)))
        self.assertEqual(res["item"], "B")
        self.assertEqual(res["audio_end_ms"], 500)
        self.assertTrue(res["truncate_sent"])
        sent = p._ws.sent[-1]
        self.assertEqual((sent["type"], sent["item_id"], sent["content_index"], sent["audio_end_ms"]),
                         ("conversation.item.truncate", "B", 0, 500))
        self.assertTrue(p.delta(200, item="B"), "late audio of the cut item must be dropped")
        self.assertFalse(p.delta(200, item="C"), "a new item plays normally")

    def test_cut_inside_first_item_cuts_later_items_too(self):
        p = Player()
        p.delta(2000, item="A")
        p.delta(1000, item="B")
        res = run(p.on_playback_interrupted(played_total_samples=int(1.2 * 16000)))
        self.assertEqual((res["item"], res["audio_end_ms"]), ("A", 1200))
        self.assertTrue(p.delta(100, item="A"))
        self.assertTrue(p.delta(100, item="B"))

    def test_everything_played_targets_last_item(self):
        p = Player()
        p.delta(1000, item="A")
        res = run(p.on_playback_interrupted(played_total_samples=16000 * 5))
        self.assertEqual((res["item"], res["audio_end_ms"]), ("A", 1000))

    def test_no_truncate_without_real_item_id_or_support(self):
        p = Player()
        p.delta(1000, resp="r1")  # keyed by response id: no conversation item to truncate
        res = run(p.on_playback_interrupted(played_total_samples=8000))
        self.assertEqual(res["item"], "resp:r1")
        self.assertFalse(res["truncate_sent"])
        q = Player(supports_truncate=False)
        q.delta(1000, item="A")
        self.assertFalse(run(q.on_playback_interrupted(played_total_samples=8000))["truncate_sent"])
        self.assertEqual(q._ws.sent, [])

    def test_pending_output_cleared_and_events_popped(self):
        p = Player()
        p._pending_output.append("x")
        p._playback_filter({"type": "input_audio_buffer.speech_started", "audio_start_ms": 10},
                           "input_audio_buffer.speech_started")
        self.assertEqual([e["type"] for e in p.pop_barge_in_events()], ["speech_started"])
        self.assertEqual(p.pop_barge_in_events(), [])
        p.delta(500, item="A")
        run(p.on_playback_interrupted(played_total_samples=1600))
        self.assertEqual(len(p._pending_output), 0)

    def test_truncate_error_is_not_fatal(self):
        p = Player()
        err = {"type": "error", "error": {"event_id": "trunc_1", "message": "unknown event"}}
        self.assertTrue(p._playback_filter(err, "error"))
        other = {"type": "error", "error": {"message": "rate limit"}}
        self.assertFalse(p._playback_filter(other, "error"))


if __name__ == "__main__":
    unittest.main()
