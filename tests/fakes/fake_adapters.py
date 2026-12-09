"""In-process fake adapters (no network) for the tests and for ``check_adapter.py --offline``.

ScriptedAdapter answers every user utterance (energy VAD on the input, 0.5 s of quiet ends it)
with a reply tone. Flags turn it into the broken adapters the checker must catch:

  burst=True            reply delivered at once (like the realtime APIs); False = one 80 ms frame
                        per input frame (like a local streaming model)
  barge_in="report"     report user speech during a reply via pop_barge_in_events (and stop)
  barge_in="mute"       expose pop_barge_in_events but never report anything     (broken)
  barge_in="none"       no barge-in support (the model stops by itself)
  wrong_rate=True       return 24 kHz chunks instead of 16 kHz                       (broken)
  final_flush=True      hold all audio until the recorder's last drain                (broken)
  ignore_disconnect=True after force_disconnect() keep returning nothing, never raise (broken)
"""
from __future__ import annotations

from typing import Any

import numpy as np

from fd_benchmark.types import AudioChunk

LOUD_RMS = 800.0


def tone(dur_s: float, sr: int, f: float = 330.0, amp: int = 6000) -> np.ndarray:
    t = np.arange(int(round(dur_s * sr))) / sr
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.int16)


class ScriptedAdapter:
    name = "scripted_fake"

    def __init__(self, *, reply_s: float = 6.0, burst: bool = True, barge_in: str = "report",
                 wrong_rate: bool = False, final_flush: bool = False,
                 ignore_disconnect: bool = False, sample_rate: int = 16000, chunk_ms: int = 80) -> None:
        if barge_in not in {"report", "mute", "none"}:
            raise ValueError("barge_in must be report | mute | none")
        self.reply_s = reply_s
        self.burst = burst
        self.barge_in_mode = barge_in
        self.barge_in = barge_in != "none"  # read by check_adapter.py
        self.wrong_rate = wrong_rate
        self.final_flush = final_flush
        self.ignore_disconnect = ignore_disconnect
        self.sample_rate = sample_rate
        self.chunk_ms = chunk_ms
        self.profiles: list[str | None] = []
        self.interruptions: list[int] = []

    async def start_session(self, profile: str | None = None) -> None:
        self.profiles.append(profile)
        self._pending: list[np.ndarray] = []
        self._held: list[np.ndarray] = []
        self._stream: list[np.ndarray] = []
        self._speaking = False
        self._quiet_ms = 0
        self._reply_end_ms = -1  # feeder time until which the current reply plays
        self._t_ms = 0
        self._events: list[dict[str, Any]] = []
        self._disconnected = False
        self._last_was_drain = False

    def _out_rate(self) -> int:
        return 24000 if self.wrong_rate else self.sample_rate

    async def send_input(self, chunk: AudioChunk) -> None:
        self._last_was_drain = False
        if self._disconnected:
            if self.ignore_disconnect:
                return
            raise RuntimeError("connection to the model server lost mid-session")
        self._t_ms = chunk.t_ms
        pcm = np.frombuffer(chunk.pcm, dtype=np.int16).astype(np.float32)
        loud = pcm.size > 0 and float(np.sqrt(np.mean(pcm * pcm))) >= LOUD_RMS
        dur_ms = int(round(len(pcm) / chunk.sample_rate * 1000))
        if loud:
            self._quiet_ms = 0
            if not self._speaking:
                self._speaking = True
                if self._t_ms < self._reply_end_ms or self._stream:
                    if self.barge_in_mode == "report":
                        self._events.append({"type": "speech_started"})
                    if self.barge_in_mode != "mute":
                        self._stream = []  # the model stops its reply
        else:
            self._quiet_ms += dur_ms
            if self._speaking and self._quiet_ms >= 500:
                self._speaking = False
                reply = tone(self.reply_s, self._out_rate())
                step = int(self._out_rate() * self.chunk_ms / 1000)
                frames = [reply[i: i + step] for i in range(0, len(reply), step)]
                self._reply_end_ms = self._t_ms + int(self.reply_s * 1000)
                if self.burst:
                    self._pending.extend(frames)
                else:
                    self._stream.extend(frames)
        if self._stream:
            self._pending.append(self._stream.pop(0))

    async def drain_output(self) -> list[AudioChunk]:
        final_call = self._last_was_drain  # two drains in a row = the recorder's final drain
        self._last_was_drain = True
        if self._disconnected and not self.ignore_disconnect:
            raise RuntimeError("connection to the model server lost mid-session")
        if self.final_flush and not final_call:
            self._held.extend(self._pending)
            self._pending = []
            return []
        out = self._held + self._pending
        self._held, self._pending = [], []
        sr = self._out_rate()
        return [AudioChunk(pcm=p.tobytes(), sample_rate=sr, t_ms=0) for p in out]

    def pop_barge_in_events(self) -> list[dict[str, Any]]:
        ev, self._events = self._events, []
        return ev

    async def on_playback_interrupted(self, *, played_total_samples: int) -> dict[str, Any]:
        self._pending = []
        self._reply_end_ms = -1
        self.interruptions.append(played_total_samples)
        return {"played_samples": played_total_samples}

    async def force_disconnect(self) -> None:
        self._disconnected = True

    async def end_session(self) -> None:
        self._pending = []

    def get_agent_transcript(self) -> str:
        return ""
