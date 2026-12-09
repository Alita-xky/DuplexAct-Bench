"""Template adapter for a model with its own full-duplex protocol (release addition).

Copy this file into your own package, change the parts marked ``ADAPT``, and load it without
touching the benchmark code::

    adapter:
      type: "my_package.my_adapter:MyDuplexAdapter"     # or "path/to/my_adapter.py:MyDuplexAdapter"
    model:                                             # -> keyword arguments of __init__
      url: ws://127.0.0.1:9000/duplex

As shipped, the class is a working client for a minimal reference protocol (raw PCM over one
WebSocket), so it can be tried against tests/fakes/fake_pcm_server.py:

  client -> server   text   {"type": "session.start", "system_prompt": str,
                             "input_sample_rate": int, "output_sample_rate": int}
                     binary PCM16 mono little-endian at input_sample_rate, one 80 ms chunk per frame
                     text   {"type": "playback.interrupted", "played_ms": int}   (barge_in only)
                     text   {"type": "session.end"}
  server -> client   text   {"type": "session.ready"}
                     binary PCM16 mono at output_sample_rate, sent as it is generated
                     text   {"type": "transcript", "text": str}                 (optional)
                     text   {"type": "barge_in"}   (optional, see "Barge-in" below)
                     text   {"type": "error", "message": str}

Rules every adapter must follow (the recorder relies on them; scripts/check_adapter.py tests them):

1. Input: ``send_input`` receives 16 kHz PCM16 mono in 80 ms chunks, paced at real time by the
   recorder. Forward each chunk right away (resample if your model needs another rate). Do not
   buffer input to send it faster or slower than real time.
2. Output: ``drain_output`` returns the audio that arrived since the last call, as AudioChunk at
   16 kHz PCM16 (resample here). Return it as soon as it arrives.
3. Never pad silence and never time-stamp audio yourself: the recorder places every chunk on the
   session clock at the moment it is drained (contiguous while audio is still playing, at its
   arrival time after a pause). ``AudioChunk.t_ms`` is ignored. If your model streams silence
   frames continuously (like Moshi), return them as they come; that is the model's own output.
4. Profiles: ``start_session(profile)`` gets the Pre-session profile text for Pre-session trials and
   ``None`` otherwise. Use the profile as the system prompt; with ``None`` use the paper's generic
   instruction (below). In-session and No-explicit trials carry their instructions in the user
   audio: never send any other text instruction during a session (``inject_instruct`` is not used).
5. Lost connection: if the connection drops or the server reports an error mid-session, raise from
   ``drain_output`` / ``send_input``. A trial must fail (and be retried), never be recorded as
   silence.
6. Session end: the recorder decides when the session ends (by default 18 s after the agent's last
   audio, or 18 s of quiet after the user audio; Agent Backchannel configs end with the user
   audio). ``end_session`` only closes the connection.

Barge-in (optional): only needed when your server sends audio faster than real time (like the
realtime APIs), so a client would still be "playing" audio that the user talks over. Then set
``barge_in: true``: when the server reports that the user started speaking, ``pop_barge_in_events``
returns it, the recorder removes the agent audio that had not been played yet and calls
``on_playback_interrupted(played_total_samples=...)``. Models that stream in real time and stop by
themselves should leave ``barge_in`` false.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
from collections import deque
from typing import Any

import numpy as np
import websockets

from fd_benchmark.types import AudioChunk

logger = logging.getLogger(__name__)

PAPER_GENERIC_INSTRUCTION = (
    "You are a helpful voice assistant. "
    "Respond naturally and concisely to the user's speech."
)


def resample_int16(pcm: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Linear resampler (same as the built-in adapters). Replace with a better one if you like."""
    if src_sr == dst_sr or len(pcm) == 0:
        return pcm.astype(np.int16, copy=False)
    samples = pcm.astype(np.float32)
    old_x = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
    new_len = max(1, int(round(len(samples) * dst_sr / src_sr)))
    new_x = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
    return np.clip(np.interp(new_x, old_x, samples), -32768, 32767).astype(np.int16)


class TemplateDuplexAdapter:
    name = "template_duplex"  # ADAPT: shown in session_meta.json ("adapter")

    def __init__(
        self,
        *,
        url: str,                                  # ADAPT: your endpoint
        api_key_env: str | None = None,            # optional: env var holding a key
        auth_header: str = "Authorization",
        auth_prefix: str = "Bearer ",
        input_sample_rate: int = 16000,            # rate your model expects
        output_sample_rate: int = 24000,           # rate your model sends
        system_prompt: str = PAPER_GENERIC_INSTRUCTION,
        barge_in: bool = False,
        connect_timeout_s: float = 30.0,
        ready_timeout_s: float = 30.0,
        adapter_name: str | None = None,
        sample_rate: int = 16000,                  # recorder rate (top-level config), always 16 kHz
        chunk_ms: int = 80,
    ) -> None:
        self.url = url
        self.api_key = os.environ.get(api_key_env, "").strip() if api_key_env else ""
        self.auth_header = auth_header
        self.auth_prefix = auth_prefix
        self.input_sample_rate = int(input_sample_rate)
        self.output_sample_rate = int(output_sample_rate)
        self.default_system_prompt = system_prompt
        self.barge_in = bool(barge_in)
        self.connect_timeout_s = float(connect_timeout_s)
        self.ready_timeout_s = float(ready_timeout_s)
        self.sample_rate = int(sample_rate)
        self.chunk_ms = int(chunk_ms)
        if adapter_name:
            self.name = adapter_name

        self._ws = None
        self._recv_task: asyncio.Task | None = None
        self._pending: deque[AudioChunk] = deque()
        self._ready = asyncio.Event()
        self._closed = False
        self._fatal_error: BaseException | None = None
        self._text: list[str] = []
        self._barge_in_events: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ session
    async def start_session(self, profile: str | None = None) -> None:
        self._pending.clear()
        self._ready.clear()
        self._closed = False
        self._fatal_error = None
        self._text = []
        self._barge_in_events = []
        headers = {self.auth_header: f"{self.auth_prefix}{self.api_key}"} if self.api_key else None
        self._ws = await asyncio.wait_for(
            websockets.connect(self.url, additional_headers=headers, max_size=16 * 1024 * 1024),
            timeout=self.connect_timeout_s,
        )
        self._recv_task = asyncio.create_task(self._receive_loop())
        # ADAPT: how your model receives the system prompt / persona.
        system_prompt = (profile or "").strip() or self.default_system_prompt
        await self._ws.send(json.dumps({
            "type": "session.start",
            "system_prompt": system_prompt,
            "input_sample_rate": self.input_sample_rate,
            "output_sample_rate": self.output_sample_rate,
        }))
        await asyncio.wait_for(self._ready.wait(), timeout=self.ready_timeout_s)
        if self._fatal_error is not None:
            raise RuntimeError(f"session start failed: {self._fatal_error}")

    async def end_session(self) -> None:
        self._closed = True
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.send(json.dumps({"type": "session.end"}))  # ADAPT
            if self._recv_task is not None:
                self._recv_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._recv_task
            with contextlib.suppress(Exception):
                await self._ws.close()
            self._ws = None
        self._pending.clear()

    # ------------------------------------------------------------------ audio in / out
    async def send_input(self, chunk: AudioChunk) -> None:
        if self._ws is None:
            raise RuntimeError("session not started")
        self._raise_if_lost()
        pcm = np.frombuffer(chunk.pcm, dtype=np.int16)
        pcm = resample_int16(pcm, chunk.sample_rate, self.input_sample_rate)
        await self._ws.send(pcm.tobytes())  # ADAPT: your input frame format

    async def drain_output(self) -> list[AudioChunk]:
        await asyncio.sleep(0)
        self._raise_if_lost()
        out = list(self._pending)
        self._pending.clear()
        return out

    def _raise_if_lost(self) -> None:
        if self._fatal_error is not None and not self._closed:
            raise RuntimeError(f"connection to the model server lost mid-session: {self._fatal_error}")

    async def _receive_loop(self) -> None:
        assert self._ws is not None
        try:
            async for msg in self._ws:
                if isinstance(msg, bytes):
                    # ADAPT: decode your output frames to int16 PCM at output_sample_rate
                    pcm = np.frombuffer(msg, dtype=np.int16)
                    pcm16k = resample_int16(pcm, self.output_sample_rate, self.sample_rate)
                    if len(pcm16k):
                        self._pending.append(
                            AudioChunk(pcm=pcm16k.tobytes(), sample_rate=self.sample_rate, t_ms=0)
                        )
                    continue
                event = json.loads(msg)
                kind = event.get("type")
                if kind == "session.ready":
                    self._ready.set()
                elif kind == "transcript":
                    self._text.append(str(event.get("text") or ""))
                elif kind == "barge_in" and self.barge_in:
                    self._barge_in_events.append({"type": "barge_in"})
                elif kind == "error":
                    raise RuntimeError(f"server error: {event.get('message')}")
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            if not self._closed:
                self._fatal_error = exc
                self._ready.set()
        else:
            if not self._closed:
                self._fatal_error = RuntimeError("server closed the connection")
                self._ready.set()

    # ------------------------------------------------------------------ optional hooks
    def get_agent_transcript(self) -> str:
        """Optional: model text, used to start the user barge-in of keyword trials on time."""
        return " ".join(t for t in self._text if t).strip()

    def pop_barge_in_events(self) -> list[dict[str, Any]]:
        """Optional (barge_in: true): server events meaning "the user started speaking"."""
        ev, self._barge_in_events = self._barge_in_events, []
        return ev

    async def on_playback_interrupted(self, *, played_total_samples: int) -> dict[str, Any]:
        """Optional (barge_in: true): playback stopped after ``played_total_samples`` (16 kHz).

        Drop audio not yet drained and tell the server how much the user heard."""
        self._pending.clear()
        played_ms = int(played_total_samples / self.sample_rate * 1000)
        if self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.send(json.dumps({"type": "playback.interrupted", "played_ms": played_ms}))
        return {"played_ms": played_ms}

    async def force_disconnect(self) -> None:
        """Test hook for scripts/check_adapter.py: drop the connection mid-session."""
        if self._ws is not None:
            await self._ws.close()
