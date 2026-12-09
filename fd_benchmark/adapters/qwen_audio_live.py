from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import time
import uuid
from collections import deque
from urllib.parse import urlencode

import numpy as np
import websockets

from fd_benchmark.types import AudioChunk

logger = logging.getLogger(__name__)

# Qwen-Audio-Live (Model Studio). The documented endpoint is the workspace domain
# wss://{WorkspaceId}.cn-beijing.maas.aliyuncs.com/api-ws/v1/live; the shared
# /api-ws/v1/realtime path also serves this model.
DEFAULT_BASE_URL = "wss://dashscope.aliyuncs.com/api-ws/v1/realtime"
DEFAULT_SERVICE = "qwen-audio-3.1-live"
# front-end model; duplex turn-taking requires qwen-audio-4.0-realtime-preview
DEFAULT_SESSION_MODEL = "qwen-audio-4.0-realtime-preview"
DEFAULT_VOICE = "yunshu"
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful voice assistant. "
    "Respond naturally and concisely to the user's speech."
)


def _resample_int16(pcm: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(pcm) == 0:
        return pcm.astype(np.int16, copy=False)
    samples = pcm.astype(np.float32)
    old_x = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
    new_len = max(1, int(round(len(samples) * dst_sr / src_sr)))
    new_x = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
    out = np.interp(new_x, old_x, samples)
    return np.clip(out, -32768, 32767).astype(np.int16)


class QwenAudioLiveAdapter:
    """
    Qwen-Audio-Live WebSocket client in duplex mode (turn_detection = duplex).

    - Input: 16 kHz mono PCM16 via session.input_audio.append (streamed continuously)
    - Output: 24 kHz mono PCM16 via session.output_audio.delta
    The service decides itself when to speak, yield and resume; it sends no barge-in
    event, so the recorder keeps the audio as delivered (like Moshi / PersonaPlex).
    Delegation is left off, so the model answers every request itself.
    """

    name = "qwen_audio_live"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_key_env: str = "DASHSCOPE_API_KEY",
        base_url: str = DEFAULT_BASE_URL,
        service: str = DEFAULT_SERVICE,
        session_model: str = DEFAULT_SESSION_MODEL,
        voice: str = DEFAULT_VOICE,
        chunk_ms: int = 80,
        sample_rate: int = 16000,
        output_sample_rate: int = 24000,
        connect_timeout_s: float = 60.0,
        session_timeout_s: float = 60.0,
        default_system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        session_log: str | None = None,
    ) -> None:
        # optional JSONL file: one line per session (billed seconds, close reason, delta timing)
        self.session_log = session_log
        self.api_key = (api_key or os.environ.get(api_key_env, "")).strip()
        self.api_key_env = api_key_env
        self.base_url = base_url.rstrip("/")
        self.service = service
        self.session_model = session_model
        self.voice = voice
        self.chunk_ms = chunk_ms
        self.sample_rate = sample_rate
        self.output_sample_rate = output_sample_rate
        self.connect_timeout_s = connect_timeout_s
        self.session_timeout_s = session_timeout_s
        self.default_system_prompt = default_system_prompt

        self._ws = None
        self._recv_task: asyncio.Task | None = None
        self._fatal_error: BaseException | None = None
        self._pending_output: deque[AudioChunk] = deque()
        self._output_t_ms = 0
        self._session_ready = asyncio.Event()
        self._session_closed = asyncio.Event()
        self._session_update_sent = False
        self._closed = False
        self._profile: str | None = None
        self._text_fragments: list[str] = []
        self._user_text: list[str] = []
        self.usage_seconds: float | None = None
        self.close_reason: str | None = None
        # per output delta: server start/end ms and local arrival time (s since connect)
        self.delta_log: list[tuple] = []
        self.event_log: list[tuple] = []
        self._t0 = 0.0

    @property
    def ws_url(self) -> str:
        return f"{self.base_url}?{urlencode({'model': self.service})}"

    async def start_session(self, profile: str | None = None) -> None:
        if not self.api_key:
            raise RuntimeError(f"Qwen-Audio-Live requires an API key in ${self.api_key_env}.")
        self._profile = profile
        self._pending_output.clear()
        self._output_t_ms = 0
        self._closed = False
        self._text_fragments = []
        self._user_text = []
        self._session_ready.clear()
        self._session_closed.clear()
        self._fatal_error = None
        self._session_update_sent = False
        self.usage_seconds = None
        self.close_reason = None
        self.delta_log = []
        self.event_log = []

        headers = {"Authorization": f"Bearer {self.api_key}"}
        logger.info("Connecting to Qwen-Audio-Live: %s", self.ws_url)
        self._ws = await asyncio.wait_for(
            websockets.connect(
                self.ws_url,
                additional_headers=headers,
                max_size=32 * 1024 * 1024,
                open_timeout=self.connect_timeout_s,
            ),
            timeout=self.connect_timeout_s,
        )
        self._t0 = time.monotonic()
        self._recv_task = asyncio.create_task(self._receive_loop())
        await asyncio.wait_for(self._session_ready.wait(), timeout=self.session_timeout_s)
        if self._fatal_error is not None:
            raise RuntimeError(f"Qwen-Audio-Live session setup failed: {self._fatal_error}")
        logger.info("Qwen-Audio-Live session ready (front-end model=%s)", self.session_model)

    async def _send_session_update(self) -> None:
        assert self._ws is not None
        instructions = (self._profile or "").strip() or self.default_system_prompt
        await self._ws.send(json.dumps({
            "type": "session.update",
            "event_id": "evt_" + uuid.uuid4().hex[:12],
            "session": {
                "model": self.session_model,
                "modalities": ["text", "audio"],
                "voice": self.voice,
                "instructions": instructions,
                "turn_detection": {"type": "duplex"},
                # no "delegation" field: the service then answers everything itself
                # (delegation "none"); "client" would hand long tasks to the caller.
            },
        }))
        self._session_update_sent = True

    async def _receive_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                if isinstance(raw, bytes):
                    continue
                msg = json.loads(raw)
                t = msg.get("type", "")
                if t not in ("session.output_audio.delta", "session.output_transcript.delta",
                             "session.input_transcript.delta"):
                    self.event_log.append((round(time.monotonic() - self._t0, 3), t,
                                           json.dumps(msg, ensure_ascii=False)[:600]))

                if t == "session.created" and not self._session_update_sent:
                    await self._send_session_update()
                elif t == "session.updated":
                    self._session_ready.set()
                elif t == "session.output_audio.delta":
                    audio_b64 = msg.get("delta")
                    if not audio_b64:
                        continue
                    pcm = np.frombuffer(base64.b64decode(audio_b64), dtype=np.int16)
                    if len(pcm) == 0:
                        continue
                    self.delta_log.append((msg.get("start_ms"), msg.get("end_ms"),
                                           round(time.monotonic() - self._t0, 3), len(pcm)))
                    pcm_out = _resample_int16(pcm, self.output_sample_rate, self.sample_rate)
                    duration_ms = int(len(pcm_out) / self.sample_rate * 1000)
                    self._pending_output.append(AudioChunk(
                        pcm=pcm_out.tobytes(), sample_rate=self.sample_rate, t_ms=self._output_t_ms))
                    self._output_t_ms += max(duration_ms, 1)
                elif t == "session.output_transcript.delta":
                    if msg.get("delta"):
                        self._text_fragments.append(msg["delta"])
                elif t == "session.input_transcript.delta":
                    if msg.get("delta"):
                        self._user_text.append(msg["delta"])
                elif t == "session.usage.updated":
                    secs = (msg.get("usage") or {}).get("seconds")
                    if secs is not None:
                        self.usage_seconds = float(secs)
                elif t == "session.closed":
                    self.close_reason = msg.get("reason")
                    secs = (msg.get("usage") or {}).get("seconds")
                    if secs is not None:
                        self.usage_seconds = float(secs)
                    self._session_closed.set()
                    if not self._closed:
                        raise RuntimeError(f"session closed by server: {self.close_reason}")
                elif t == "session.delegation.created":
                    logger.warning("Qwen-Audio-Live delegated a task to the client; "
                                   "this adapter does not answer delegations")
                elif t == "error":
                    raise RuntimeError(f"Qwen-Audio-Live error: {msg.get('error')}")

            if not self._closed:
                # the server closed the socket before end_session: fail the trial
                self._fatal_error = RuntimeError("server closed the connection")
                self._session_ready.set()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self._fatal_error = exc  # fail the trial (drain_output raises)
            self._session_ready.set()
            if not self._closed:
                logger.exception("Qwen-Audio-Live receive loop error: %s", exc)

    async def send_input(self, chunk: AudioChunk) -> None:
        if self._ws is None:
            raise RuntimeError("Qwen-Audio-Live session not started")
        await self._session_ready.wait()
        if self._fatal_error is not None:
            raise RuntimeError(f"model server failed mid-session: {self._fatal_error}")
        if not chunk.pcm:
            return
        await self._ws.send(json.dumps({
            "type": "session.input_audio.append",
            "audio": base64.b64encode(chunk.pcm).decode("ascii"),
        }))

    async def drain_output(self) -> list[AudioChunk]:
        await asyncio.sleep(0)
        if self._fatal_error is not None:
            raise RuntimeError(f"model server failed mid-session: {self._fatal_error}")
        chunks = list(self._pending_output)
        self._pending_output.clear()
        return chunks

    async def inject_instruct(self, text: str, t_ms: int = 0) -> None:
        if self._ws is None:
            raise RuntimeError("Qwen-Audio-Live session not started")
        await self._session_ready.wait()
        await self._ws.send(json.dumps({
            "type": "session.item.create",
            "event_id": "evt_" + uuid.uuid4().hex[:12],
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}],
            },
        }))
        logger.debug("Qwen-Audio-Live inject_instruct @ %sms: %s", t_ms, text[:80])

    async def end_session(self) -> None:
        self._closed = True
        if self._ws is not None:
            try:
                await self._ws.send(json.dumps({"type": "session.close", "event_id": "evt_close"}))
                # wait briefly for session.closed so the final billed seconds are known
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self._session_closed.wait(), timeout=5.0)
            except Exception:
                pass
            if self._recv_task is not None:
                self._recv_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._recv_task
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
        self._pending_output.clear()
        if self.session_log:
            with contextlib.suppress(Exception), open(self.session_log, "a") as f:
                f.write(json.dumps({
                    "closed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "service": self.service, "session_model": self.session_model,
                    "billed_s": self.usage_seconds, "close_reason": self.close_reason,
                    "error": None if self._fatal_error is None else str(self._fatal_error),
                    "agent_text": self.get_agent_transcript(),
                    "user_text": "".join(self._user_text).strip(),
                    "deltas": self.delta_log,  # (start_ms, end_ms, arrival_s, n_samples_24k)
                    "events": self.event_log,  # (arrival_s, type, json) of non-audio events
                }, ensure_ascii=False) + "\n")
        logger.info("Qwen-Audio-Live session closed (reason=%s, billed_s=%s)",
                    self.close_reason, self.usage_seconds)

    def get_agent_transcript(self) -> str:
        return "".join(self._text_fragments).strip()
