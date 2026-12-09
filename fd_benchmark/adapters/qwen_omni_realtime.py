from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
from collections import deque
from urllib.parse import urlencode

import numpy as np
import websockets

from fd_benchmark.adapters.realtime_playback import RealtimePlaybackMixin
from fd_benchmark.types import AudioChunk

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "wss://dashscope.aliyuncs.com/api-ws/v1/realtime"
DEFAULT_MODEL = "qwen3.5-omni-plus-realtime"
DEFAULT_VOICE = "Tina"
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


class QwenOmniRealtimeAdapter(RealtimePlaybackMixin):
    # Model Studio client events have no conversation.item.truncate (docs: client-events):
    # playback is still cut locally on speech_started, nothing is sent to the server.
    _supports_truncate = False
    """
    DashScope Qwen-Omni Realtime WebSocket client (OpenAI Realtime-compatible).

    - Input: 16 kHz mono PCM16 via input_audio_buffer.append
    - Output: PCM16 (default 24 kHz from service) via response.audio.delta
    """

    name = "qwen_omni_realtime"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_key_env: str = "DASHSCOPE_API_KEY",
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        voice: str = DEFAULT_VOICE,
        chunk_ms: int = 80,
        sample_rate: int = 16000,
        output_sample_rate: int = 24000,
        connect_timeout_s: float = 60.0,
        session_timeout_s: float = 60.0,
        default_system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        vad_threshold: float = 0.5,
        vad_silence_duration_ms: int = 500,
    ) -> None:
        self.api_key = (api_key or os.environ.get(api_key_env, "")).strip()
        self.api_key_env = api_key_env
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.voice = voice
        self.chunk_ms = chunk_ms
        self.sample_rate = sample_rate
        self.output_sample_rate = output_sample_rate
        self.connect_timeout_s = connect_timeout_s
        self.session_timeout_s = session_timeout_s
        self.default_system_prompt = default_system_prompt
        self.vad_threshold = vad_threshold
        self.vad_silence_duration_ms = vad_silence_duration_ms

        self._ws = None
        self._recv_task: asyncio.Task | None = None
        self._fatal_error: BaseException | None = None
        self._pending_output: deque[AudioChunk] = deque()
        self._output_t_ms = 0
        self._session_ready = asyncio.Event()
        self._session_update_sent = False
        self._closed = False
        self._profile: str | None = None
        self._text_fragments: list[str] = []

    @property
    def ws_url(self) -> str:
        query = urlencode({"model": self.model})
        return f"{self.base_url}?{query}"

    def _require_api_key(self) -> None:
        if not self.api_key:
            raise RuntimeError(
                f"Qwen Omni Realtime requires API key in ${self.api_key_env}. "
                "Export it or set adapter.qwen_omni_realtime.api_key in config."
            )

    async def start_session(self, profile: str | None = None) -> None:
        self._reset_playback_state()
        self._require_api_key()
        self._profile = profile
        self._pending_output.clear()
        self._output_t_ms = 0
        self._closed = False
        self._text_fragments = []
        self._session_ready.clear()
        self._fatal_error = None
        self._session_update_sent = False

        headers = {"Authorization": f"Bearer {self.api_key}"}
        logger.info("Connecting to Qwen Omni Realtime: %s", self.ws_url)
        self._ws = await asyncio.wait_for(
            websockets.connect(
                self.ws_url,
                additional_headers=headers,
                max_size=32 * 1024 * 1024,
                open_timeout=self.connect_timeout_s,
            ),
            timeout=self.connect_timeout_s,
        )
        self._recv_task = asyncio.create_task(self._receive_loop())
        await asyncio.wait_for(self._session_ready.wait(), timeout=self.session_timeout_s)
        logger.info("Qwen Omni Realtime session ready (model=%s)", self.model)

    async def _send_session_update(self) -> None:
        assert self._ws is not None
        instructions = (self._profile or "").strip() or self.default_system_prompt
        await self._ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "session": {
                        "modalities": ["text", "audio"],
                        "voice": self.voice,
                        "instructions": instructions,
                        "input_audio_format": "pcm16",
                        "output_audio_format": "pcm16",
                        "turn_detection": {
                            "type": "server_vad",
                            "threshold": self.vad_threshold,
                            "silence_duration_ms": self.vad_silence_duration_ms,
                        },
                    },
                }
            )
        )
        self._session_update_sent = True

    async def _receive_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                if isinstance(raw, bytes):
                    continue
                msg = json.loads(raw)
                msg_type = msg.get("type", "")
                if self._playback_filter(msg, msg_type):
                    continue

                if msg_type == "session.created" and not self._session_update_sent:
                    await self._send_session_update()

                elif msg_type == "session.updated":
                    self._session_ready.set()

                elif msg_type == "response.text.delta":
                    delta = (msg.get("delta") or "").strip()
                    if delta:
                        self._text_fragments.append(delta)

                elif msg_type == "response.audio_transcript.delta":
                    delta = (msg.get("delta") or "").strip()
                    if delta:
                        self._text_fragments.append(delta)

                elif msg_type == "response.audio.delta":
                    audio_b64 = msg.get("delta")
                    if not audio_b64:
                        continue
                    pcm = np.frombuffer(base64.b64decode(audio_b64), dtype=np.int16)
                    if len(pcm) == 0:
                        continue
                    pcm_out = _resample_int16(
                        pcm, self.output_sample_rate, self.sample_rate
                    )
                    duration_ms = int(len(pcm_out) / self.sample_rate * 1000)
                    self._pending_output.append(
                        AudioChunk(
                            pcm=pcm_out.tobytes(),
                            sample_rate=self.sample_rate,
                            t_ms=self._output_t_ms,
                        )
                    )
                    self._output_t_ms += max(duration_ms, self.chunk_ms)

                elif msg_type == "error":
                    raise RuntimeError(f"Qwen Omni Realtime error: {msg.get('error')}")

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
                logger.exception("Qwen Omni Realtime receive loop error: %s", exc)
                raise

    async def send_input(self, chunk: AudioChunk) -> None:
        if self._ws is None:
            raise RuntimeError("Qwen Omni Realtime session not started")
        await self._session_ready.wait()
        if not chunk.pcm:
            return
        await self._ws.send(
            json.dumps(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(chunk.pcm).decode("ascii"),
                }
            )
        )

    async def drain_output(self) -> list[AudioChunk]:
        await asyncio.sleep(0)
        if self._fatal_error is not None:
            raise RuntimeError(f"model server failed mid-session: {self._fatal_error}")
        chunks = list(self._pending_output)
        self._pending_output.clear()
        return chunks

    async def inject_instruct(self, text: str, t_ms: int = 0) -> None:
        if self._ws is None:
            raise RuntimeError("Qwen Omni Realtime session not started")
        await self._session_ready.wait()
        await self._ws.send(
            json.dumps(
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": text}],
                    },
                }
            )
        )
        await self._ws.send(
            json.dumps(
                {
                    "type": "response.create",
                    "response": {"modalities": ["text", "audio"]},
                }
            )
        )
        logger.debug("Qwen Omni inject_instruct @ %sms: %s", t_ms, text[:80])

    async def end_session(self) -> None:
        self._closed = True
        if self._ws is not None:
            try:
                await self._ws.send(json.dumps({"type": "session.close"}))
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

    def get_agent_transcript(self) -> str:
        return "".join(self._text_fragments).strip()
