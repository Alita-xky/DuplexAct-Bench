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

DEFAULT_BASE_URL = "wss://api.openai.com/v1/realtime"
DEFAULT_MODEL = "gpt-realtime-2.1"
DEFAULT_VOICE = "marin"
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


class GPTRealtimeAdapter(RealtimePlaybackMixin):
    """
    OpenAI GPT Realtime WebSocket client.

    Endpoint: wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1
    - Input: PCM16 (pipeline 16 kHz resampled to service input rate, default 24 kHz)
    - Output: PCM16 via response.output_audio.delta / response.audio.delta
    """

    name = "gpt_realtime"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        voice: str = DEFAULT_VOICE,
        chunk_ms: int = 80,
        sample_rate: int = 16000,
        input_sample_rate: int = 24000,
        output_sample_rate: int = 24000,
        connect_timeout_s: float = 60.0,
        session_timeout_s: float = 60.0,
        default_system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        vad_threshold: float = 0.5,
        vad_silence_duration_ms: int = 500,
        turn_detection_type: str = "server_vad",
        reasoning_effort: str | None = None,
    ) -> None:
        self.api_key = (api_key or os.environ.get(api_key_env, "")).strip()
        self.api_key_env = api_key_env
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.voice = voice
        self.chunk_ms = chunk_ms
        self.sample_rate = sample_rate
        self.input_sample_rate = input_sample_rate
        self.output_sample_rate = output_sample_rate
        self.connect_timeout_s = connect_timeout_s
        self.session_timeout_s = session_timeout_s
        self.default_system_prompt = default_system_prompt
        self.vad_threshold = vad_threshold
        self.vad_silence_duration_ms = vad_silence_duration_ms
        self.turn_detection_type = turn_detection_type
        self.reasoning_effort = (reasoning_effort or "").strip() or None

        self._ws = None
        self._recv_task: asyncio.Task | None = None
        self._pending_output: deque[AudioChunk] = deque()
        self._output_t_ms = 0
        self._session_ready = asyncio.Event()
        self._session_update_sent = False
        self._closed = False
        self._profile: str | None = None
        self._text_fragments: list[str] = []
        self._fatal_error: BaseException | None = None

    @property
    def ws_url(self) -> str:
        query = urlencode({"model": self.model})
        return f"{self.base_url}?{query}"

    def _require_api_key(self) -> None:
        if not self.api_key:
            raise RuntimeError(
                f"GPT Realtime requires API key in ${self.api_key_env}. "
                "Export it or set adapter.gpt_realtime.api_key in config."
            )

    async def start_session(self, profile: str | None = None) -> None:
        self._reset_playback_state()
        self._require_api_key()
        self._profile = profile
        self._pending_output.clear()
        self._output_t_ms = 0
        self._closed = False
        self._text_fragments = []
        self._fatal_error = None
        self._session_ready.clear()
        self._session_update_sent = False

        headers = {"Authorization": f"Bearer {self.api_key}"}
        logger.info("Connecting to GPT Realtime: %s", self.ws_url)
        self._ws = await asyncio.wait_for(
            websockets.connect(
                self.ws_url,
                additional_headers=headers,
                max_size=32 * 1024 * 1024,
                open_timeout=self.connect_timeout_s,
                ping_interval=20,
                ping_timeout=20,
            ),
            timeout=self.connect_timeout_s,
        )
        self._recv_task = asyncio.create_task(self._receive_loop())
        await asyncio.wait_for(self._session_ready.wait(), timeout=self.session_timeout_s)
        if self._fatal_error is not None:
            raise RuntimeError(str(self._fatal_error)) from self._fatal_error
        logger.info(
            "GPT Realtime session ready (model=%s voice=%s)", self.model, self.voice
        )

    def _build_turn_detection(self) -> dict | None:
        if not self.turn_detection_type or self.turn_detection_type.lower() in {
            "none",
            "null",
            "off",
        }:
            return None
        if self.turn_detection_type == "semantic_vad":
            return {"type": "semantic_vad"}
        return {
            "type": "server_vad",
            "threshold": self.vad_threshold,
            "silence_duration_ms": self.vad_silence_duration_ms,
        }

    async def _send_session_update(self) -> None:
        assert self._ws is not None
        instructions = (self._profile or "").strip() or self.default_system_prompt
        session: dict = {
            "type": "realtime",
            "model": self.model,
            "output_modalities": ["audio"],
            "instructions": instructions,
            "audio": {
                "input": {
                    "format": {
                        "type": "audio/pcm",
                        "rate": self.input_sample_rate,
                    },
                    "turn_detection": self._build_turn_detection(),
                },
                "output": {
                    "format": {"type": "audio/pcm", "rate": self.output_sample_rate},
                    "voice": self.voice,
                },
            },
        }
        if self.reasoning_effort:
            session["reasoning"] = {"effort": self.reasoning_effort}
        await self._ws.send(json.dumps({"type": "session.update", "session": session}))
        self._session_update_sent = True

    async def _enqueue_audio_b64(self, audio_b64: str) -> None:
        pcm = np.frombuffer(base64.b64decode(audio_b64), dtype=np.int16)
        if len(pcm) == 0:
            return
        pcm_out = _resample_int16(pcm, self.output_sample_rate, self.sample_rate)
        duration_ms = int(len(pcm_out) / self.sample_rate * 1000)
        self._pending_output.append(
            AudioChunk(
                pcm=pcm_out.tobytes(),
                sample_rate=self.sample_rate,
                t_ms=self._output_t_ms,
            )
        )
        self._output_t_ms += max(duration_ms, self.chunk_ms)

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

                elif msg_type in {
                    "response.text.delta",
                    "response.output_text.delta",
                    "response.audio_transcript.delta",
                    "response.output_audio_transcript.delta",
                }:
                    delta = (msg.get("delta") or "").strip()
                    if delta:
                        self._text_fragments.append(delta)

                elif msg_type in {
                    "response.output_text.done",
                    "response.audio_transcript.done",
                    "response.output_audio_transcript.done",
                }:
                    text = (msg.get("text") or msg.get("transcript") or "").strip()
                    if text:
                        self._text_fragments.append(text)

                elif msg_type in {
                    "response.output_audio.delta",
                    "response.audio.delta",
                }:
                    audio_b64 = msg.get("delta")
                    if audio_b64:
                        await self._enqueue_audio_b64(audio_b64)

                elif msg_type == "error":
                    err = RuntimeError(f"GPT Realtime error: {msg.get('error')}")
                    self._fatal_error = err
                    self._session_ready.set()
                    raise err

            if not self._closed:
                # the server closed the socket before end_session: fail the trial
                self._fatal_error = RuntimeError("server closed the connection")
                self._session_ready.set()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self._fatal_error = exc
            self._session_ready.set()
            if not self._closed:
                logger.exception("GPT Realtime receive loop error: %s", exc)
                raise

    async def send_input(self, chunk: AudioChunk) -> None:
        if self._ws is None:
            raise RuntimeError("GPT Realtime session not started")
        await self._session_ready.wait()
        if not chunk.pcm:
            return
        pcm = np.frombuffer(chunk.pcm, dtype=np.int16)
        pcm_in = _resample_int16(pcm, self.sample_rate, self.input_sample_rate)
        await self._ws.send(
            json.dumps(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(pcm_in.tobytes()).decode("ascii"),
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
            raise RuntimeError("GPT Realtime session not started")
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
                    "response": {"output_modalities": ["audio"]},
                }
            )
        )
        logger.debug("GPT Realtime inject_instruct @ %sms: %s", t_ms, text[:80])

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
