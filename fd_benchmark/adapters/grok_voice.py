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

DEFAULT_BASE_URL = "wss://api.x.ai/v1/realtime"
DEFAULT_MODEL = "grok-voice-latest"
DEFAULT_VOICE = "eve"
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful voice assistant. "
    "Respond naturally and concisely to the user's speech."
)


@contextlib.contextmanager
def _forced_dns_resolution(ws_url: str, ip: str):
    """Temporarily force host resolution for DNS-polluted environments."""
    import socket
    from urllib.parse import urlparse

    host = urlparse(ws_url).hostname
    if not host:
        yield
        return
    original = socket.getaddrinfo

    def _patched(name, port, family=0, type=0, proto=0, flags=0):
        if name == host:
            return [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, int(port or 0))),
            ]
        return original(name, port, family, type, proto, flags)

    socket.getaddrinfo = _patched  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.getaddrinfo = original  # type: ignore[assignment]


def _resample_int16(pcm: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(pcm) == 0:
        return pcm.astype(np.int16, copy=False)
    samples = pcm.astype(np.float32)
    old_x = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
    new_len = max(1, int(round(len(samples) * dst_sr / src_sr)))
    new_x = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
    out = np.interp(new_x, old_x, samples)
    return np.clip(out, -32768, 32767).astype(np.int16)


class GrokVoiceAdapter(RealtimePlaybackMixin):
    """
    xAI Grok Voice Agent Realtime WebSocket client (OpenAI Realtime-compatible).

    Endpoint: wss://api.x.ai/v1/realtime?model=grok-voice-latest
    - Input: PCM16 via input_audio_buffer.append
    - Output: PCM16 via response.output_audio.delta
    """

    name = "grok_voice"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_key_env: str = "XAI_API_KEY",
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        voice: str = DEFAULT_VOICE,
        chunk_ms: int = 80,
        sample_rate: int = 16000,
        output_sample_rate: int = 16000,
        connect_timeout_s: float = 60.0,
        session_timeout_s: float = 60.0,
        default_system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        vad_threshold: float = 0.5,
        vad_silence_duration_ms: int = 500,
        reasoning_effort: str = "none",
        force_resolve_ip: str | None = None,
        proxy_token: str | None = None,
        proxy_token_env: str = "PROXY_TOKEN",
        proxy_token_header: str = "X-Proxy-Token",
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
        self.reasoning_effort = reasoning_effort
        self.force_resolve_ip = (
            force_resolve_ip or os.environ.get("GROK_VOICE_FORCE_RESOLVE_IP", "")
        ).strip() or None
        self.proxy_token = (proxy_token or os.environ.get(proxy_token_env, "")).strip()
        self.proxy_token_env = proxy_token_env
        self.proxy_token_header = proxy_token_header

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
                f"Grok Voice requires API key in ${self.api_key_env}. "
                "Export it or set adapter.grok_voice.api_key in config."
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
        if self.proxy_token:
            headers[self.proxy_token_header] = self.proxy_token
        logger.info(
            "Connecting to Grok Voice Realtime: %s%s",
            self.ws_url,
            f" (resolve={self.force_resolve_ip})" if self.force_resolve_ip else "",
        )
        connect_kwargs: dict = {
            "additional_headers": headers,
            "max_size": 32 * 1024 * 1024,
            "open_timeout": self.connect_timeout_s,
            "ping_interval": 20,
            "ping_timeout": 20,
        }
        sock_patch = contextlib.nullcontext()
        if self.force_resolve_ip:
            sock_patch = _forced_dns_resolution(self.ws_url, self.force_resolve_ip)
        with sock_patch:
            self._ws = await asyncio.wait_for(
                websockets.connect(self.ws_url, **connect_kwargs),
                timeout=self.connect_timeout_s,
            )
        self._recv_task = asyncio.create_task(self._receive_loop())
        await asyncio.wait_for(self._session_ready.wait(), timeout=self.session_timeout_s)
        logger.info("Grok Voice session ready (model=%s voice=%s)", self.model, self.voice)

    async def _send_session_update(self) -> None:
        assert self._ws is not None
        instructions = (self._profile or "").strip() or self.default_system_prompt
        session: dict = {
            "voice": self.voice,
            "instructions": instructions,
            "turn_detection": {
                "type": "server_vad",
                "threshold": self.vad_threshold,
                "silence_duration_ms": self.vad_silence_duration_ms,
            },
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": self.sample_rate}
                },
                "output": {
                    "format": {"type": "audio/pcm", "rate": self.output_sample_rate}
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
                    # Some servers emit only session.created; unlock after update.
                    self._session_ready.set()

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
                    raise RuntimeError(f"Grok Voice error: {msg.get('error')}")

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
                logger.exception("Grok Voice receive loop error: %s", exc)
                raise

    async def send_input(self, chunk: AudioChunk) -> None:
        if self._ws is None:
            raise RuntimeError("Grok Voice session not started")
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
            raise RuntimeError("Grok Voice session not started")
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
        await self._ws.send(json.dumps({"type": "response.create"}))
        logger.debug("Grok Voice inject_instruct @ %sms: %s", t_ms, text[:80])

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
