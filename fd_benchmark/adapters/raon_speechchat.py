from __future__ import annotations

import asyncio
import contextlib
import logging
import ssl
from collections import deque
from enum import IntEnum
from urllib.parse import quote, urlencode

import numpy as np
import websockets

from fd_benchmark.types import AudioChunk

logger = logging.getLogger(__name__)

SERVER_SAMPLE_RATE = 24000
DEFAULT_PROMPT = "eng:full_duplex:listen-first"
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful voice assistant. "
    "Respond naturally and concisely to the user's speech."
)


class _MessageKind(IntEnum):
    READY = 0x00
    AUDIO = 0x01
    TEXT = 0x02
    ERROR = 0x05
    CLOSE = 0x06
    PING = 0x07
    PONG = 0x08


def _pcm_int16_to_float32(pcm: bytes) -> np.ndarray:
    if not pcm:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def _resample_float32(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(samples) == 0:
        return samples.astype(np.float32, copy=False)
    old_x = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
    new_len = max(1, int(round(len(samples) * dst_sr / src_sr)))
    new_x = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
    return np.interp(new_x, old_x, samples).astype(np.float32)


def _float32_to_pcm_int16(samples: np.ndarray) -> bytes:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    return pcm.tobytes()


def _encode_audio_frame(pcm_f32: np.ndarray) -> bytes:
    return bytes([_MessageKind.AUDIO]) + pcm_f32.astype("<f4", copy=False).tobytes()


def _encode_pong_frame() -> bytes:
    # Gateway keepalive: client must reply PONG to application-level PING.
    return bytes([_MessageKind.PONG])


class RaonSpeechChatAdapter:
    """
    WebSocket client for Raon-SpeechChat-Demo gateway.

    Protocol (proto/messages.py):
    - wss://host:port/ws/chat?prompt=...&custom_system_prompt=...
    - Binary frames: [1 byte kind][payload]
    - AUDIO (0x01): float32 LE PCM @ 24 kHz, 1920 samples/frame (80 ms)
    - READY (0x00) before streaming input
    - CLOSE (0x06) to end session
    """

    name = "raon_speechchat"

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8083,
        ws_path: str = "/ws/chat",
        chunk_ms: int = 80,
        sample_rate: int = 16000,
        output_sample_rate: int = 24000,
        use_ssl: bool = True,
        ssl_verify: bool = False,
        connect_timeout_s: float = 180.0,
        session_ready_timeout_s: float = 180.0,
        prompt: str = DEFAULT_PROMPT,
        temperature: float = 0.7,
        default_system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.host = host
        self.port = port
        self.ws_path = ws_path if ws_path.startswith("/") else f"/{ws_path}"
        self.chunk_ms = chunk_ms
        self.sample_rate = sample_rate
        self.output_sample_rate = output_sample_rate
        self.use_ssl = use_ssl
        self.ssl_verify = ssl_verify
        self.connect_timeout_s = connect_timeout_s
        self.session_ready_timeout_s = session_ready_timeout_s
        self.prompt = prompt
        self.temperature = temperature
        self.default_system_prompt = default_system_prompt

        self._ws = None
        self._recv_task: asyncio.Task | None = None
        self._pending_output: deque[AudioChunk] = deque()
        self._output_t_ms = 0
        self._input_buffer = np.zeros(0, dtype=np.float32)
        self._server_frame_samples = max(
            1, int(self.output_sample_rate * self.chunk_ms / 1000)
        )
        self._session_ready = asyncio.Event()
        self._closed = False
        self._fatal_error: BaseException | None = None
        self._profile: str | None = None
        self._text_fragments: list[str] = []

    def _build_ws_url(self, profile: str | None) -> str:
        profile_text = (profile or "").strip()
        system_prompt = profile_text or self.default_system_prompt
        style = "custom" if profile_text else "generic"
        query = urlencode(
            {
                "prompt": self.prompt,
                "system_prompt_style": style,
                "custom_system_prompt": system_prompt,
                "temperature": str(self.temperature),
            },
            quote_via=quote,
        )
        scheme = "wss" if self.use_ssl else "ws"
        return f"{scheme}://{self.host}:{self.port}{self.ws_path}?{query}"

    async def start_session(self, profile: str | None = None) -> None:
        self._profile = profile
        self._pending_output.clear()
        self._output_t_ms = 0
        self._input_buffer = np.zeros(0, dtype=np.float32)
        self._closed = False
        self._fatal_error: BaseException | None = None
        self._text_fragments = []
        self._session_ready.clear()

        ssl_ctx = None
        if self.use_ssl:
            ssl_ctx = ssl.create_default_context()
            if not self.ssl_verify:
                ssl_ctx.check_hostname = False
                ssl_ctx.verify_mode = ssl.CERT_NONE

        ws_url = self._build_ws_url(profile)
        logger.info("Connecting to Raon-SpeechChat at %s", ws_url)
        self._ws = await asyncio.wait_for(
            websockets.connect(
                ws_url,
                ssl=ssl_ctx,
                max_size=32 * 1024 * 1024,
                open_timeout=self.connect_timeout_s,
            ),
            timeout=self.connect_timeout_s,
        )
        self._recv_task = asyncio.create_task(self._receive_loop())
        await asyncio.wait_for(
            self._session_ready.wait(),
            timeout=self.session_ready_timeout_s,
        )
        logger.info("Raon-SpeechChat session ready")

    async def _receive_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                if not isinstance(raw, (bytes, bytearray)) or len(raw) < 1:
                    continue
                kind = raw[0]
                payload = bytes(raw[1:])

                if kind == _MessageKind.READY:
                    self._session_ready.set()
                    continue

                if kind == _MessageKind.AUDIO:
                    if not payload:
                        continue
                    pcm_f32 = np.frombuffer(payload, dtype="<f4").astype(np.float32, copy=False)
                    if pcm_f32.size == 0:
                        continue
                    pcm_f32_16k = _resample_float32(
                        pcm_f32, self.output_sample_rate, self.sample_rate
                    )
                    pcm_i16 = _float32_to_pcm_int16(pcm_f32_16k)
                    if len(pcm_i16) == 0:
                        continue
                    duration_ms = int(len(pcm_i16) / self.sample_rate * 1000)
                    self._pending_output.append(
                        AudioChunk(
                            pcm=pcm_i16,
                            sample_rate=self.sample_rate,
                            t_ms=self._output_t_ms,
                        )
                    )
                    self._output_t_ms += max(duration_ms, self.chunk_ms)
                    continue

                if kind == _MessageKind.TEXT:
                    text = payload.decode("utf-8", errors="replace")
                    if text:
                        self._text_fragments.append(text)
                    continue

                if kind == _MessageKind.ERROR:
                    message = payload.decode("utf-8", errors="replace")
                    raise RuntimeError(f"Raon-SpeechChat error: {message}")

                if kind == _MessageKind.CLOSE:
                    break

                if kind == _MessageKind.PING:
                    # Must reply or gateway closes after ping_interval+ping_timeout (~45s).
                    try:
                        await self._ws.send(_encode_pong_frame())
                    except Exception as exc:
                        logger.warning("Raon PONG send failed: %s", exc)
                    continue

                if kind == _MessageKind.PONG:
                    continue

                logger.debug("Raon %s frame (%d bytes)", kind, len(payload))
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            if not self._closed:
                logger.exception("Raon-SpeechChat receive loop error: %s", exc)
                self._fatal_error = exc  # drain_output raises: the trial fails, never "silent"
                self._session_ready.set()
        else:
            if not self._closed:  # the server ended the session before the trial did
                self._fatal_error = RuntimeError("server closed the session")
                self._session_ready.set()

    async def send_input(self, chunk: AudioChunk) -> None:
        if self._ws is None:
            raise RuntimeError("Raon-SpeechChat session not started")
        await self._session_ready.wait()

        pcm_f32_16k = _pcm_int16_to_float32(chunk.pcm)
        if len(pcm_f32_16k) == 0:
            return
        pcm_f32_24k = _resample_float32(
            pcm_f32_16k, chunk.sample_rate, self.output_sample_rate
        )
        self._input_buffer = np.concatenate([self._input_buffer, pcm_f32_24k])

        while len(self._input_buffer) >= self._server_frame_samples:
            frame = self._input_buffer[: self._server_frame_samples]
            self._input_buffer = self._input_buffer[self._server_frame_samples :]
            await self._ws.send(_encode_audio_frame(frame))

    async def drain_output(self) -> list[AudioChunk]:
        await asyncio.sleep(0)
        if getattr(self, "_fatal_error", None) is not None:
            raise RuntimeError(f"model server failed mid-session: {self._fatal_error}")
        chunks = list(self._pending_output)
        self._pending_output.clear()
        return chunks

    async def inject_instruct(self, text: str, t_ms: int = 0) -> None:
        logger.debug(
            "Raon-SpeechChat inject_instruct (not supported over WS): %s @ %sms",
            text,
            t_ms,
        )

    def get_agent_transcript(self) -> str:
        return "".join(self._text_fragments)

    async def end_session(self) -> None:
        self._closed = True
        if self._ws is not None:
            try:
                await self._ws.send(bytes([_MessageKind.CLOSE]))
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
