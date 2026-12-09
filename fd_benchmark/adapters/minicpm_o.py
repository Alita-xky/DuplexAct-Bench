from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
from collections import deque
from urllib.parse import urlencode

import numpy as np
import websockets

from fd_benchmark.types import AudioChunk

logger = logging.getLogger(__name__)

INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful voice assistant. "
    "Respond naturally and concisely to the user's speech."
)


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


def _b64_float32(samples: np.ndarray) -> str:
    return base64.b64encode(
        samples.astype("<f4", copy=False).tobytes()
    ).decode("ascii")


def _decode_audio_b64(audio_b64: str) -> np.ndarray:
    raw = base64.b64decode(audio_b64)
    return np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=False)


class MiniCPMOAdapter:
    """
    WebSocket client for MiniCPM-o 4.5 Gateway audio full-duplex API.

    Protocol: ws://host:port/v1/realtime?mode=audio
    - Input: 16 kHz mono float32 PCM (base64) via input.append
    - Output: 24 kHz mono float32 PCM (base64) via response.output.delta kind=audio
    """

    name = "minicpm_o"

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8006,
        chunk_ms: int = 80,
        sample_rate: int = 16000,
        output_sample_rate: int = 24000,
        use_ssl: bool = False,
        connect_timeout_s: float = 120.0,
        session_timeout_s: float = 90.0,
        default_system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.host = host
        self.port = port
        self.chunk_ms = chunk_ms
        self.sample_rate = sample_rate
        self.output_sample_rate = output_sample_rate
        self.use_ssl = use_ssl
        self.connect_timeout_s = connect_timeout_s
        self.session_timeout_s = session_timeout_s
        self.default_system_prompt = default_system_prompt

        self._ws = None
        self._recv_task: asyncio.Task | None = None
        self._pending_output: deque[AudioChunk] = deque()
        self._output_t_ms = 0
        self._input_buffer = np.zeros(0, dtype=np.float32)
        self._frame_samples = max(
            1, int(self.sample_rate * self.chunk_ms / 1000)
        )
        self._session_ready = asyncio.Event()
        self._closed = False
        self._fatal_error: BaseException | None = None
        self._profile: str | None = None
        self._text_fragments: list[str] = []

    @property
    def ws_url(self) -> str:
        scheme = "wss" if self.use_ssl else "ws"
        query = urlencode({"mode": "audio"})
        return f"{scheme}://{self.host}:{self.port}/v1/realtime?{query}"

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
            import ssl

            ssl_ctx = ssl.create_default_context()
            ssl_ctx.check_hostname = False
            ssl_ctx.verify_mode = ssl.CERT_NONE

        logger.info("Connecting to MiniCPM-o at %s", self.ws_url)
        self._ws = await asyncio.wait_for(
            websockets.connect(
                self.ws_url,
                ssl=ssl_ctx,
                max_size=32 * 1024 * 1024,
                open_timeout=self.connect_timeout_s,
            ),
            timeout=self.connect_timeout_s,
        )
        self._recv_task = asyncio.create_task(self._receive_loop())
        await asyncio.wait_for(
            self._session_ready.wait(),
            timeout=self.session_timeout_s,
        )
        logger.info("MiniCPM-o audio duplex session ready")

    async def _receive_loop(self) -> None:
        assert self._ws is not None
        system_prompt = (self._profile or "").strip() or self.default_system_prompt
        session_init_sent = False
        try:
            async for raw in self._ws:
                if isinstance(raw, bytes):
                    continue
                msg = json.loads(raw)
                msg_type = msg.get("type", "")

                if msg_type in ("session.queue_done", "queue_done") and not session_init_sent:
                    await self._ws.send(
                        json.dumps(
                            {
                                "type": "session.init",
                                "payload": {"system_prompt": system_prompt},
                            }
                        )
                    )
                    session_init_sent = True
                    logger.debug("MiniCPM-o session.init sent")
                    continue

                if msg_type == "session.created":
                    self._session_ready.set()
                    continue

                if msg_type == "response.output.delta" and msg.get("kind") == "text":
                    text = (msg.get("text") or "").strip()
                    if text:
                        self._text_fragments.append(text)
                    continue

                if msg_type == "response.output.delta" and msg.get("kind") == "audio":
                    audio_b64 = msg.get("audio")
                    if not audio_b64:
                        continue
                    pcm_f32_24k = _decode_audio_b64(audio_b64)
                    pcm_f32_16k = _resample_float32(
                        pcm_f32_24k, OUTPUT_SAMPLE_RATE, self.sample_rate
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

                if msg_type == "error":
                    raise RuntimeError(f"MiniCPM-o error: {msg}")

                if msg_type == "session.closed":
                    break
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            if not self._closed:
                logger.exception("MiniCPM-o receive loop error: %s", exc)
                self._fatal_error = exc  # drain_output raises: the trial fails, never "silent"
                self._session_ready.set()
        else:
            if not self._closed:  # the server ended the session before the trial did
                self._fatal_error = RuntimeError("server closed the session")
                self._session_ready.set()

    async def send_input(self, chunk: AudioChunk) -> None:
        if self._ws is None:
            raise RuntimeError("MiniCPM-o session not started")
        await self._session_ready.wait()

        pcm_f32 = _pcm_int16_to_float32(chunk.pcm)
        if len(pcm_f32) == 0:
            return
        self._input_buffer = np.concatenate([self._input_buffer, pcm_f32])

        while len(self._input_buffer) >= self._frame_samples:
            frame = self._input_buffer[: self._frame_samples]
            self._input_buffer = self._input_buffer[self._frame_samples :]
            await self._ws.send(
                json.dumps(
                    {
                        "type": "input.append",
                        "input": {
                            "audio": _b64_float32(frame),
                            "force_listen": False,
                        },
                    }
                )
            )

    async def drain_output(self) -> list[AudioChunk]:
        await asyncio.sleep(0)
        if getattr(self, "_fatal_error", None) is not None:
            raise RuntimeError(f"model server failed mid-session: {self._fatal_error}")
        chunks = list(self._pending_output)
        self._pending_output.clear()
        return chunks

    async def inject_instruct(self, text: str, t_ms: int = 0) -> None:
        logger.debug(
            "MiniCPM-o inject_instruct (not supported in audio mode): %s @ %sms",
            text,
            t_ms,
        )

    def get_agent_transcript(self) -> str:
        return "".join(self._text_fragments).strip()

    async def end_session(self) -> None:
        self._closed = True
        if self._ws is not None:
            try:
                await self._ws.send(
                    json.dumps({"type": "session.close", "reason": "user_stop"})
                )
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
