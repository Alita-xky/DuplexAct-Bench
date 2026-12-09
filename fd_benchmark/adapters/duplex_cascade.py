from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections import deque

import numpy as np
import websockets

from fd_benchmark.types import AudioChunk

logger = logging.getLogger(__name__)

SERVER_SAMPLE_RATE = 24000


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


class DuplexCascadeAdapter:
    """
    WebSocket client for DuplexCascade bridge server (third_party/DuplexCascade/server.py).

    Protocol:
    - ws://host:port/
    - input: binary float32 LE PCM @ 24 kHz
    - output: binary float32 LE PCM @ 24 kHz (+ JSON side messages ignored)
    - text control: "Reset" / "Done"
    """

    name = "duplex_cascade"

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8085,
        ws_path: str = "/",
        chunk_ms: int = 80,
        sample_rate: int = 16000,
        output_sample_rate: int = 24000,
        connect_timeout_s: float = 300.0,
        session_ready_timeout_s: float = 5.0,
    ) -> None:
        self.host = host
        self.port = port
        self.ws_path = ws_path
        self.chunk_ms = chunk_ms
        self.sample_rate = sample_rate
        self.output_sample_rate = output_sample_rate
        self.connect_timeout_s = connect_timeout_s
        self.session_ready_timeout_s = session_ready_timeout_s

        self._ws = None
        self._recv_task: asyncio.Task | None = None
        self._pending_output: deque[AudioChunk] = deque()
        self._session_ready = asyncio.Event()
        self._closed = False
        self._fatal_error: BaseException | None = None
        self._out_t_ms = 0
        self._input_buffer = np.zeros(0, dtype=np.float32)

    @property
    def ws_url(self) -> str:
        path = self.ws_path if self.ws_path.startswith("/") else f"/{self.ws_path}"
        return f"ws://{self.host}:{self.port}{path}"

    async def start_session(self, profile: str | None = None) -> None:
        if profile and profile.strip():
            logger.warning("DuplexCascade ignores profile_text at inference time")

        self._pending_output.clear()
        self._closed = False
        self._fatal_error: BaseException | None = None
        self._session_ready.clear()
        self._out_t_ms = 0
        self._input_buffer = np.zeros(0, dtype=np.float32)

        logger.info("Connecting to DuplexCascade at %s", self.ws_url)
        self._ws = await asyncio.wait_for(
            websockets.connect(self.ws_url, max_size=32 * 1024 * 1024),
            timeout=self.connect_timeout_s,
        )
        self._recv_task = asyncio.create_task(self._receive_loop())
        self._session_ready.set()
        logger.info("DuplexCascade session ready")

    async def _receive_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                if isinstance(raw, str):
                    continue
                if not raw:
                    continue
                pcm_f32_24k = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=False)
                if pcm_f32_24k.size == 0:
                    continue
                pcm_f32_16k = _resample_float32(
                    pcm_f32_24k, self.output_sample_rate, self.sample_rate
                )
                pcm_bytes = _float32_to_pcm_int16(pcm_f32_16k)
                duration_ms = int(len(pcm_f32_16k) / self.sample_rate * 1000)
                self._pending_output.append(
                    AudioChunk(
                        pcm=pcm_bytes,
                        sample_rate=self.sample_rate,
                        t_ms=self._out_t_ms,
                    )
                )
                self._out_t_ms += max(duration_ms, self.chunk_ms)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            if not self._closed:
                logger.exception("DuplexCascade receive loop error: %s", exc)
                self._fatal_error = exc  # drain_output raises: the trial fails, never "silent"
                self._session_ready.set()
        else:
            if not self._closed:  # the server ended the session before the trial did
                self._fatal_error = RuntimeError("server closed the session")
                self._session_ready.set()

    async def send_input(self, chunk: AudioChunk) -> None:
        if self._ws is None:
            raise RuntimeError("DuplexCascade session not started")
        await self._session_ready.wait()

        pcm_f32 = _pcm_int16_to_float32(chunk.pcm)
        pcm_f32_24k = _resample_float32(pcm_f32, chunk.sample_rate, self.output_sample_rate)
        self._input_buffer = np.concatenate([self._input_buffer, pcm_f32_24k])

        frame_samples = int(self.output_sample_rate * self.chunk_ms / 1000)
        while self._input_buffer.size >= frame_samples:
            frame = self._input_buffer[:frame_samples]
            self._input_buffer = self._input_buffer[frame_samples:]
            await self._ws.send(frame.astype("<f4", copy=False).tobytes())

    async def drain_output(self) -> list[AudioChunk]:
        await asyncio.sleep(0)
        if getattr(self, "_fatal_error", None) is not None:
            raise RuntimeError(f"model server failed mid-session: {self._fatal_error}")
        chunks = list(self._pending_output)
        self._pending_output.clear()
        return chunks

    async def inject_instruct(self, text: str, t_ms: int = 0) -> None:
        logger.debug("DuplexCascade inject_instruct not supported: %s @ %sms", text, t_ms)

    async def end_session(self) -> None:
        self._closed = True
        if self._ws is not None:
            try:
                await self._ws.send("Done")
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
