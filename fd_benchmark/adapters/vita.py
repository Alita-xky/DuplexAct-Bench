from __future__ import annotations

import asyncio
import json
import logging
from collections import deque

import numpy as np

from fd_benchmark.adapters.realtime_playback import RealtimePlaybackMixin
from fd_benchmark.types import AudioChunk

logger = logging.getLogger(__name__)

# VITA server allows max_users=1 by default; serialize benchmark sessions.
_SESSION_LOCK = asyncio.Lock()


def _resample_pcm_int16(pcm: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(pcm) == 0:
        return pcm.astype(np.int16, copy=False)
    import torch
    import torchaudio

    wav = torch.from_numpy(pcm.astype(np.float32) / 32768.0).unsqueeze(0)
    wav = torchaudio.functional.resample(wav, src_sr, dst_sr)
    return (
        wav.squeeze(0).numpy() * 32767.0
    ).clip(-32768, 32767).astype(np.int16)


class VITAAdapter(RealtimePlaybackMixin):
    _supports_truncate = False  # server keeps its own state; only local playback stops

    """
    SocketIO client for VITA-1.5 real-time demo server.

    Protocol (web_demo/server.py):
    - connect (HTTPS with self-signed cert)
    - recording-started before streaming input
    - audio (JSON in): {"sample_rate": 16000, "audio": [byte,...]}
    - audio (bytes out): int16 PCM at 24 kHz
    - recording-stopped on session end
    - No prompt_text (system prompt is hardcoded in server)
    """

    name = "vita"

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8082,
        chunk_ms: int = 80,
        sample_rate: int = 16000,
        output_sample_rate: int = 24000,
        use_ssl: bool = True,
        ssl_verify: bool = False,
        connect_timeout_s: float = 120.0,
    ) -> None:
        self.host = host
        self.port = port
        self.chunk_ms = chunk_ms
        self.sample_rate = sample_rate
        self.output_sample_rate = output_sample_rate
        self.use_ssl = use_ssl
        self.ssl_verify = ssl_verify
        self.connect_timeout_s = connect_timeout_s

        self._sio = None
        self._connected = asyncio.Event()
        self._pending_output: deque[AudioChunk] = deque()
        self._output_t_ms = 0
        self._closed = False
        self._fatal_error: Exception | None = None
        self._session_lock_held = False
        self._post_disconnect_wait_s = 8.0
        self._connect_rejected = False
        self._connect_retry_attempts = 10
        self._connect_retry_delay_s = 5.0

    @property
    def server_url(self) -> str:
        scheme = "https" if self.use_ssl else "http"
        return f"{scheme}://{self.host}:{self.port}"

    def _make_client(self):
        import socketio

        return socketio.AsyncClient(
            reconnection=False,
            logger=False,
            engineio_logger=False,
            ssl_verify=self.ssl_verify,
        )

    async def start_session(self, profile: str | None = None) -> None:
        self._reset_playback_state()
        await _SESSION_LOCK.acquire()
        self._session_lock_held = True
        try:
            await self._start_session_locked(profile)
        except Exception:
            if getattr(self, "_session_lock_held", False):
                _SESSION_LOCK.release()
                self._session_lock_held = False
            raise

    async def _cleanup_client(self) -> None:
        if self._sio is None:
            return
        try:
            await self._sio.emit("recording-stopped")
        except Exception:
            pass
        try:
            await self._sio.disconnect()
        except Exception:
            pass
        self._sio = None
        await asyncio.sleep(self._post_disconnect_wait_s)

    async def _connect_once(self) -> None:
        self._connect_rejected = False
        self._connected = asyncio.Event()
        self._sio = self._make_client()

        @self._sio.event
        async def connect():
            logger.info("VITA connected")
            self._connected.set()

        @self._sio.event
        async def disconnect(*_args):
            # a disconnect before end_session fails the trial (retried by the batch
            # scripts) instead of leaving a silent recording that would score as Active Silence.
            if not self._closed:
                self._fatal_error = RuntimeError("server disconnected")

        @self._sio.on("audio")
        async def on_audio(data):
            if not data:
                return
            if isinstance(data, (bytes, bytearray)):
                raw = bytes(data)
            else:
                raw = bytes(data)
            pcm_out = np.frombuffer(raw, dtype=np.int16)
            if len(pcm_out) == 0:
                return
            pcm_16k = _resample_pcm_int16(
                pcm_out, self.output_sample_rate, self.sample_rate
            )
            duration_ms = int(len(pcm_16k) / self.sample_rate * 1000)
            self._pending_output.append(
                AudioChunk(
                    pcm=pcm_16k.tobytes(),
                    sample_rate=self.sample_rate,
                    t_ms=self._output_t_ms,
                )
            )
            self._output_t_ms += max(duration_ms, self.chunk_ms)

        @self._sio.on("stop_tts")
        async def on_stop_tts(_data=None):
            logger.debug("VITA stop_tts")
            self._note_stop_signal("stop_tts")

        @self._sio.on("too_many_users")
        async def on_too_many_users(_data=None):
            self._connect_rejected = True
            self._connected.set()

        logger.info("Connecting to VITA at %s", self.server_url)
        await asyncio.wait_for(
            self._sio.connect(
                self.server_url,
                wait_timeout=self.connect_timeout_s,
            ),
            timeout=self.connect_timeout_s,
        )
        await asyncio.wait_for(
            self._connected.wait(),
            timeout=self.connect_timeout_s,
        )
        if self._connect_rejected:
            try:
                await self._sio.disconnect()
            except Exception:
                pass
            self._sio = None
            raise RuntimeError(
                "VITA server rejected connection: too_many_users"
            )

        await self._sio.emit("recording-started")

    async def _start_session_locked(self, profile: str | None) -> None:
        if profile and profile.strip():
            logger.warning(
                "VITA ignores profile/prompt_text; server uses a fixed system prompt"
            )

        self._pending_output.clear()
        self._output_t_ms = 0
        self._closed = False
        self._fatal_error: Exception | None = None

        last_err: Exception | None = None
        for attempt in range(1, self._connect_retry_attempts + 1):
            try:
                await self._connect_once()
                return
            except RuntimeError as exc:
                last_err = exc
                if "too_many_users" not in str(exc):
                    raise
                logger.warning(
                    "VITA slot busy (attempt %s/%s), retrying in %.1fs",
                    attempt,
                    self._connect_retry_attempts,
                    self._connect_retry_delay_s,
                )
                await self._cleanup_client()
                if attempt < self._connect_retry_attempts:
                    await asyncio.sleep(self._connect_retry_delay_s)

        if last_err is not None:
            raise last_err
        raise RuntimeError("VITA failed to connect")

    async def send_input(self, chunk: AudioChunk) -> None:
        if self._sio is None:
            raise RuntimeError("VITA session not started")
        payload = json.dumps(
            {
                "sample_rate": chunk.sample_rate,
                "audio": list(chunk.pcm),
            }
        )
        await self._sio.emit("audio", payload)

    async def drain_output(self) -> list[AudioChunk]:
        await asyncio.sleep(0)
        if self._fatal_error is not None:
            raise RuntimeError(f"connection to the model server lost mid-session: {self._fatal_error}")
        chunks = list(self._pending_output)
        self._pending_output.clear()
        return chunks

    async def inject_instruct(self, text: str, t_ms: int = 0) -> None:
        logger.debug("VITA inject_instruct (not supported): %s @ %sms", text, t_ms)

    async def end_session(self) -> None:
        if not getattr(self, "_session_lock_held", False) and self._sio is None:
            return
        self._closed = True
        try:
            await self._cleanup_client()
            self._pending_output.clear()
            if getattr(self, "_session_lock_held", False):
                _SESSION_LOCK.release()
                self._session_lock_held = False
        finally:
            self._sio = None
