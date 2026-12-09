from __future__ import annotations

import asyncio
import logging
from collections import deque

import numpy as np

from fd_benchmark.adapters.moshi_protocol import (
    MOSHI_SAMPLE_RATE,
    MSG_AUDIO,
    MSG_HANDSHAKE,
    MSG_TEXT,
    OpusCodec,
    moshi_float32_to_pcm_int16,
    pack_audio_message,
    pack_control_message,
    parse_wire_message,
    pcm_int16_to_moshi_float32,
)
from fd_benchmark.types import AudioChunk

logger = logging.getLogger(__name__)


class MoshiAdapter:
    """
    WebSocket client for Moshi / FD-Bench server.

    Implements DuplexModelAdapter: input_channel via send_input(), output via drain_output().
    """

    name = "moshi"

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8998,
        ws_path: str = "/api/chat",
        chunk_ms: int = 80,
        sample_rate: int = 16000,
        use_opus: bool = True,
        mock_protocol: bool = False,
        connect_timeout_s: float = 30.0,
    ) -> None:
        self.host = host
        self.port = port
        self.ws_path = ws_path if ws_path.startswith("/") else f"/{ws_path}"
        self.chunk_ms = chunk_ms
        self.sample_rate = sample_rate
        self.use_opus = use_opus and not mock_protocol
        self.mock_protocol = mock_protocol
        self.connect_timeout_s = connect_timeout_s

        self._ws = None
        self._recv_task: asyncio.Task | None = None
        self._pending_output: deque[AudioChunk] = deque()
        self._output_t_ms = 0
        self._opus: OpusCodec | None = None
        self._input_buffer = np.zeros(0, dtype=np.float32)
        self._moshi_frame_samples = int(MOSHI_SAMPLE_RATE * chunk_ms / 1000)
        self._profile: str | None = None
        self._closed = False
        self._fatal_error: Exception | None = None
        self._handshake_seen = False
        self._text_fragments: list[str] = []

    @property
    def ws_url(self) -> str:
        return f"ws://{self.host}:{self.port}{self.ws_path}"

    async def start_session(self, profile: str | None = None) -> None:
        import websockets

        self._profile = profile
        self._pending_output.clear()
        self._output_t_ms = 0
        self._input_buffer = np.zeros(0, dtype=np.float32)
        self._closed = False
        self._fatal_error: Exception | None = None
        self._handshake_seen = False
        self._text_fragments = []
        if self.use_opus:
            self._opus = OpusCodec()

        logger.info("Connecting to Moshi server at %s", self.ws_url)
        self._ws = await asyncio.wait_for(
            websockets.connect(self.ws_url, max_size=10 * 1024 * 1024),
            timeout=self.connect_timeout_s,
        )
        self._recv_task = asyncio.create_task(self._receive_loop())
        await self._wait_handshake(timeout_s=5.0)
        if profile and profile.strip():
            await self._send_profile(profile.strip())

    async def _send_profile(self, profile: str) -> None:
        assert self._ws is not None
        wire = pack_control_message({"type": "profile", "text": profile})
        await self._ws.send(wire)
        logger.info("Sent profile control message (%d chars)", len(profile))

    async def _wait_handshake(self, timeout_s: float = 5.0) -> None:
        deadline = asyncio.get_event_loop().time() + timeout_s
        while asyncio.get_event_loop().time() < deadline:
            if self._handshake_seen:
                return
            await asyncio.sleep(0.05)
        raise TimeoutError("Moshi server handshake (0x00) not received")

    async def _receive_loop(self) -> None:
        assert self._ws is not None
        try:
            async for message in self._ws:
                if isinstance(message, str):
                    continue
                msg_type, payload = parse_wire_message(message)
                if msg_type == MSG_HANDSHAKE:
                    self._handshake_seen = True
                    continue
                if msg_type == MSG_TEXT:
                    try:
                        piece = payload.decode("utf-8", errors="replace").strip()
                        if piece:
                            self._text_fragments.append(piece)
                    except Exception:
                        pass
                    continue
                if msg_type == MSG_AUDIO:
                    await self._handle_audio_payload(payload)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            if not self._closed:
                logger.error("Moshi receive loop error: %s", exc)
                self._fatal_error = exc  # fail the trial so it is retried
        else:
            if not self._closed:  # server closed the socket before the session ended
                self._fatal_error = RuntimeError("server closed the connection")

    async def _handle_audio_payload(self, payload: bytes) -> None:
        if self.mock_protocol:
            audio = np.frombuffer(payload, dtype="<f4").copy() if len(payload) >= 4 else np.zeros(0)
        elif self._opus is not None:
            audio = self._opus.decode_chunk(payload)
        else:
            return
        if len(audio) == 0:
            return
        pcm = moshi_float32_to_pcm_int16(audio, self.sample_rate)
        self._pending_output.append(
            AudioChunk(pcm=pcm, sample_rate=self.sample_rate, t_ms=self._output_t_ms)
        )
        self._output_t_ms += self.chunk_ms

    async def send_input(self, chunk: AudioChunk) -> None:
        if self._ws is None:
            raise RuntimeError("Moshi session not started")
        audio_f32 = pcm_int16_to_moshi_float32(chunk.pcm, chunk.sample_rate)
        self._input_buffer = np.concatenate([self._input_buffer, audio_f32])

        while len(self._input_buffer) >= self._moshi_frame_samples:
            frame = self._input_buffer[: self._moshi_frame_samples]
            self._input_buffer = self._input_buffer[self._moshi_frame_samples :]
            await self._send_moshi_frame(frame)

    async def _send_moshi_frame(self, frame: np.ndarray) -> None:
        assert self._ws is not None
        if self.mock_protocol:
            wire = bytes([MSG_AUDIO]) + frame.astype("<f4").tobytes()
        elif self._opus is not None:
            opus_bytes = self._opus.encode_chunk(frame)
            if not opus_bytes:
                return
            wire = pack_audio_message(opus_bytes)
        else:
            return
        await self._ws.send(wire)

    async def drain_output(self) -> list[AudioChunk]:
        await asyncio.sleep(0)
        if self._fatal_error is not None:
            raise RuntimeError(f"connection to the model server lost mid-session: {self._fatal_error}")
        chunks = list(self._pending_output)
        self._pending_output.clear()
        return chunks

    def get_agent_transcript(self) -> str:
        """Moshi inner-monologue text fragments (MSG_TEXT), if any."""
        return "".join(self._text_fragments).strip()

    async def inject_instruct(self, text: str, t_ms: int = 0) -> None:
        logger.debug("Moshi inject_instruct (not supported by server): %s @ %sms", text, t_ms)

    async def end_session(self) -> None:
        self._closed = True
        if self._recv_task is not None:
            self._recv_task.cancel()
            try:
                await self._recv_task
            except asyncio.CancelledError:
                pass
            self._recv_task = None
        if self._ws is not None:
            await self._ws.close()
            self._ws = None
        self._handshake_seen = False
        self._pending_output.clear()
