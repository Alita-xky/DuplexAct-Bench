"""Generic adapter for any server that speaks the OpenAI Realtime WebSocket protocol.

Release addition, derived from ``gpt_realtime.py`` (which follows the OpenAI Realtime guide).
Everything that differs between vendors is configuration (``model:`` section of the yaml, see
configs/examples/openai_realtime_compat.example.yaml):

  url, model, model_in_query       endpoint; ``?model=`` is appended when model_in_query is true
  api_key_env / auth_style         "bearer" (Authorization: Bearer KEY), "header" (auth_header: KEY),
                                   "query" (?auth_query_param=KEY) or "none"; extra_headers
  session_schema                   "ga"   -> OpenAI GA session (type=realtime, audio.input.format ...)
                                   "beta" -> beta-style session (modalities, input_audio_format ...)
                                             as used by Qwen-Omni Realtime / older OpenAI servers
  input_sample_rate / output_sample_rate, input_audio_format / output_audio_format (16-bit PCM only)
  turn_detection                   dict sent as is, or null to switch server turn detection off
  voice, instructions, session_extra (deep-merged into the session object)
  supports_truncate                send conversation.item.truncate on barge-in
  barge_in_event_types             server events that mean "user started talking"; [] = full duplex
                                   model that decides itself whether to stop (nothing is cut)

Playback follows the shared model in adapters/realtime_playback.py exactly like gpt_realtime.py:
on a barge-in event the recorder drops agent audio that had not been played yet, and this adapter
clears its buffer, drops late audio of the cut item and (optionally) sends
conversation.item.truncate with the played length.

Differences from gpt_realtime.py (intentional, for outside models): a lost connection or a server
"error" event makes drain_output()/send_input() raise, so the trial fails instead of being recorded
as silence; no ``session.close`` event is sent unless ``close_event`` is configured.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import copy
import json
import logging
import os
from collections import deque
from typing import Any, Iterable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import numpy as np
import websockets

from fd_benchmark.adapters.realtime_playback import RealtimePlaybackMixin
from fd_benchmark.types import AudioChunk

logger = logging.getLogger(__name__)

# Paper wording of the generic instruction used when a trial has no Pre-session profile.
PAPER_GENERIC_INSTRUCTION = (
    "You are a helpful voice assistant. "
    "Respond naturally and concisely to the user's speech."
)
DEFAULT_TURN_DETECTION = {"type": "server_vad", "threshold": 0.5, "silence_duration_ms": 500}
_STD_AUDIO_DELTA = "response.output_audio.delta"  # the type realtime_playback tracks per item
_USE_DEFAULT = "default"
_PCM_NAMES = {"audio/pcm", "pcm", "pcm16", "pcm_s16le", "s16le"}


def _resample_int16(pcm: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Same linear resampler as gpt_realtime.py."""
    if src_sr == dst_sr or len(pcm) == 0:
        return pcm.astype(np.int16, copy=False)
    samples = pcm.astype(np.float32)
    old_x = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
    new_len = max(1, int(round(len(samples) * dst_sr / src_sr)))
    new_x = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
    out = np.interp(new_x, old_x, samples)
    return np.clip(out, -32768, 32767).astype(np.int16)


def _deep_merge(base: dict, extra: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class OpenAIRealtimeCompatAdapter(RealtimePlaybackMixin):
    name = "openai_realtime_compat"

    def __init__(
        self,
        *,
        url: str,
        model: str | None = None,
        model_in_query: bool = True,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        auth_style: str = "bearer",
        auth_header: str = "Authorization",
        auth_query_param: str = "api_key",
        extra_headers: dict[str, str] | None = None,
        session_schema: str = "ga",
        input_sample_rate: int = 24000,
        output_sample_rate: int = 24000,
        input_audio_format: str | None = None,
        output_audio_format: str | None = None,
        turn_detection: Any = _USE_DEFAULT,
        voice: str | None = None,
        instructions: str = PAPER_GENERIC_INSTRUCTION,
        session_extra: dict | None = None,
        supports_truncate: bool = True,
        barge_in_event_types: Iterable[str] = ("input_audio_buffer.speech_started",),
        audio_delta_types: Iterable[str] = ("response.output_audio.delta", "response.audio.delta"),
        transcript_delta_types: Iterable[str] = (
            "response.text.delta",
            "response.output_text.delta",
            "response.audio_transcript.delta",
            "response.output_audio_transcript.delta",
        ),
        transcript_done_types: Iterable[str] = (
            "response.output_text.done",
            "response.audio_transcript.done",
            "response.output_audio_transcript.done",
        ),
        wait_for_session_created: bool = True,
        ready_event: str | None = "session.updated",
        close_event: str | None = None,
        ignore_error_codes: Iterable[str] = (),
        connect_timeout_s: float = 60.0,
        session_timeout_s: float = 60.0,
        ping_interval_s: float | None = 20.0,
        adapter_name: str | None = None,
        sample_rate: int = 16000,
        chunk_ms: int = 80,
    ) -> None:
        if session_schema not in {"ga", "beta"}:
            raise ValueError("session_schema must be 'ga' or 'beta'")
        if auth_style not in {"bearer", "header", "query", "none"}:
            raise ValueError("auth_style must be 'bearer', 'header', 'query' or 'none'")
        for fmt in (input_audio_format, output_audio_format):
            if fmt is not None and str(fmt).lower() not in _PCM_NAMES:
                raise ValueError(f"only 16-bit PCM audio is supported (got format {fmt!r})")
        self.url = url
        self.model = model
        self.model_in_query = bool(model_in_query)
        self.api_key = (api_key or os.environ.get(api_key_env, "")).strip()
        self.api_key_env = api_key_env
        self.auth_style = auth_style
        self.auth_header = auth_header
        self.auth_query_param = auth_query_param
        self.extra_headers = dict(extra_headers or {})
        self.session_schema = session_schema
        self.sample_rate = int(sample_rate)
        self.chunk_ms = int(chunk_ms)
        self.input_sample_rate = int(input_sample_rate)
        self.output_sample_rate = int(output_sample_rate)
        self.input_audio_format = input_audio_format
        self.output_audio_format = output_audio_format
        self.turn_detection = (
            copy.deepcopy(DEFAULT_TURN_DETECTION) if turn_detection == _USE_DEFAULT else turn_detection
        )
        self.voice = voice
        self.default_system_prompt = instructions
        self.session_extra = dict(session_extra or {})
        # realtime_playback reads these two (instance attributes override its class defaults)
        self._supports_truncate = bool(supports_truncate)
        self._barge_in_event_types = frozenset(barge_in_event_types or ())
        self.audio_delta_types = frozenset(audio_delta_types)
        self.transcript_delta_types = frozenset(transcript_delta_types)
        self.transcript_done_types = frozenset(transcript_done_types)
        self.wait_for_session_created = bool(wait_for_session_created)
        self.ready_event = ready_event or None
        self.close_event = close_event or None
        self.ignore_error_codes = frozenset(ignore_error_codes or ())
        self.connect_timeout_s = float(connect_timeout_s)
        self.session_timeout_s = float(session_timeout_s)
        self.ping_interval_s = ping_interval_s
        if adapter_name:
            self.name = adapter_name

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

    # ------------------------------------------------------------------ connection
    @property
    def ws_url(self) -> str:
        parts = urlsplit(self.url)
        query = parse_qsl(parts.query, keep_blank_values=True)
        if self.model and self.model_in_query:
            query.append(("model", self.model))
        if self.auth_style == "query" and self.api_key:
            query.append((self.auth_query_param, self.api_key))
        return urlunsplit(parts._replace(query=urlencode(query)))

    def _headers(self) -> dict[str, str]:
        headers = dict(self.extra_headers)
        if self.auth_style == "bearer":
            headers["Authorization"] = f"Bearer {self.api_key}"
        elif self.auth_style == "header":
            headers[self.auth_header] = self.api_key
        return headers

    def _require_api_key(self) -> None:
        if self.auth_style != "none" and not self.api_key:
            raise RuntimeError(
                f"{self.name}: API key missing; export ${self.api_key_env} "
                "(or set auth_style: none for an endpoint without authentication)"
            )

    def build_session(self) -> dict:
        """The ``session`` object sent with ``session.update``."""
        instructions = (self._profile or "").strip() or self.default_system_prompt
        if self.session_schema == "ga":
            session: dict = {
                "type": "realtime",
                "output_modalities": ["audio"],
                "instructions": instructions,
                "audio": {
                    "input": {
                        "format": {"type": self.input_audio_format or "audio/pcm",
                                   "rate": self.input_sample_rate},
                        "turn_detection": copy.deepcopy(self.turn_detection),
                    },
                    "output": {
                        "format": {"type": self.output_audio_format or "audio/pcm",
                                   "rate": self.output_sample_rate},
                    },
                },
            }
            if self.model:
                session["model"] = self.model
            if self.voice:
                session["audio"]["output"]["voice"] = self.voice
        else:
            session = {
                "modalities": ["text", "audio"],
                "instructions": instructions,
                "input_audio_format": self.input_audio_format or "pcm16",
                "output_audio_format": self.output_audio_format or "pcm16",
                "turn_detection": copy.deepcopy(self.turn_detection),
            }
            if self.voice:
                session["voice"] = self.voice
        return _deep_merge(session, self.session_extra)

    async def start_session(self, profile: str | None = None) -> None:
        """Connect and configure. ``profile`` (Pre-session trials only) becomes the instructions;
        otherwise the paper's generic instruction is used. No other text is ever sent."""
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

        logger.info("Connecting to %s (%s)", self.name, self.url)
        self._ws = await asyncio.wait_for(
            websockets.connect(
                self.ws_url,
                additional_headers=self._headers() or None,
                max_size=32 * 1024 * 1024,
                open_timeout=self.connect_timeout_s,
                ping_interval=self.ping_interval_s,
                ping_timeout=self.ping_interval_s,
            ),
            timeout=self.connect_timeout_s,
        )
        self._recv_task = asyncio.create_task(self._receive_loop())
        if not self.wait_for_session_created:
            await self._send_session_update()
        await asyncio.wait_for(self._session_ready.wait(), timeout=self.session_timeout_s)
        if self._fatal_error is not None:
            raise RuntimeError(str(self._fatal_error)) from self._fatal_error

    async def _send_session_update(self) -> None:
        assert self._ws is not None
        await self._ws.send(json.dumps({"type": "session.update", "session": self.build_session()}))
        self._session_update_sent = True
        if self.ready_event is None:
            self._session_ready.set()

    # ------------------------------------------------------------------ receive
    async def _enqueue_audio_b64(self, audio_b64: str) -> None:
        pcm = np.frombuffer(base64.b64decode(audio_b64), dtype=np.int16)
        if len(pcm) == 0:
            return
        pcm_out = _resample_int16(pcm, self.output_sample_rate, self.sample_rate)
        duration_ms = int(len(pcm_out) / self.sample_rate * 1000)
        self._pending_output.append(
            AudioChunk(pcm=pcm_out.tobytes(), sample_rate=self.sample_rate, t_ms=self._output_t_ms)
        )
        self._output_t_ms += max(duration_ms, self.chunk_ms)

    def _fail(self, exc: BaseException) -> None:
        if self._fatal_error is None:
            self._fatal_error = exc
        self._session_ready.set()

    async def _receive_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                if isinstance(raw, bytes):
                    continue
                msg = json.loads(raw)
                msg_type = msg.get("type", "")
                filter_type = _STD_AUDIO_DELTA if msg_type in self.audio_delta_types else msg_type
                if self._playback_filter(msg, filter_type):
                    continue

                if msg_type == "session.created" and not self._session_update_sent:
                    if self.wait_for_session_created:
                        await self._send_session_update()
                elif self.ready_event and msg_type == self.ready_event:
                    self._session_ready.set()
                elif msg_type in self.transcript_delta_types:
                    delta = (msg.get("delta") or "").strip()
                    if delta:
                        self._text_fragments.append(delta)
                elif msg_type in self.transcript_done_types:
                    text = (msg.get("text") or msg.get("transcript") or "").strip()
                    if text:
                        self._text_fragments.append(text)
                elif msg_type in self.audio_delta_types:
                    audio_b64 = msg.get("delta")
                    if audio_b64:
                        await self._enqueue_audio_b64(audio_b64)
                elif msg_type == "error":
                    err = msg.get("error") or {}
                    code = err.get("code") if isinstance(err, dict) else None
                    if code and code in self.ignore_error_codes:
                        logger.warning("%s: ignored server error %s", self.name, err)
                        continue
                    self._fail(RuntimeError(f"{self.name} server error: {err}"))
                    return
        except asyncio.CancelledError:
            pass
        except Exception as exc:  # network error, bad JSON, ...
            if not self._closed:
                logger.error("%s receive loop error: %s", self.name, exc)
                self._fail(exc)
        else:
            if not self._closed:  # server closed the socket before the session ended
                self._fail(RuntimeError("server closed the connection"))

    def _raise_if_lost(self) -> None:
        if self._fatal_error is not None and not self._closed:
            raise RuntimeError(
                f"connection to the model server lost mid-session: {self._fatal_error}"
            )

    # ------------------------------------------------------------------ duplex API
    async def send_input(self, chunk: AudioChunk) -> None:
        """16 kHz PCM16, one 80 ms chunk at a time, at real time (the recorder paces it)."""
        if self._ws is None:
            raise RuntimeError(f"{self.name} session not started")
        self._raise_if_lost()
        await self._session_ready.wait()
        self._raise_if_lost()
        if not chunk.pcm:
            return
        pcm = np.frombuffer(chunk.pcm, dtype=np.int16)
        pcm_in = _resample_int16(pcm, self.sample_rate, self.input_sample_rate)
        await self._ws.send(json.dumps({
            "type": "input_audio_buffer.append",
            "audio": base64.b64encode(pcm_in.tobytes()).decode("ascii"),
        }))

    async def drain_output(self) -> list[AudioChunk]:
        """Audio received since the last call, at 16 kHz. Never padded or re-timed here."""
        await asyncio.sleep(0)
        self._raise_if_lost()
        chunks = list(self._pending_output)
        self._pending_output.clear()
        return chunks

    async def inject_instruct(self, text: str, t_ms: int = 0) -> None:
        # The recorder never calls this: In-session instructions are spoken in the user audio.
        raise NotImplementedError("text instructions are not sent during a trial")

    async def end_session(self) -> None:
        self._closed = True
        if self._ws is not None:
            if self.close_event:
                with contextlib.suppress(Exception):
                    await self._ws.send(json.dumps({"type": self.close_event}))
            if self._recv_task is not None:
                self._recv_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._recv_task
            with contextlib.suppress(Exception):
                await self._ws.close()
            self._ws = None
        self._pending_output.clear()

    async def force_disconnect(self) -> None:
        """Test hook for scripts/check_adapter.py: drop the connection mid-session."""
        if self._ws is not None:
            await self._ws.close()

    def get_agent_transcript(self) -> str:
        return "".join(self._text_fragments).strip()
