from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import os
import uuid
from collections import deque
from urllib.parse import urlencode

import numpy as np
import websockets

from fd_benchmark.adapters.realtime_playback import RealtimePlaybackMixin
from fd_benchmark.types import AudioChunk

logger = logging.getLogger(__name__)

DEFAULT_WS_URL = "wss://grpc.nvcf.nvidia.com/v1/realtime"
DEFAULT_TOKEN_URL = "https://api.ngc.nvidia.com/v2/build/endpoints/nemotron-voicechat/token"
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


def _event_id() -> str:
    return str(uuid.uuid4())


class NemotronVoiceChatAdapter(RealtimePlaybackMixin):
    # Full-duplex model: it keeps generating while the user talks and decides itself whether
    # to stop; speech_started only marks the first ASR token (NeMo voicechat api-reference),
    # so it is not a barge-in, and there is no truncate event.
    _supports_truncate = False
    _barge_in_event_types = frozenset()
    """
    NVIDIA Nemotron 3 VoiceChat Realtime WebSocket client.

    Hosted playground uses:
    - GET  api.ngc.nvidia.com/v2/build/endpoints/nemotron-voicechat/token
    - WSS  grpc.nvcf.nvidia.com/v1/realtime
    with subprotocol auth: function-id.<uuid> + authorization.<token>.

    This is NOT exposed on integrate.api.nvidia.com/v1/chat/completions.
    """

    name = "nemotron_voicechat"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        api_key_env: str = "NVIDIA_API_KEY",
        access_token: str | None = None,
        access_token_env: str = "NVIDIA_VOICECHAT_ACCESS_TOKEN",
        captcha_token: str | None = None,
        captcha_token_env: str = "NVIDIA_VOICECHAT_CAPTCHA_TOKEN",
        function_id: str | None = None,
        ws_url: str = DEFAULT_WS_URL,
        token_url: str = DEFAULT_TOKEN_URL,
        chunk_ms: int = 80,
        sample_rate: int = 16000,
        output_sample_rate: int = 24000,
        connect_timeout_s: float = 60.0,
        session_timeout_s: float = 60.0,
        default_system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.api_key = (api_key or os.environ.get(api_key_env, "")).strip()
        self.api_key_env = api_key_env
        self.access_token = (access_token or os.environ.get(access_token_env, "")).strip()
        self.access_token_env = access_token_env
        self.captcha_token = (captcha_token or os.environ.get(captcha_token_env, "")).strip()
        self.captcha_token_env = captcha_token_env
        self.function_id = (function_id or os.environ.get("NVIDIA_VOICECHAT_FUNCTION_ID", "")).strip()
        self.ws_url = ws_url.rstrip("/")
        self.token_url = token_url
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
        self._session_update_sent = False
        self._closed = False
        self._profile: str | None = None
        self._text_fragments: list[str] = []
        self._transcript_mode: str | None = None

    def _require_credentials(self) -> None:
        if not self.api_key and not self.access_token:
            raise RuntimeError(
                f"Nemotron VoiceChat requires ${self.api_key_env} or "
                f"${self.access_token_env}."
            )
        if not self.function_id:
            raise RuntimeError(
                "Nemotron VoiceChat requires function_id in config or "
                "$NVIDIA_VOICECHAT_FUNCTION_ID (copy from build.nvidia.com devtools)."
            )

    async def _fetch_access_token(self) -> str:
        if self.access_token:
            return self.access_token

        if self.api_key and not self.captcha_token:
            # Hosted playground accepts the nvapi key directly as the
            # authorization subprotocol when captcha token exchange is unavailable.
            return self.api_key

        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.captcha_token:
            headers["Nv-Captcha-Token"] = self.captcha_token

        def _get_token() -> dict:
            import urllib.request

            req = urllib.request.Request(self.token_url, headers=headers, method="GET")
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))

        try:
            payload = await asyncio.to_thread(_get_token)
        except Exception as exc:
            raise RuntimeError(
                "Failed to fetch Nemotron VoiceChat access token. "
                "The hosted token endpoint requires Nv-Captcha-Token; "
                f"set ${self.captcha_token_env} or ${self.access_token_env}. "
                f"Original error: {exc}"
            ) from exc

        token = str(payload.get("accessToken", "")).strip()
        if not token:
            raise RuntimeError(
                f"Nemotron VoiceChat token endpoint returned no accessToken: {payload}"
            )
        if not self.function_id:
            fn_id = str(payload.get("functionId", "")).strip()
            if fn_id:
                self.function_id = fn_id
        return token

    async def start_session(self, profile: str | None = None) -> None:
        self._reset_playback_state()
        self._require_credentials()
        self._profile = profile
        self._pending_output.clear()
        self._output_t_ms = 0
        self._closed = False
        self._text_fragments = []
        self._transcript_mode = None
        self._session_ready.clear()
        self._fatal_error = None
        self._session_update_sent = False

        access_token = await self._fetch_access_token()
        subprotocols = [
            f"function-id.{self.function_id}",
            f"authorization.{access_token}",
        ]
        logger.info("Connecting to Nemotron VoiceChat Realtime: %s", self.ws_url)
        self._ws = await asyncio.wait_for(
            websockets.connect(
                self.ws_url,
                subprotocols=subprotocols,
                max_size=32 * 1024 * 1024,
                open_timeout=self.connect_timeout_s,
            ),
            timeout=self.connect_timeout_s,
        )
        self._recv_task = asyncio.create_task(self._receive_loop())
        await asyncio.wait_for(self._session_ready.wait(), timeout=self.session_timeout_s)
        logger.info("Nemotron VoiceChat session ready")

    async def _send_session_update(self) -> None:
        assert self._ws is not None
        instructions = (self._profile or "").strip() or self.default_system_prompt
        await self._ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "event_id": _event_id(),
                    "session": {
                        "audio": {
                            "input": {
                                "format": {
                                    "type": "audio/pcm",
                                    "rate": self.sample_rate,
                                }
                            },
                            "output": {
                                "format": {
                                    "type": "audio/pcm",
                                    "rate": self.output_sample_rate,
                                }
                            },
                        },
                        "instructions": instructions,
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

                elif msg_type in {"session.updated", "session.created"}:
                    self._session_ready.set()

                elif msg_type in {
                    "response.output_audio_transcript.delta",
                    "response.audio_transcript.delta",
                    "response.output_text.delta",
                    "response.text.delta",
                }:
                    # Prefer spoken-audio transcript events when available; ignore
                    # parallel text-channel deltas that would duplicate the stream.
                    is_audio_tx = "audio_transcript" in msg_type
                    if is_audio_tx:
                        self._transcript_mode = "audio"
                    elif getattr(self, "_transcript_mode", None) == "audio":
                        continue
                    else:
                        self._transcript_mode = "text"
                    piece = (
                        msg.get("delta")
                        or msg.get("text")
                        or msg.get("transcript")
                        or ""
                    )
                    piece = str(piece)
                    if piece:
                        self._text_fragments.append(piece)

                elif msg_type in {
                    "response.output_audio_transcript.done",
                    "response.audio_transcript.done",
                    "response.output_text.done",
                    "response.text.done",
                }:
                    is_audio_tx = "audio_transcript" in msg_type
                    if is_audio_tx:
                        self._transcript_mode = "audio"
                    elif getattr(self, "_transcript_mode", None) == "audio":
                        continue
                    text = str(msg.get("text") or msg.get("transcript") or "").strip()
                    if text:
                        # Finalized blob replaces incremental fragments.
                        self._text_fragments = [text]

                elif msg_type in {"response.output_audio.delta", "response.audio.delta"}:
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
                    raise RuntimeError(f"Nemotron VoiceChat error: {msg.get('error')}")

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
                logger.exception("Nemotron VoiceChat receive loop error: %s", exc)
                raise

    async def send_input(self, chunk: AudioChunk) -> None:
        if self._ws is None:
            raise RuntimeError("Nemotron VoiceChat session not started")
        await self._session_ready.wait()
        if not chunk.pcm:
            return
        await self._ws.send(
            json.dumps(
                {
                    "type": "input_audio_buffer.append",
                    "event_id": _event_id(),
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
            raise RuntimeError("Nemotron VoiceChat session not started")
        await self._session_ready.wait()
        instructions = text.strip()
        if not instructions:
            return
        await self._ws.send(
            json.dumps(
                {
                    "type": "session.update",
                    "event_id": _event_id(),
                    "session": {"instructions": instructions},
                }
            )
        )
        logger.debug("Nemotron VoiceChat inject_instruct @ %sms: %s", t_ms, text[:80])

    async def end_session(self) -> None:
        self._closed = True
        if self._ws is not None:
            try:
                await self._ws.send(
                    json.dumps({"type": "session.close", "event_id": _event_id()})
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

    def get_agent_transcript(self) -> str:
        return "".join(self._text_fragments).strip()
