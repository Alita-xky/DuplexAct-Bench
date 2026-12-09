"""Client-side playback model for streaming speech systems.

A real voice client plays the system's audio through a playback buffer. When the server
reports that the user started speaking (server VAD: ``input_audio_buffer.speech_started``;
Freeze-Omni: ``stop_tts``), the client stops playback: audio that has not been played yet
is discarded, and a realtime API is told how much of the current assistant item was heard
(``conversation.item.truncate``). Full-Duplex-Bench does the same for Gemini Live and
Freeze-Omni (playback queue cleared on interruption).

Division of work:
  * fd_benchmark.recording decides on the shared session clock what had already been
    played when the interruption was observed, drops the rest from the agent track and
    calls ``on_playback_interrupted(played_total_samples=...)``;
  * this mixin records the interruption events, tracks how much audio each assistant
    item delivered, clears not-yet-drained audio, drops late audio of cut items and sends
    the truncate event.
"""
from __future__ import annotations

import base64
import binascii
import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

_AUDIO_DELTA_TYPES = {"response.output_audio.delta", "response.audio.delta"}


class RealtimePlaybackMixin:
    """Mix into an adapter that has ``_pending_output`` (deque of AudioChunk),
    ``sample_rate`` (recorder rate) and, for realtime APIs, ``_ws`` + ``output_sample_rate``."""

    _supports_truncate = True  # realtime APIs; Freeze-Omni / Qwen / Nemotron set False
    # server events that mean "the user started talking and the response is interrupted"
    _barge_in_event_types = frozenset({"input_audio_buffer.speech_started"})

    def _reset_playback_state(self) -> None:
        self._barge_in_events: list[dict[str, Any]] = []
        self._item_order: list[str] = []
        self._item_ms: dict[str, float] = {}  # assistant audio delivered per item (ms)
        self._item_is_real: dict[str, bool] = {}
        self._cut_items: set[str] = set()
        self._synthetic_resp = 0
        self._truncate_seq = 0

    def _ensure_playback_state(self) -> None:
        if not hasattr(self, "_item_order"):
            self._reset_playback_state()

    # ---- events coming from the server -------------------------------------------------
    def _playback_filter(self, msg: dict, msg_type: str) -> bool:
        """Call for every server message. Returns True when the caller must skip it."""
        self._ensure_playback_state()
        if msg_type == "response.created":
            self._synthetic_resp += 1
            return False
        if msg_type in self._barge_in_event_types:
            self._barge_in_events.append(
                {"type": "speech_started", "audio_start_ms": msg.get("audio_start_ms")}
            )
            return False
        if msg_type in _AUDIO_DELTA_TYPES:
            key, real = self._item_key(msg)
            if key in self._cut_items:
                return True  # late audio of an interrupted item: never played
            delta = msg.get("delta") or ""
            try:
                n_bytes = len(base64.b64decode(delta)) if delta else 0
            except (binascii.Error, ValueError):
                n_bytes = 0
            src_sr = float(getattr(self, "output_sample_rate", None) or self.sample_rate)
            if key not in self._item_ms:
                self._item_order.append(key)
                self._item_ms[key] = 0.0
                self._item_is_real[key] = real
            self._item_ms[key] += (n_bytes // 2) / src_sr * 1000.0
            return False
        if msg_type == "error" and self._is_truncate_error(msg):
            logger.warning("%s: truncate not accepted by server: %s",
                           getattr(self, "name", "adapter"), msg.get("error"))
            return True  # not fatal: playback was already cut locally
        return False

    def _item_key(self, msg: dict) -> tuple[str, bool]:
        if msg.get("item_id"):
            return str(msg["item_id"]), True
        if msg.get("response_id"):
            return "resp:" + str(msg["response_id"]), False
        return f"resp#{self._synthetic_resp}", False

    @staticmethod
    def _is_truncate_error(msg: dict) -> bool:
        err = msg.get("error") or {}
        if not isinstance(err, dict):
            return "truncate" in str(err).lower()
        return str(err.get("event_id") or "").startswith("trunc_") or (
            "truncate" in str(err.get("message") or "").lower()
        )

    def _note_stop_signal(self, kind: str = "stop_tts") -> None:
        self._ensure_playback_state()
        self._barge_in_events.append({"type": kind})

    # ---- called by the recorder ---------------------------------------------------------
    def pop_barge_in_events(self) -> list[dict[str, Any]]:
        self._ensure_playback_state()
        ev, self._barge_in_events = self._barge_in_events, []
        return ev

    async def on_playback_interrupted(self, *, played_total_samples: int) -> dict[str, Any]:
        """Playback stopped after ``played_total_samples`` agent samples (recorder rate).

        Clears audio not yet drained, marks the item being played (and any later one) as
        cut so its remaining audio is dropped, and tells a realtime API how much of that
        item was heard."""
        self._ensure_playback_state()
        self._pending_output.clear()
        played_ms = played_total_samples / float(self.sample_rate) * 1000.0
        cum = 0.0
        target, end_ms = None, 0
        for key in self._item_order:
            n = self._item_ms[key]
            if cum + n > played_ms + 1e-6:
                if target is None:
                    target, end_ms = key, int(max(0.0, played_ms - cum))
                self._cut_items.add(key)
            cum += n
        if target is None and self._item_order:  # everything delivered was played
            target = self._item_order[-1]
            end_ms = int(self._item_ms[target])
            self._cut_items.add(target)
        # From now on an interrupted item counts only with the part that was played, so a
        # later interruption is located on the audio actually heard (the agent track keeps
        # only played audio); items after it were not heard at all.
        if target is not None:
            after = False
            for key in self._item_order:
                if key == target:
                    self._item_ms[key] = float(end_ms)
                    after = True
                elif after and key in self._cut_items:
                    self._item_ms[key] = 0.0
        sent = False
        ws = getattr(self, "_ws", None)
        if (self._supports_truncate and ws is not None and target is not None
                and self._item_is_real.get(target)):
            self._truncate_seq += 1
            try:
                await ws.send(json.dumps({
                    "type": "conversation.item.truncate",
                    "event_id": f"trunc_{self._truncate_seq}",
                    "item_id": target,
                    "content_index": 0,
                    "audio_end_ms": end_ms,
                }))
                sent = True
            except Exception as exc:  # connection problems are handled by the caller loop
                logger.warning("truncate send failed: %s", exc)
        return {"item": target, "audio_end_ms": end_ms, "truncate_sent": sent}
