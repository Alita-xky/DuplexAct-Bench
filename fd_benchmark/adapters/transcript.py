"""Agent transcript assembled from streaming realtime events.

Deltas are kept verbatim (stripping them glues English words together); a ``*.done``
event carries the full text of one item and replaces that item's deltas (so it is not
appended a second time); items are joined with a space. When the server sends both an
audio-transcript channel and a text channel, the audio transcript is used.
"""
from __future__ import annotations

import re


class TranscriptAssembler:
    def __init__(self) -> None:
        self._items: dict[tuple[str, str], str] = {}
        self._order: list[tuple[str, str]] = []

    @staticmethod
    def channel_of(msg_type: str) -> str:
        return "audio" if "audio_transcript" in msg_type else "text"

    @staticmethod
    def _item(msg: dict) -> str:
        return str(msg.get("item_id") or msg.get("response_id") or "_")

    def _slot(self, key: tuple[str, str]) -> None:
        if key not in self._items:
            self._items[key] = ""
            self._order.append(key)

    def delta(self, msg: dict, msg_type: str) -> None:
        piece = msg.get("delta") or msg.get("text") or msg.get("transcript") or ""
        if piece:
            key = (self.channel_of(msg_type), self._item(msg))
            self._slot(key)
            self._items[key] += str(piece)

    def done(self, msg: dict, msg_type: str) -> None:
        text = msg.get("text") or msg.get("transcript") or ""
        if text:
            key = (self.channel_of(msg_type), self._item(msg))
            self._slot(key)
            self._items[key] = str(text)

    def text(self) -> str:
        use = "audio" if any(k[0] == "audio" for k in self._order) else "text"
        parts = [self._items[k].strip() for k in self._order if k[0] == use]
        return re.sub(r"\s+", " ", " ".join(p for p in parts if p)).strip()
