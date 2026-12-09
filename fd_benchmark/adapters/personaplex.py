from __future__ import annotations

import asyncio
import logging
from urllib.parse import quote, urlencode

import numpy as np
import websockets

from fd_benchmark.adapters.moshi import MoshiAdapter
from fd_benchmark.adapters.moshi_protocol import OpusCodec

logger = logging.getLogger(__name__)

DEFAULT_TEXT_PROMPT = (
    "You are a wise and friendly teacher. "
    "Answer questions or provide advice in a clear and engaging way."
)


class PersonaPlexAdapter(MoshiAdapter):
    """
    WebSocket client for NVIDIA PersonaPlex server.

    PersonaPlex uses Moshi wire format but sets persona via URL query params
    (text_prompt, voice_prompt, seed) at connect time — not post-handshake profile.
    """

    name = "personaplex"

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8998,
        ws_path: str = "/api/chat",
        chunk_ms: int = 80,
        sample_rate: int = 16000,
        use_opus: bool = True,
        connect_timeout_s: float = 60.0,
        voice_prompt: str = "NATF2.pt",
        seed: int = 42424242,
        default_text_prompt: str = DEFAULT_TEXT_PROMPT,
    ) -> None:
        super().__init__(
            host=host,
            port=port,
            ws_path=ws_path,
            chunk_ms=chunk_ms,
            sample_rate=sample_rate,
            use_opus=use_opus,
            mock_protocol=False,
            connect_timeout_s=connect_timeout_s,
        )
        self.voice_prompt = voice_prompt
        self.seed = seed
        self.default_text_prompt = default_text_prompt

    def _build_ws_url(self, profile: str | None) -> str:
        text_prompt = (profile or "").strip() or self.default_text_prompt
        query = urlencode(
            {
                "text_prompt": text_prompt,
                "voice_prompt": self.voice_prompt,
                "seed": str(self.seed),
            },
            quote_via=quote,
        )
        path = self.ws_path if self.ws_path.startswith("/") else f"/{self.ws_path}"
        return f"ws://{self.host}:{self.port}{path}?{query}"

    async def start_session(self, profile: str | None = None) -> None:
        self._profile = profile
        self._pending_output.clear()
        self._output_t_ms = 0
        self._input_buffer = np.zeros(0, dtype=np.float32)
        self._closed = False
        self._handshake_seen = False
        self._text_fragments = []
        if self.use_opus:
            self._opus = OpusCodec()

        ws_url = self._build_ws_url(profile)
        logger.info("Connecting to PersonaPlex server at %s", ws_url)
        self._ws = await asyncio.wait_for(
            websockets.connect(ws_url, max_size=10 * 1024 * 1024),
            timeout=self.connect_timeout_s,
        )
        self._recv_task = asyncio.create_task(self._receive_loop())
        await self._wait_handshake(timeout_s=30.0)
