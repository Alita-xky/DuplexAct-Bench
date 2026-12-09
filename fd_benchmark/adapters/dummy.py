from __future__ import annotations

import asyncio
from collections import deque

import numpy as np

from fd_benchmark.types import AudioChunk


class DummyAdapter:
    """
    Local adapter for pipeline testing.

    Simulates a model that starts speaking after a fixed delay once it
    receives enough input energy.
    """

    name = "dummy"

    def __init__(
        self,
        output_delay_ms: int = 200,
        echo_gain: float = 0.0,
        sample_rate: int = 16000,
        response_duration_ms: int = 800,
    ) -> None:
        self.output_delay_ms = output_delay_ms
        self.echo_gain = echo_gain
        self.sample_rate = sample_rate
        self.response_duration_ms = response_duration_ms
        self._profile: str | None = None
        self._pending_output: deque[AudioChunk] = deque()
        self._first_input_ms: int | None = None
        self._response_emitted = False
        self._instruct: str | None = None

    async def start_session(self, profile: str | None = None) -> None:
        self._profile = profile
        self._pending_output.clear()
        self._first_input_ms = None
        self._response_emitted = False
        self._instruct = None

    async def send_input(self, chunk: AudioChunk) -> None:
        pcm = np.frombuffer(chunk.pcm, dtype=np.int16)
        if self._first_input_ms is None and np.abs(pcm).max() > 100:
            self._first_input_ms = chunk.t_ms

        if self.echo_gain > 0:
            echo = (pcm.astype(np.float32) * self.echo_gain).astype(np.int16)
            self._pending_output.append(
                AudioChunk(pcm=echo.tobytes(), sample_rate=chunk.sample_rate, t_ms=chunk.t_ms)
            )

        if (
            not self._response_emitted
            and self._first_input_ms is not None
            and chunk.t_ms - self._first_input_ms >= self.output_delay_ms
        ):
            self._emit_response(chunk.t_ms)

    def _emit_response(self, t_ms: int) -> None:
        n_samples = int(self.sample_rate * self.response_duration_ms / 1000)
        # Simple tone so VAD can detect agent speech
        t = np.arange(n_samples) / self.sample_rate
        tone = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
        self._pending_output.append(
            AudioChunk(pcm=tone.tobytes(), sample_rate=self.sample_rate, t_ms=t_ms)
        )
        self._response_emitted = True

    async def drain_output(self) -> list[AudioChunk]:
        await asyncio.sleep(0)
        chunks = list(self._pending_output)
        self._pending_output.clear()
        return chunks

    async def inject_instruct(self, text: str, t_ms: int = 0) -> None:
        self._instruct = text

    async def end_session(self) -> None:
        self._pending_output.clear()
