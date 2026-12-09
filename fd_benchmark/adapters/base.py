from __future__ import annotations

from typing import AsyncIterator, Protocol, runtime_checkable

from fd_benchmark.types import AudioChunk


@runtime_checkable
class DuplexModelAdapter(Protocol):
    """
    Unified interface for full-duplex systems under test.

    Two channels:
    - input channel: user audio streamed to the model via send_input()
    - output channel: model audio collected via drain_output() / output_stream()
    """

    @property
    def name(self) -> str: ...

    async def start_session(self, profile: str | None = None) -> None: ...

    async def send_input(self, chunk: AudioChunk) -> None: ...

    async def drain_output(self) -> list[AudioChunk]:
        """Return and clear any pending output chunks produced so far."""
        ...

    def output_stream(self) -> AsyncIterator[AudioChunk]:
        """Optional streaming iterator; default adapters may not implement."""
        ...

    async def inject_instruct(self, text: str, t_ms: int = 0) -> None: ...

    async def end_session(self) -> None: ...
