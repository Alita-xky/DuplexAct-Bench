"""Telemetry: VAD-based speech segmentation and timing metrics."""

from fd_benchmark.telemetry.timing import TimingScorer
from fd_benchmark.telemetry.vad import VadAnalyzer

__all__ = ["VadAnalyzer", "TimingScorer"]
