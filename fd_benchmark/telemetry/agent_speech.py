"""Agent speech segmentation shared by every score that asks "is the agent speaking?".

One rule for the agent track, used by the per-trial telemetry and by all batch scorers:

* 30 ms non-overlapping frames; a frame is speech when its RMS is >= 400 (int16 scale);
* silences of up to 150 ms between speech frames are bridged;
* segments shorter than 120 ms are dropped.

The 120 ms minimum was calibrated on the agent tracks of all evaluated systems: isolated
energy bursts were labelled with an ASR model (lexical text + speech event) and a voicing
check. From 120 ms upwards bursts are overwhelmingly speech (short words such as "yes",
"mm", "one"); below 90 ms noise and clicks become common.

Cached segment lists carry ``SEGMENTER_ID``; a cache written under another rule is ignored
and the segments are rebuilt from the audio.
"""
from __future__ import annotations

import math
import wave
from collections.abc import Sequence
from pathlib import Path

import numpy as np

FRAME_MS = 30.0
ENERGY_THRESHOLD = 400.0  # RMS on the int16 scale
MAX_GAP_MS = 150.0  # silences up to this length inside speech are bridged
MIN_SPEECH_MS = 120.0  # shorter segments are dropped
SEGMENTER_ID = "agent_speech_v2:frame30ms,rms400,gap150ms,min120ms"


def _n_frames(ms: float, frame_ms: float) -> int:
    """Whole frames covering ``ms`` (120 ms -> 4 frames of 30 ms)."""
    return max(1, math.ceil(ms / frame_ms - 1e-9))


def agent_speech_segments(
    samples: Sequence[int] | np.ndarray,
    sr: int,
    *,
    frame_ms: float = FRAME_MS,
    energy_threshold: float = ENERGY_THRESHOLD,
    max_gap_ms: float = MAX_GAP_MS,
    min_speech_ms: float = MIN_SPEECH_MS,
) -> list[dict]:
    """Return ``[{"start_s", "end_s"}, ...]`` for int16-scale mono samples."""
    x = np.asarray(samples, dtype=np.float64).ravel()
    if x.size == 0:
        return []
    frame = max(1, int(sr * frame_ms / 1000))
    n_full = x.size // frame
    energies = list(np.sqrt(np.mean(x[: n_full * frame].reshape(n_full, frame) ** 2, axis=1)))
    if x.size > n_full * frame:  # trailing partial frame
        energies.append(float(np.sqrt(np.mean(x[n_full * frame:] ** 2))))
    speech = [e >= energy_threshold for e in energies]
    max_gap = int(math.floor(max_gap_ms / frame_ms + 1e-9))
    min_frames = _n_frames(min_speech_ms, frame_ms)

    segs: list[tuple[int, int]] = []
    i, n = 0, len(speech)
    while i < n:
        if not speech[i]:
            i += 1
            continue
        j = i
        while j < n and speech[j]:
            j += 1
        k = j
        while k < n:  # bridge short silences
            s0 = k
            while k < n and not speech[k]:
                k += 1
            if k - s0 <= max_gap and k < n and speech[k]:
                while k < n and speech[k]:
                    k += 1
                j = k
            else:
                break
        if j - i >= min_frames:
            segs.append((i, j))
        i = max(j, i + 1)
    return [{"start_s": round(a * frame / sr, 3), "end_s": round(b * frame / sr, 3)} for a, b in segs]


def read_wav_int16_mono(path: str | Path) -> tuple[np.ndarray, int]:
    """16-bit PCM wav -> (int64 samples, sample rate); channels averaged (floor), like the scorers."""
    with wave.open(str(path), "rb") as wf:
        if wf.getsampwidth() != 2:
            raise ValueError(f"{path}: expected 16-bit PCM")
        n, sr, ch = wf.getnframes(), wf.getframerate(), wf.getnchannels()
        raw = wf.readframes(n)
    x = np.frombuffer(raw, dtype="<i2").astype(np.int64)
    if ch > 1:
        x = x[: (len(x) // ch) * ch].reshape(-1, ch).sum(axis=1) // ch
    return x, sr


def wav_agent_speech_segments(path: str | Path) -> list[dict]:
    samples, sr = read_wav_int16_mono(path)
    return agent_speech_segments(samples, sr)


def segments_current(container: dict | None) -> bool:
    """True when a cached segment list was built with the current rule."""
    return isinstance(container, dict) and container.get("segmenter") == SEGMENTER_ID
