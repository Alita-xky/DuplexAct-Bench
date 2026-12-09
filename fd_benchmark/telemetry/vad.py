from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from fd_benchmark.types import SpeechSegment

logger = logging.getLogger(__name__)


class VadAnalyzer:
    """Extract speech segments using Silero-VAD or an offline energy fallback."""

    def __init__(
        self,
        sample_rate: int = 16000,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 100,
        backend: str = "auto",
        hub_timeout_s: float = 30.0,
        energy_threshold: float = 0.02,
    ) -> None:
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.min_speech_duration_ms = min_speech_duration_ms
        self.min_silence_duration_ms = min_silence_duration_ms
        self.backend = backend
        self.hub_timeout_s = hub_timeout_s
        self.energy_threshold = energy_threshold
        self._model = None
        self._utils = None
        self._active_backend: str | None = None

    def _load_silero(self):
        if self._model is not None:
            return self._model, self._utils
        import torch

        self._model, self._utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            onnx=False,
            trust_repo=True,
        )
        self._active_backend = "silero"
        return self._model, self._utils

    def _resolve_backend(self) -> str:
        if self.backend in ("silero", "energy"):
            return self.backend
        try:
            self._load_silero()
            return "silero"
        except Exception as exc:
            logger.warning("Silero-VAD unavailable (%s), using energy fallback.", exc)
            self._active_backend = "energy"
            return "energy"

    def _resample(self, audio: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
        if sr == self.sample_rate:
            return audio, sr
        try:
            import torch
            import torchaudio.functional as F

            t = torch.from_numpy(audio.astype(np.float32)).unsqueeze(0)
            t = F.resample(t, sr, self.sample_rate)
            return t.squeeze(0).numpy(), self.sample_rate
        except Exception:
            ratio = self.sample_rate / sr
            n = int(len(audio) * ratio)
            x_old = np.linspace(0, 1, len(audio), endpoint=False)
            x_new = np.linspace(0, 1, n, endpoint=False)
            return np.interp(x_new, x_old, audio).astype(np.float32), self.sample_rate

    def _analyze_energy(self, audio: np.ndarray, sr: int, speaker: str) -> list[SpeechSegment]:
        frame_ms = 30
        hop_ms = 10
        frame = int(sr * frame_ms / 1000)
        hop = int(sr * hop_ms / 1000)
        min_speech = int(sr * self.min_speech_duration_ms / 1000)
        min_silence = int(sr * self.min_silence_duration_ms / 1000)

        voiced: list[tuple[int, int]] = []
        i = 0
        while i + frame <= len(audio):
            chunk = audio[i : i + frame]
            rms = float(np.sqrt(np.mean(chunk * chunk)))
            if rms >= self.energy_threshold:
                voiced.append((i, i + frame))
            i += hop

        if not voiced:
            return []

        merged: list[tuple[int, int]] = [voiced[0]]
        for start, end in voiced[1:]:
            prev_start, prev_end = merged[-1]
            if start - prev_end <= min_silence:
                merged[-1] = (prev_start, max(prev_end, end))
            else:
                merged.append((start, end))

        segments: list[SpeechSegment] = []
        for start, end in merged:
            if end - start < min_speech:
                continue
            segments.append(
                SpeechSegment(
                    speaker=speaker,  # type: ignore[arg-type]
                    start_s=start / sr,
                    end_s=end / sr,
                )
            )
        return segments

    def _analyze_silero(self, audio: np.ndarray, sr: int, speaker: str) -> list[SpeechSegment]:
        import torch

        model, utils = self._load_silero()
        get_speech_timestamps = utils[0]
        timestamps = get_speech_timestamps(
            torch.from_numpy(audio.astype(np.float32)),
            model,
            sampling_rate=sr,
            threshold=self.threshold,
            min_speech_duration_ms=self.min_speech_duration_ms,
            min_silence_duration_ms=self.min_silence_duration_ms,
        )
        return [
            SpeechSegment(
                speaker=speaker,  # type: ignore[arg-type]
                start_s=ts["start"] / sr,
                end_s=ts["end"] / sr,
            )
            for ts in timestamps
        ]

    def analyze(self, wav_path: Path, speaker: str) -> list[SpeechSegment]:
        wav_path = Path(wav_path)
        if not wav_path.exists() or wav_path.stat().st_size == 0:
            return []

        import soundfile as sf

        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio, sr = self._resample(audio, sr)
        return self.analyze_waveform(audio, speaker, sr=sr)

    def analyze_waveform(
        self, audio: np.ndarray, speaker: str, sr: int | None = None
    ) -> list[SpeechSegment]:
        if len(audio) == 0:
            return []
        sr = sr or self.sample_rate
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
            if np.max(np.abs(audio)) > 1.0:
                audio = audio / np.iinfo(np.int16).max

        backend = self._resolve_backend()
        if backend == "silero":
            return self._analyze_silero(audio, sr, speaker)
        return self._analyze_energy(audio, sr, speaker)

    @property
    def active_backend(self) -> str:
        if self._active_backend:
            return self._active_backend
        return self._resolve_backend()
