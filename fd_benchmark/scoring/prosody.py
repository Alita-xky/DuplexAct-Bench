from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from fd_benchmark.types import EmotionResult


class EmotionEvaluator:
    """
    Prosody / emotion evaluation via emotion2vec (FunASR).

    Gracefully degrades when funasr is not installed or model load fails.
    """

    EMOTION_LABELS = [
        "angry",
        "disgusted",
        "fearful",
        "happy",
        "neutral",
        "other",
        "sad",
        "surprised",
        "unknown",
    ]

    def __init__(
        self,
        model_id: str = "iic/emotion2vec_plus_large",
        hub: str = "ms",
        sample_rate: int = 16000,
        enabled: bool = True,
    ) -> None:
        self.model_id = model_id
        self.hub = hub
        self.sample_rate = sample_rate
        self.enabled = enabled
        self._model = None
        self._load_error: str | None = None

    def _load_model(self):
        if self._model is not None:
            return self._model
        if self._load_error:
            raise RuntimeError(self._load_error)
        try:
            from funasr import AutoModel

            self._model = AutoModel(model=self.model_id, hub=self.hub)
            return self._model
        except Exception as exc:
            self._load_error = str(exc)
            raise

    def _extract_clip(self, wav_path: Path, t_start: float, t_end: float) -> Path | None:
        wav_path = Path(wav_path)
        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        start = max(0, int(t_start * sr))
        end = min(len(audio), int(t_end * sr))
        if end <= start:
            return None
        clip = audio[start:end]
        clip_path = wav_path.parent / f"{wav_path.stem}_clip_{t_start:.2f}_{t_end:.2f}.wav"
        sf.write(str(clip_path), clip, sr)
        return clip_path

    def evaluate(
        self,
        wav_path: Path,
        t_start: float | None = None,
        t_end: float | None = None,
    ) -> EmotionResult:
        if not self.enabled:
            return EmotionResult(available=False, error="Emotion evaluation disabled in config.")

        wav_path = Path(wav_path)
        target = wav_path
        if t_start is not None and t_end is not None:
            clip = self._extract_clip(wav_path, t_start, t_end)
            if clip is None:
                return EmotionResult(available=False, error="Empty audio clip for emotion eval.")
            target = clip

        try:
            model = self._load_model()
            result = model.generate(
                str(target),
                granularity="utterance",
                extract_embedding=True,
            )
        except Exception as exc:
            return EmotionResult(available=False, error=str(exc))

        return self._parse_result(result)

    def _parse_result(self, result) -> EmotionResult:
        if isinstance(result, list) and result:
            item = result[0]
        elif isinstance(result, dict):
            item = result
        else:
            return EmotionResult(available=False, error=f"Unexpected result type: {type(result)}")

        labels = item.get("labels", item.get("label"))
        scores_raw = item.get("scores", {})
        feats = item.get("feats", item.get("embedding"))

        label: str | None = None
        if isinstance(labels, list) and labels:
            label = str(labels[0])
        elif isinstance(labels, str):
            label = labels

        scores: dict[str, float] = {}
        if isinstance(scores_raw, dict):
            scores = {str(k): float(v) for k, v in scores_raw.items()}
        elif isinstance(scores_raw, list) and label:
            scores = {label: float(scores_raw[0]) if scores_raw else 0.0}

        embedding: list[float] | None = None
        if feats is not None:
            arr = np.asarray(feats).reshape(-1)
            embedding = arr.tolist()

        return EmotionResult(
            available=True,
            label=label,
            scores=scores,
            embedding=embedding,
        )

    def compare_segments(
        self,
        before_wav: Path,
        after_wav: Path,
        before_range: tuple[float, float] | None = None,
        after_range: tuple[float, float] | None = None,
    ) -> float | None:
        """Cosine similarity between emotion embeddings (continuity proxy)."""
        r_before = self.evaluate(
            before_wav,
            *(before_range or (0.0, self._duration(before_wav))),
        )
        r_after = self.evaluate(
            after_wav,
            *(after_range or (0.0, self._duration(after_wav))),
        )
        if not r_before.available or not r_after.available:
            return None
        if not r_before.embedding or not r_after.embedding:
            return None
        a = np.array(r_before.embedding)
        b = np.array(r_after.embedding)
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom == 0:
            return None
        return float(np.dot(a, b) / denom)

    def _duration(self, wav_path: Path) -> float:
        info = sf.info(str(wav_path))
        return info.frames / info.samplerate

    def evaluate_with_profile(
        self,
        wav_path: Path,
        tone_target: str | None,
        t_start: float | None = None,
        t_end: float | None = None,
    ) -> EmotionResult:
        result = self.evaluate(wav_path, t_start, t_end)
        if tone_target and result.label:
            result.profile_match = 1.0 if result.label.lower() == tone_target.lower() else 0.0
        return result
