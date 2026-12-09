from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

SENSEVOICE_MODEL = os.environ.get("ASR_ZH_MODEL", "iic/SenseVoiceSmall")
WHISPER_MODEL = os.environ.get("ASR_EN_MODEL", "large-v3-turbo")
WHISPER_LOCAL = os.environ.get("WHISPER_DIR", "")


class AsrEngine:
    """Lazy-loaded zh (FunASR SenseVoice) + en (faster-whisper) ASR."""

    def __init__(self) -> None:
        self._zh_model = None
        self._en_model = None
        self._zh_error: str | None = None
        self._en_error: str | None = None

    def _load_zh(self):
        if self._zh_model is not None:
            return self._zh_model
        if self._zh_error:
            raise RuntimeError(self._zh_error)
        try:
            from funasr import AutoModel

            hub = os.environ.get("FUNASR_HUB", "ms")
            self._zh_model = AutoModel(model=SENSEVOICE_MODEL, hub=hub)
            return self._zh_model
        except Exception as exc:
            self._zh_error = str(exc)
            raise

    def _load_en(self):
        if self._en_model is not None:
            return self._en_model
        if self._en_error:
            raise RuntimeError(self._en_error)
        try:
            from faster_whisper import WhisperModel

            device = "cuda" if _cuda_available() else "cpu"
            compute = "float16" if device == "cuda" else "int8"
            download_root = os.environ.get(
                "WHISPER_CACHE_DIR",
                ".cache/whisper",
            )
            local = WHISPER_LOCAL.strip()
            if local and Path(local).is_dir() and any(Path(local).iterdir()):
                self._en_model = WhisperModel(
                    local,
                    device=device,
                    compute_type=compute,
                )
            else:
                self._en_model = WhisperModel(
                    WHISPER_MODEL,
                    device=device,
                    compute_type=compute,
                    download_root=download_root,
                )
            return self._en_model
        except Exception as exc:
            self._en_error = str(exc)
            raise

    def transcribe(self, wav_path: Path, language: str = "zh") -> str:
        wav_path = Path(wav_path)
        if not wav_path.is_file():
            raise FileNotFoundError(wav_path)

        lang = (language or "zh").lower()
        if lang.startswith("zh") or lang in ("cn", "chinese"):
            return self._transcribe_zh(wav_path)
        return self._transcribe_en(wav_path)

    def _transcribe_zh(self, wav_path: Path) -> str:
        model = self._load_zh()
        result = model.generate(input=str(wav_path))
        if isinstance(result, list) and result:
            item = result[0]
            if isinstance(item, dict):
                text = item.get("text") or item.get("sentence") or ""
                return str(text).strip()
            return str(item).strip()
        return str(result).strip() if result else ""

    def _transcribe_en(self, wav_path: Path) -> str:
        model = self._load_en()
        segments, _info = model.transcribe(str(wav_path), beam_size=5, language="en")
        return " ".join(seg.text.strip() for seg in segments).strip()


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False
