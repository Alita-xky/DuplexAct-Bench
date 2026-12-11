#!/usr/bin/env python3
"""Reference ASR service for the scoring steps (docs/PIPELINE.md, Scoring services).

Serves Qwen3-ASR-0.6B through the transformers implementation (a transformers release that
includes ``Qwen3ASRForConditionalGeneration``; weights ``Qwen/Qwen3-ASR-0.6B-hf``).

    GET  /health                      -> 200 {"ok": true, "model": ...}
    POST /v1/audio/transcriptions     multipart ``file`` (wav) [+ form ``language`` (en|zh)]
                                      -> {"text": ..., "language": <detected>, "model": ...}

Audio of any sample rate is resampled to 16 kHz. Recordings longer than ``ASR_CHUNK_S``
(default 28 s) are cut at the quietest 30 ms frame of the last 5 s before each limit and the
pieces are transcribed one by one; their texts are joined (a space only between two Latin-script
pieces). Silent pieces are skipped. The language is detected by the model, so an answer in the
other language than the trial's (e.g. an interpreting trial) is transcribed as spoken; the
``language`` field is ignored unless ``ASR_FORCE_LANGUAGE=1``.

Environment: ``ASR_LOCAL_DIR`` (local weights) or ``ASR_MODEL`` (hub id, default
``Qwen/Qwen3-ASR-0.6B-hf``); ``ASR_DEVICE`` (default: cuda, else npu, else cpu);
``ASR_HOST`` / ``ASR_PORT`` when run as a script (default 127.0.0.1:8003).

    python3 scripts/qwen3_asr_server.py            # or: uvicorn qwen3_asr_server:app
"""
from __future__ import annotations

import io
import os
import threading

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

SR = 16000
CHUNK_S = float(os.environ.get("ASR_CHUNK_S", "28"))
SEARCH_S = 5.0
FRAME = int(0.03 * SR)
SILENT_RMS = 100.0  # int16 scale; pieces quieter than this everywhere are not sent to the model

MODEL_ID = os.environ.get("ASR_LOCAL_DIR") or os.environ.get("ASR_MODEL", "Qwen/Qwen3-ASR-0.6B-hf")
FORCE_LANGUAGE = os.environ.get("ASR_FORCE_LANGUAGE", "0") == "1"


def _pick_device() -> str:
    want = os.environ.get("ASR_DEVICE")
    if want:
        return want
    if torch.cuda.is_available():
        return "cuda"
    try:
        import torch_npu  # noqa: F401

        if torch.npu.is_available():
            return "npu"
    except ImportError:
        pass
    return "cpu"


DEVICE = _pick_device()
if DEVICE.startswith("npu"):
    import torch_npu  # noqa: F401

from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration  # noqa: E402

processor = AutoProcessor.from_pretrained(MODEL_ID)
model = Qwen3ASRForConditionalGeneration.from_pretrained(
    MODEL_ID, torch_dtype=torch.float32 if DEVICE == "cpu" else torch.bfloat16
).to(DEVICE).eval()
_lock = threading.Lock()

app = FastAPI()


def _to_16k_mono(data: bytes) -> np.ndarray:
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR and len(x):
        n = int(round(len(x) * SR / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x


def _pieces(x: np.ndarray) -> list[np.ndarray]:
    """Cut at quiet frames so that no piece is longer than CHUNK_S."""
    out, start, limit = [], 0, int(CHUNK_S * SR)
    while len(x) - start > limit:
        lo, hi = start + limit - int(SEARCH_S * SR), start + limit
        seg = x[lo:hi]
        n = len(seg) // FRAME
        rms = np.sqrt((seg[: n * FRAME].reshape(n, FRAME) ** 2).mean(axis=1))
        cut = lo + int(np.argmin(rms)) * FRAME + FRAME // 2
        out.append(x[start:cut])
        start = cut
    out.append(x[start:])
    return out


def _loud(piece: np.ndarray) -> bool:
    n = len(piece) // FRAME
    if n == 0:
        return False
    rms = np.sqrt((piece[: n * FRAME].reshape(n, FRAME) ** 2).mean(axis=1)) * 32768.0
    return bool((rms >= SILENT_RMS).any())


@torch.inference_mode()
def _transcribe(piece: np.ndarray, language: str | None) -> dict:
    """{"language": detected or None, "transcription": text}"""
    inputs = processor.apply_transcription_request(piece, language=language)
    inputs = inputs.to(DEVICE)
    if "input_features" in inputs:
        inputs["input_features"] = inputs["input_features"].to(model.dtype)
    out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
    new = out[:, inputs["input_ids"].shape[1]:]
    return processor.decode(new[0], return_format="parsed")


@app.get("/health")
def health() -> dict:
    return {"ok": True, "model": MODEL_ID, "device": DEVICE, "force_language": FORCE_LANGUAGE}


@app.post("/v1/audio/transcriptions")
async def transcriptions(file: UploadFile = File(...), language: str = Form("")) -> dict:
    lang = (language or "").strip().lower() or None
    if FORCE_LANGUAGE and lang not in ("en", "zh"):
        raise HTTPException(400, f"ASR_FORCE_LANGUAGE=1 needs language en or zh, got {language!r}")
    try:
        x = _to_16k_mono(await file.read())
    except Exception as e:  # unreadable upload
        raise HTTPException(400, f"cannot read audio: {e}")
    texts, langs = [], []
    with _lock:
        for piece in _pieces(x):
            if _loud(piece):
                r = _transcribe(piece, lang if FORCE_LANGUAGE else None)
                t = (r.get("transcription") or "").strip()
                if t:
                    texts.append(t)
                    langs.append(r.get("language"))
    text = ""
    for t in texts:  # a space only between two Latin-script pieces
        text += (" " if text and text[-1].isascii() and t[0].isascii() else "") + t
    detected = max(set(langs), key=langs.count) if langs else None
    return {"text": text, "language": detected or lang, "requested_language": lang,
            "model": os.path.basename(MODEL_ID.rstrip("/"))}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("ASR_HOST", "127.0.0.1"), port=int(os.environ.get("ASR_PORT", "8003")))
