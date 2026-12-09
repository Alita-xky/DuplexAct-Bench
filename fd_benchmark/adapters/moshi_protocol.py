from __future__ import annotations

import json
from typing import Any, Iterable

import numpy as np

# Moshi wire protocol message types (Kyutai / FD-Bench compatible)
MSG_HANDSHAKE = 0x00
MSG_AUDIO = 0x01
MSG_TEXT = 0x02
MSG_CONTROL = 0x03

MOSHI_SAMPLE_RATE = 24000


def pcm_int16_to_moshi_float32(pcm: bytes, src_rate: int) -> np.ndarray:
    """Convert pipeline int16 mono PCM to Moshi float32 @ 24kHz."""
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if src_rate == MOSHI_SAMPLE_RATE:
        return samples
    try:
        import torch
        import torchaudio.functional as F

        t = torch.from_numpy(samples).unsqueeze(0)
        t = F.resample(t, src_rate, MOSHI_SAMPLE_RATE)
        return t.squeeze(0).numpy()
    except Exception:
        ratio = MOSHI_SAMPLE_RATE / src_rate
        n = max(1, int(len(samples) * ratio))
        x_old = np.linspace(0, 1, len(samples), endpoint=False)
        x_new = np.linspace(0, 1, n, endpoint=False)
        return np.interp(x_new, x_old, samples).astype(np.float32)


def moshi_float32_to_pcm_int16(audio: np.ndarray, dst_rate: int) -> bytes:
    """Convert Moshi float32 @ 24kHz to pipeline int16 mono PCM."""
    if dst_rate != MOSHI_SAMPLE_RATE:
        try:
            import torch
            import torchaudio.functional as F

            t = torch.from_numpy(audio.astype(np.float32)).unsqueeze(0)
            t = F.resample(t, MOSHI_SAMPLE_RATE, dst_rate)
            audio = t.squeeze(0).numpy()
        except Exception:
            ratio = dst_rate / MOSHI_SAMPLE_RATE
            n = max(1, int(len(audio) * ratio))
            x_old = np.linspace(0, 1, len(audio), endpoint=False)
            x_new = np.linspace(0, 1, n, endpoint=False)
            audio = np.interp(x_new, x_old, audio).astype(np.float32)
    pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    return pcm.tobytes()


class OpusCodec:
    """Opus encode/decode via sphn (same stack as FD-Bench Moshi client)."""

    def __init__(self, sample_rate: int = MOSHI_SAMPLE_RATE) -> None:
        self.sample_rate = sample_rate
        self._encoder = None
        self._decoder = None

    def _ensure(self):
        if self._encoder is None:
            import sphn

            self._encoder = sphn.OpusStreamWriter(self.sample_rate)
            self._decoder = sphn.OpusStreamReader(self.sample_rate)

    def encode_chunk(self, audio_f32: np.ndarray) -> bytes:
        self._ensure()
        assert self._encoder is not None
        opus_bytes = self._encoder.append_pcm(audio_f32)
        return opus_bytes if opus_bytes else b""

    def decode_chunk(self, opus_bytes: bytes) -> np.ndarray:
        self._ensure()
        assert self._decoder is not None
        pcm = self._decoder.append_bytes(opus_bytes)
        if pcm is None or len(pcm) == 0:
            return np.zeros(0, dtype=np.float32)
        return np.asarray(pcm, dtype=np.float32)


def pack_audio_message(payload: bytes, *, mock_pcm: bool = False) -> bytes:
    if mock_pcm:
        return bytes([MSG_AUDIO]) + payload
    return bytes([MSG_AUDIO]) + payload


def pack_mock_pcm_message(audio_f32: np.ndarray) -> bytes:
    """Mock server mode: raw float32 payload after 0x01 prefix."""
    return bytes([MSG_AUDIO]) + audio_f32.astype("<f4").tobytes()


def parse_wire_message(data: bytes) -> tuple[int, bytes]:
    if not data:
        raise ValueError("empty websocket message")
    return data[0], data[1:]


def pack_control_message(payload: dict[str, Any]) -> bytes:
    """Client -> server control message (0x03 + UTF-8 JSON)."""
    return bytes([MSG_CONTROL]) + json.dumps(payload, ensure_ascii=False).encode("utf-8")


def parse_control_payload(payload: bytes) -> dict[str, Any]:
    if not payload:
        return {}
    data = json.loads(payload.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("control payload must be a JSON object")
    return data


def parse_mock_pcm_payload(payload: bytes) -> np.ndarray:
    if len(payload) % 4 != 0:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(payload, dtype="<f4").copy()


def split_mock_pcm_payload(payload: bytes, max_samples: int) -> Iterable[np.ndarray]:
    """Split large mock PCM payloads into chunks."""
    arr = parse_mock_pcm_payload(payload)
    if len(arr) == 0:
        return
    step = max(1, max_samples)
    for i in range(0, len(arr), step):
        yield arr[i : i + step]
