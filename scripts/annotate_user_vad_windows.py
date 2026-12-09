#!/usr/bin/env python3
"""Annotate user-speech time windows via VAD for each trial (stimulus WAV).

Excludes:
  - active_silence (already has dense audio_plan windows)
  - interrupted_by_user/keyword and keyword_en

Writes:
  - sidecar: data/<scenario>/<subset>/vad_windows/<trial_id>.json
  - index:   annotations/user_vad_windows.jsonl

Prefers the local ``silero_vad`` package (no torch.hub). Falls back to
``fd_benchmark.telemetry.vad.VadAnalyzer`` energy backend if needed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


EXCLUDE_SCENARIOS = {"active_silence"}
EXCLUDE_SUBSETS = {"keyword", "keyword_en"}


def _should_skip(trial_path: Path, data_root: Path) -> bool:
    try:
        rel = trial_path.resolve().relative_to(data_root.resolve())
    except ValueError:
        return True
    # <scenario>/<subset>/trials/<id>.json
    if len(rel.parts) < 4 or rel.parts[2] != "trials":
        return True
    scenario, subset = rel.parts[0], rel.parts[1]
    if scenario in EXCLUDE_SCENARIOS:
        return True
    if subset in EXCLUDE_SUBSETS:
        return True
    return False


def _trial_paths(data_root: Path) -> list[Path]:
    return sorted(
        p for p in data_root.glob("**/trials/*.json") if not _should_skip(p, data_root)
    )


def _audio_path(root: Path, meta: dict) -> Path | None:
    rel = meta.get("user_audio_path") or meta.get("user_input_audio_path")
    if not rel:
        return None
    p = Path(rel)
    if not p.is_absolute():
        p = root / p
    return p if p.exists() else None


def _sidecar_path(trial_path: Path) -> Path:
    return trial_path.parent.parent / "vad_windows" / f"{trial_path.stem}.json"


class LocalSileroVad:
    """Silero VAD via installed silero_vad package (offline JIT)."""

    def __init__(
        self,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 100,
        sample_rate: int = 16000,
    ) -> None:
        from silero_vad import get_speech_timestamps, load_silero_vad, read_audio

        self._get_speech_timestamps = get_speech_timestamps
        self._read_audio = read_audio
        self._model = load_silero_vad()
        self.threshold = threshold
        self.min_speech_duration_ms = min_speech_duration_ms
        self.min_silence_duration_ms = min_silence_duration_ms
        self.sample_rate = sample_rate
        self.active_backend = "silero_local"

    def analyze(self, wav_path: Path) -> list[dict]:
        wav = self._read_audio(str(wav_path), sampling_rate=self.sample_rate)
        ts = self._get_speech_timestamps(
            wav,
            self._model,
            sampling_rate=self.sample_rate,
            threshold=self.threshold,
            min_speech_duration_ms=self.min_speech_duration_ms,
            min_silence_duration_ms=self.min_silence_duration_ms,
        )
        return [
            {
                "start_s": round(t["start"] / self.sample_rate, 3),
                "end_s": round(t["end"] / self.sample_rate, 3),
            }
            for t in ts
        ]


class EnergyVad:
    def __init__(
        self,
        threshold: float = 0.5,
        min_speech_duration_ms: int = 250,
        min_silence_duration_ms: int = 100,
        energy_threshold: float = 0.02,
    ) -> None:
        from fd_benchmark.telemetry.vad import VadAnalyzer

        self._vad = VadAnalyzer(
            backend="energy",
            threshold=threshold,
            min_speech_duration_ms=min_speech_duration_ms,
            min_silence_duration_ms=min_silence_duration_ms,
            energy_threshold=energy_threshold,
        )
        self.threshold = threshold
        self.min_speech_duration_ms = min_speech_duration_ms
        self.min_silence_duration_ms = min_silence_duration_ms
        self.active_backend = "energy"

    def analyze(self, wav_path: Path) -> list[dict]:
        segs = self._vad.analyze(wav_path, "user")
        return [
            {"start_s": round(float(s.start_s), 3), "end_s": round(float(s.end_s), 3)}
            for s in segs
        ]


def build_vad(backend: str, threshold: float, min_speech_ms: int, min_silence_ms: int):
    if backend in ("silero", "auto"):
        try:
            return LocalSileroVad(
                threshold=threshold,
                min_speech_duration_ms=min_speech_ms,
                min_silence_duration_ms=min_silence_ms,
            )
        except Exception as exc:
            if backend == "silero":
                raise
            print(f"WARN: silero_local unavailable ({exc}); falling back to energy")
    return EnergyVad(
        threshold=threshold,
        min_speech_duration_ms=min_speech_ms,
        min_silence_duration_ms=min_silence_ms,
    )


def annotate_one(root: Path, trial_path: Path, vad, *, force: bool) -> dict:
    meta = json.loads(trial_path.read_text(encoding="utf-8"))
    trial_id = str(meta.get("trial_id") or trial_path.stem)
    out_path = _sidecar_path(trial_path)
    if out_path.exists() and not force:
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        return {
            "trial_id": trial_id,
            "status": "skip_exists",
            "path": str(out_path.relative_to(root)),
            "n_segments": prev.get("n_segments"),
            "duration_s": prev.get("duration_s"),
            "backend": prev.get("vad_backend"),
        }

    wav = _audio_path(root, meta)
    if wav is None:
        return {
            "trial_id": trial_id,
            "status": "missing_audio",
            "trial_path": str(trial_path.relative_to(root)),
        }

    import soundfile as sf

    windows = vad.analyze(wav)
    info = sf.info(str(wav))
    duration_s = float(info.duration)
    payload = {
        "trial_id": trial_id,
        "scenario": meta.get("scenario"),
        "condition_type": meta.get("condition_type"),
        "language": meta.get("language"),
        "source_wav": str(wav.relative_to(root)) if wav.is_relative_to(root) else str(wav),
        "trial_path": str(trial_path.relative_to(root)),
        "sample_rate": int(info.samplerate),
        "duration_s": round(duration_s, 3),
        "vad_backend": vad.active_backend,
        "vad_threshold": vad.threshold,
        "min_speech_duration_ms": vad.min_speech_duration_ms,
        "min_silence_duration_ms": vad.min_silence_duration_ms,
        "user_vad_windows": windows,
        "n_segments": len(windows),
        "speech_duration_s": round(sum(w["end_s"] - w["start_s"] for w in windows), 3),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "trial_id": trial_id,
        "status": "ok",
        "path": str(out_path.relative_to(root)),
        "n_segments": len(windows),
        "duration_s": payload["duration_s"],
        "speech_duration_s": payload["speech_duration_s"],
        "backend": payload["vad_backend"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--backend", default="silero", choices=("silero", "energy", "auto"))
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min-speech-ms", type=int, default=250)
    ap.add_argument("--min-silence-ms", type=int, default=100)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--index", type=Path, default=None)
    args = ap.parse_args()

    root = args.root.resolve()
    trials = _trial_paths(root / "data")
    if args.limit > 0:
        trials = trials[: args.limit]

    index_path = args.index or (root / "annotations" / "user_vad_windows.jsonl")
    index_path.parent.mkdir(parents=True, exist_ok=True)

    vad = build_vad(args.backend, args.threshold, args.min_speech_ms, args.min_silence_ms)
    print(
        f"Annotating {len(trials)} trials "
        f"(exclude active_silence + keyword[_en], backend={vad.active_backend})"
    )

    t0 = time.time()
    ok = skip = miss = fail = 0
    rows: list[dict] = []
    for i, trial_path in enumerate(trials, 1):
        try:
            row = annotate_one(root, trial_path, vad, force=args.force)
        except Exception as exc:
            row = {
                "trial_id": trial_path.stem,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "trial_path": str(trial_path.relative_to(root)),
            }
        rows.append(row)
        st = row.get("status")
        if st == "ok":
            ok += 1
        elif st == "skip_exists":
            skip += 1
        elif st == "missing_audio":
            miss += 1
        else:
            fail += 1
        if i % 50 == 0 or i == len(trials):
            print(
                f"[{i}/{len(trials)}] ok={ok} skip={skip} miss={miss} fail={fail} "
                f"elapsed={time.time() - t0:.1f}s last={row.get('trial_id')} n={row.get('n_segments')}"
            )

    with index_path.open("w", encoding="utf-8") as f:
        for row in rows:
            if row.get("status") in ("ok", "skip_exists") and row.get("path"):
                side = root / row["path"]
                if side.exists():
                    full = json.loads(side.read_text(encoding="utf-8"))
                    f.write(json.dumps(full, ensure_ascii=False) + "\n")
                    continue
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"Done ok={ok} skip={skip} miss={miss} fail={fail} "
        f"in {time.time() - t0:.1f}s -> {index_path}"
    )
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
