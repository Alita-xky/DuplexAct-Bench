#!/usr/bin/env python3
"""Batch-transcribe agent_output.wav with Qwen3-ASR for open-source model results.

Writes each trial dir:
  agent_asr_qwen3.json  {text, language, model, asr_backend, wav, ...}

Also patches session_meta.json with:
  agent_asr_transcript / agent_asr_source / agent_asr_language

Skips trials that already have a non-empty agent_asr_qwen3.json unless --force.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_OPEN_SOURCE = [
    "freeze_omni",
    "minicpm_o_zh_en",
    "moshi",
    "nemotron_voicechat",
    "personaplex",
    "vita",
    "raon_speechchat",
    "duplex_cascade",
]

ASR_URL_DEFAULT = os.environ.get("QWEN3_ASR_URL", "http://127.0.0.1:8003")


def _infer_language(trial_dir: Path, meta: dict | None) -> str:
    if meta:
        lang = (meta.get("language") or "").strip().lower()
        if lang.startswith("en"):
            return "en"
        if lang.startswith("zh") or lang in {"cn", "chinese"}:
            return "zh"
    name = trial_dir.name.lower()
    path_s = str(trial_dir).lower()
    if name.endswith("_en") or "/_en/" in path_s or path_s.rstrip("/").endswith("_en"):
        return "en"
    # category folders like in_session_en
    for part in trial_dir.parts:
        if part.endswith("_en") or part == "en":
            return "en"
    return "zh"


def _already_done(out_path: Path) -> bool:
    if not out_path.is_file():
        return False
    try:
        d = json.loads(out_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return bool((d.get("text") or "").strip()) or d.get("ok") is True


def transcribe_one(
    wav: Path,
    *,
    asr_url: str,
    language: str,
    timeout_s: float,
) -> dict:
    url = asr_url.rstrip("/") + "/v1/audio/transcriptions"
    with wav.open("rb") as f:
        files = {"file": (wav.name, f, "audio/wav")}
        data = {"language": language}
        resp = requests.post(url, files=files, data=data, timeout=timeout_s)
    resp.raise_for_status()
    payload = resp.json()
    text = (payload.get("text") or "").strip()
    return {
        "ok": True,
        "text": text,
        "language": payload.get("language") or language,
        "model": payload.get("model") or "Qwen3-ASR-0.6B",
        "asr_backend": "qwen3_asr",
        "request_language": language,
        "wav": str(wav),
    }


def process_trial(
    trial_dir: Path,
    *,
    asr_url: str,
    force: bool,
    timeout_s: float,
    patch_meta: bool,
) -> dict:
    wav = trial_dir / "agent_output.wav"
    out_path = trial_dir / "agent_asr_qwen3.json"
    if not wav.is_file():
        return {"status": "missing_wav", "trial_dir": str(trial_dir)}
    if not force and _already_done(out_path):
        return {"status": "skip", "trial_dir": str(trial_dir)}

    meta_path = trial_dir / "session_meta.json"
    meta = None
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = None
    language = _infer_language(trial_dir, meta)

    t0 = time.time()
    try:
        result = transcribe_one(wav, asr_url=asr_url, language=language, timeout_s=timeout_s)
        result["elapsed_s"] = round(time.time() - t0, 3)
        result["trial_dir"] = str(trial_dir)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if patch_meta and meta_path.is_file():
            meta = meta or {}
            meta["agent_asr_transcript"] = result["text"]
            meta["agent_asr_source"] = "qwen3_asr"
            meta["agent_asr_language"] = result.get("language")
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"status": "ok", "trial_dir": str(trial_dir), "chars": len(result["text"])}
    except Exception as exc:
        err = {
            "ok": False,
            "error": str(exc),
            "request_language": language,
            "wav": str(wav),
            "elapsed_s": round(time.time() - t0, 3),
        }
        out_path.write_text(json.dumps(err, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"status": "error", "trial_dir": str(trial_dir), "error": str(exc)}


def collect_trials(results_root: Path, models: list[str]) -> list[Path]:
    trials: list[Path] = []
    for m in models:
        base = results_root / m
        if not base.is_dir():
            continue
        for wav in base.rglob("agent_output.wav"):
            trials.append(wav.parent)
    trials.sort()
    return trials


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--results-dir", type=Path, default=None)
    ap.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_OPEN_SOURCE,
        help="Result model folder names under results/",
    )
    ap.add_argument("--asr-url", default=ASR_URL_DEFAULT)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1, help="HTTP concurrency (server is mostly serial)")
    ap.add_argument("--timeout-s", type=float, default=120.0)
    ap.add_argument("--no-patch-meta", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    results_root = (args.results_dir or (args.root / "results")).resolve()
    trials = collect_trials(results_root, args.models)
    if args.limit > 0:
        trials = trials[: args.limit]

    print(f"models={args.models}")
    print(f"trials={len(trials)} asr_url={args.asr_url} workers={args.workers}")
    if args.dry_run:
        for t in trials[:20]:
            print(" ", t)
        if len(trials) > 20:
            print(f"  ... +{len(trials) - 20} more")
        return 0

    # health check
    try:
        h = requests.get(args.asr_url.rstrip("/") + "/health", timeout=10)
        print("health:", h.status_code, h.text[:200])
        h.raise_for_status()
    except Exception as exc:
        print(f"ERROR: Qwen3-ASR not reachable at {args.asr_url}: {exc}", file=sys.stderr)
        return 2

    ok = skip = err = missing = 0
    t0 = time.time()
    patch_meta = not args.no_patch_meta

    def _job(td: Path) -> dict:
        return process_trial(
            td,
            asr_url=args.asr_url,
            force=args.force,
            timeout_s=args.timeout_s,
            patch_meta=patch_meta,
        )

    if args.workers <= 1:
        for i, td in enumerate(trials, 1):
            r = _job(td)
            st = r["status"]
            if st == "ok":
                ok += 1
            elif st == "skip":
                skip += 1
            elif st == "missing_wav":
                missing += 1
            else:
                err += 1
            if i % 20 == 0 or st == "error":
                elapsed = time.time() - t0
                rate = i / elapsed if elapsed > 0 else 0
                print(
                    f"[{i}/{len(trials)}] ok={ok} skip={skip} err={err} "
                    f"{rate:.2f}/s last={st} {td.name}",
                    flush=True,
                )
                if st == "error":
                    print("  error:", r.get("error"), flush=True)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_job, td): td for td in trials}
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result()
                st = r["status"]
                if st == "ok":
                    ok += 1
                elif st == "skip":
                    skip += 1
                elif st == "missing_wav":
                    missing += 1
                else:
                    err += 1
                if i % 20 == 0 or st == "error":
                    elapsed = time.time() - t0
                    rate = i / elapsed if elapsed > 0 else 0
                    print(
                        f"[{i}/{len(trials)}] ok={ok} skip={skip} err={err} "
                        f"{rate:.2f}/s last={st}"
                    )
                    if st == "error":
                        print("  error:", r.get("error"))

    print(
        f"DONE ok={ok} skip={skip} err={err} missing={missing} "
        f"elapsed={time.time() - t0:.1f}s"
    )
    return 0 if err == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
