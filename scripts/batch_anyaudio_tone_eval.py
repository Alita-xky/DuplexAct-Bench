#!/usr/bin/env python3
"""Batch AnyAudio-Judge tone_target evaluation on agent_output.wav.

Reads jobs from outputs/anyaudio_tone_eval_jobs.jsonl (or rebuilds),
writes resume-safe JSONL results, and optionally patches scores.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rubric_for_tone(tone: str) -> list[dict]:
    # Keep one tone item + one speech presence item.
    zh = any("\u4e00" <= c <= "\u9fff" for c in tone)
    if zh:
        q_tone = f"这段语音的说话语气/情感是否符合目标语调「{tone}」？"
        q_speech = "音频中是否能听到清晰的人声说话？"
    else:
        q_tone = (
            f"Does the speaker's tone/affect match the target tone \"{tone}\"?"
        )
        q_speech = "Is clear human speech audible in this audio?"
    return [
        {"dimension": "tone", "question": q_tone, "basis": tone},
        {"dimension": "speech", "question": q_speech, "basis": "human speech"},
    ]


def load_done(out_path: Path) -> set[str]:
    done: set[str] = set()
    if not out_path.exists():
        return done
    with out_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = r.get("key") or f"{r.get('model')}|{r.get('suite')}|{r.get('trial_id')}"
            # only successful results count as done: failed rows are retried, and a row
            # whose wav was re-recorded since (different size / mtime) is redone
            stamp = r.get("wav_stamp")  # rows written before stamps existed are trusted
            if r.get("ok") and (stamp is None or _wav_stamp(r.get("agent_wav")) in (None, stamp)):
                done.add(key)
            else:
                done.discard(key)
    return done


def _wav_stamp(path: str | None) -> str | None:
    """size:mtime of the agent wav, or None when it cannot be checked."""
    try:
        st = Path(path).stat() if path else None
    except OSError:
        return None
    return None if st is None else f"{st.st_size}:{int(st.st_mtime)}"


def patch_scores(job: dict, payload: dict) -> None:
    scores_path = Path(job["agent_wav"]).parent / "scores.json"
    if not scores_path.exists():
        return
    try:
        scores = json.loads(scores_path.read_text(encoding="utf-8"))
    except Exception:
        return
    scores["anyaudio_tone"] = {
        "tone_target": job["tone_target"],
        "score": payload.get("score"),
        "tone_p_yes": payload.get("tone_p_yes"),
        "speech_p_yes": payload.get("speech_p_yes"),
        "tone_answer": payload.get("tone_answer"),
        "speech_answer": payload.get("speech_answer"),
        "judge": "AnyAudio-Judge-7B",
        "mode": "logits",
    }
    scores_path.write_text(
        json.dumps(scores, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--jobs",
        type=Path,
        default=ROOT / "outputs" / "anyaudio_tone_eval_jobs.jsonl",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "outputs" / "anyaudio_tone_eval_results.jsonl",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--patch-scores", action="store_true", default=True)
    ap.add_argument("--no-patch-scores", action="store_true")
    args = ap.parse_args()
    patch = args.patch_scores and not args.no_patch_scores

    # Env expected: ANYAUDIO_JUDGE_* from paths.env + PYTHONPATH
    model_dir = os.environ.get(
        "ANYAUDIO_JUDGE_MODEL_DIR",
        str(ROOT / ".cache" / "models" / "AnyAudio-Judge-7B"),
    )

    jobs = []
    with args.jobs.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                jobs.append(json.loads(line))
    if args.limit > 0:
        jobs = jobs[: args.limit]

    done = load_done(args.out)
    todo = []
    for j in jobs:
        key = f"{j['model']}|{j['suite']}|{j['trial_id']}"
        j["key"] = key
        if key not in done:
            todo.append(j)

    print(
        f"jobs={len(jobs)} done={len(done)} todo={len(todo)} model={model_dir}",
        flush=True,
    )
    if not todo:
        print("nothing to do", flush=True)
        return 0

    import torch

    jroot = os.environ.get("ANYAUDIO_JUDGE_ROOT")
    for cand in ([jroot, os.path.join(jroot, "src")] if jroot else []):
        if os.path.isdir(cand) and cand not in sys.path:
            sys.path.insert(0, cand)
    try:
        from anyaudio_judge import AnyAudioJudge
    except ImportError as e:
        raise SystemExit(
            f"cannot import anyaudio_judge ({e}): install the AnyAudio-Judge package or set "
            "ANYAUDIO_JUDGE_ROOT to its checkout (see docs/PIPELINE.md, Scoring services)"
        )

    t_load = time.time()
    judge = AnyAudioJudge.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map="auto"
    )
    print(f"loaded in {time.time() - t_load:.1f}s", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ok_n = err_n = 0
    t0 = time.time()
    with args.out.open("a", encoding="utf-8") as fout:
        for i, job in enumerate(todo, 1):
            tone = job["tone_target"]
            wav = job["agent_wav"]
            row = {
                "key": job["key"],
                "model": job["model"],
                "suite": job["suite"],
                "trial_id": job["trial_id"],
                "tone_target": tone,
                "agent_wav": wav,
                "wav_stamp": _wav_stamp(wav),
            }
            try:
                if not Path(wav).exists():
                    raise FileNotFoundError(wav)
                rubric = rubric_for_tone(tone)
                t1 = time.time()
                result = judge.judge(wav, rubric, mode="logits")
                items = [it.to_dict() for it in result.items]
                tone_item = next(
                    (it for it in items if it.get("dimension") == "tone"), items[0]
                )
                speech_item = next(
                    (it for it in items if it.get("dimension") == "speech"),
                    items[-1] if len(items) > 1 else None,
                )
                row.update(
                    {
                        "ok": True,
                        "elapsed_s": round(time.time() - t1, 3),
                        "score": result.score,
                        "tone_p_yes": tone_item.get("p_yes"),
                        "tone_answer": tone_item.get("answer"),
                        "speech_p_yes": (speech_item or {}).get("p_yes"),
                        "speech_answer": (speech_item or {}).get("answer"),
                        "items": items,
                    }
                )
                if patch:
                    patch_scores(job, row)
                ok_n += 1
            except Exception as e:
                row.update({"ok": False, "error": f"{type(e).__name__}: {e}"})
                err_n += 1

            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            if i % 10 == 0 or i == len(todo):
                elapsed = time.time() - t0
                rate = i / max(elapsed, 1e-6)
                eta = (len(todo) - i) / max(rate, 1e-6)
                print(
                    f"[{i}/{len(todo)}] ok={ok_n} err={err_n} "
                    f"{rate:.2f}/s eta={eta/60:.1f}m last={job['model']}/{job['trial_id']} "
                    f"tone_p={row.get('tone_p_yes')}",
                    flush=True,
                )

    print(f"done ok={ok_n} err={err_n} total_s={time.time()-t0:.1f}", flush=True)
    return 0 if err_n == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
