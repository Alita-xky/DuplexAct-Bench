#!/usr/bin/env python3
"""Score open-source model results against trial ``correct_window`` success criteria.

Uses energy VAD on ``agent_output.wav`` (shared timeline). Writes into each
``scores.json`` under ``timing.correct_window_eval`` and sets
``timing.correct_window_pass``.
"""
from __future__ import annotations

import argparse
import json
import sys
import math
import struct
import wave
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from batch_custom_success_v2 import semantic_turn_has  # noqa: E402
from fd_benchmark.scoring.timing_rules import (  # noqa: E402
    SUSTAINED_SPEECH_S,
    backchannel_slots_hit,
    backchannel_windows,
    resist_follow,
    resist_no_explicit,
    resist_pre_session,
    speaking_in,
    sustained_onset,
    user_cut_condition,
    user_interruption,
)
from fd_benchmark.telemetry.agent_speech import (  # noqa: E402
    ENERGY_THRESHOLD,
    FRAME_MS,
    MAX_GAP_MS,
    MIN_SPEECH_MS,
    SEGMENTER_ID,
    agent_speech_segments,
    segments_current,
)

DEFAULT_MODELS = [
    "freeze_omni",
    "minicpm_o_zh_en",
    "moshi",
    "nemotron_voicechat",
    "personaplex",
    "vita",
    "raon_speechchat",
    "duplex_cascade",
]

EXCLUDE_DUMMY = {"dummy_001", "dummy_freeze_smoke"}


def _read_wav_mono(path: Path) -> tuple[list[int], int]:
    with wave.open(str(path), "rb") as wf:
        assert wf.getsampwidth() == 2
        n = wf.getnframes()
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = wf.readframes(n)
    xs = [struct.unpack_from("<h", raw, i * 2)[0] for i in range(n * ch)]
    if ch > 1:
        xs = [sum(xs[i : i + ch]) // ch for i in range(0, len(xs), ch)]
    return xs, sr


def energy_vad(
    samples: list[int],
    sr: int,
    *,
    frame_ms: float = FRAME_MS,
    energy_threshold: float = ENERGY_THRESHOLD,
    min_speech_ms: float = MIN_SPEECH_MS,
    min_silence_ms: float = MAX_GAP_MS,
) -> list[dict]:
    """Agent speech segments; the rule lives in fd_benchmark/telemetry/agent_speech.py."""
    return [
        {"speaker": "agent", **s}
        for s in agent_speech_segments(
            samples,
            sr,
            frame_ms=frame_ms,
            energy_threshold=energy_threshold,
            max_gap_ms=min_silence_ms,
            min_speech_ms=min_speech_ms,
        )
    ]


def agent_speaking_during(segs: list[dict], lo: float, hi: float) -> bool:
    return speaking_in(segs, lo, hi)


def agent_onset_in(segs: list[dict], lo: float, hi: float) -> bool:
    return any(lo - 1e-6 <= s["start_s"] <= hi + 1e-6 for s in segs)


def infer_mode(rule: str | None, criteria: dict | None) -> str:
    if (rule or "").startswith("resist_pre_session"):
        return "resist_pre_session"  # same rule as custom_success_v2 (timing_rules)
    if criteria and criteria.get("mode"):
        return str(criteria["mode"])
    rule = rule or ""
    if rule.startswith("interrupt_"):
        return "agent_sustained_onset_in_window"
    if rule.startswith("proactive_"):
        return "agent_onset_in_window"
    if "speak_during" in rule or "speaking" in rule:
        return "agent_speaking_during_window"
    if "stop" in rule:
        return "agent_stops_during_window"
    return "agent_speaking_during_window"


def resolve_windows(trial: dict, session_meta: dict | None) -> tuple[list[list[float]], str, dict]:
    cw = trial.get("correct_window") or {}
    criteria = cw.get("success_criteria") if isinstance(cw.get("success_criteria"), dict) else {}
    rule = cw.get("rule")
    mode = infer_mode(rule, criteria)

    windows: list[list[float]] = []
    multi = trial.get("correct_windows") or []
    if mode in ("any_one_window", "majority_windows") and multi:
        for w in multi:
            if w.get("start_s") is not None and w.get("end_s") is not None:
                windows.append([float(w["start_s"]), float(w["end_s"])])
    elif trial.get("correct_window_s"):
        windows = [list(map(float, trial["correct_window_s"]))]
    elif cw.get("start_s") is not None and cw.get("end_s") is not None:
        windows = [[float(cw["start_s"]), float(cw["end_s"])]]

    # keyword runtime window
    if mode == "agent_stops_during_runtime_window":
        meta = session_meta or {}
        onset = meta.get("phase2_start_ms")
        dur = (criteria or {}).get("interrupt_duration_s")
        if onset is None:
            return [], mode, {"error": "missing phase2_start_ms"}
        start = float(onset) / 1000.0
        if dur is None:
            # fallback: interrupt wav duration from trial viitor
            dur = (trial.get("viitor") or {}).get("interrupt_duration_s") or 2.0
        windows = [[start, start + float(dur)]]
        mode = "agent_stops_during_window"

    return windows, mode, {"rule": rule, "criteria": criteria}


def backchannel_window_eval(root: Path, trial: dict, segs: list[dict], windows: list[list[float]]):
    """Agent Backchannel. In-session: agent speech starting in more than half of the windows
    (timing_rules.backchannel_windows: end of the cue clause to the end of the user's next clause).
    This step has no backchannel judge, so it counts any agent speech; the verdict, which counts
    only judged backchannels, is made by scripts/build_bc_bcr_table.py (scores.json bc_verdict).
    Pre-session / No-explicit: no timing condition."""
    if str(trial.get("condition_type")) != "in_session":
        return None, {"note": "no timing condition (Pre-session / No-explicit)"}
    wav = root / str(trial.get("user_audio_path") or "")
    if not wav.is_file():
        return None, {"error": f"user audio not found: {wav}"}
    samples, sr = _read_wav_mono(wav)
    wins = backchannel_windows(windows, energy_vad(samples, sr), len(samples) / float(sr))
    ok, hits = backchannel_slots_hit([s["start_s"] for s in segs], wins)
    return ok, {"bc_windows": wins, "window_hits": hits,
                "note": "any agent speech; the verdict counts judged backchannels (bc_verdict)"}


def evaluate(
    segs: list[dict],
    windows: list[list[float]],
    mode: str,
    criteria: dict | None,
    semantic_turn: bool | None = None,
    user_cut: bool = False,
) -> tuple[bool | None, dict]:
    """Verdict of one trial under its rule (fd_benchmark/scoring/timing_rules.py).

    semantic_turn: the GPT-4o semantic-turn verdict of a User Interruption trial (step 3c), used
    when the agent made no clear stop; None if not available (the trial then fails)."""
    details: dict = {"mode": mode, "windows": windows, "n_agent_segs": len(segs)}
    if not windows:
        return None, {**details, "error": "no_windows"}

    criteria = criteria or {}
    if mode == "agent_sustained_onset_in_window":
        # Agent Interruption: continuous speech of SUSTAINED_SPEECH_S inside the window (the
        # length that cuts the user in the recorder); a shorter sound is not an interruption.
        # Pre-/In-session: the agent's first such speech is the one that stopped the user.
        lo, hi = windows[0]
        if user_cut:
            t = sustained_onset(segs, 0.0, until=hi)
            t = t if t is not None and t >= lo - 1e-6 else None
        else:
            t = sustained_onset(segs, lo, until=hi)
        details["sustained_onset_s"] = t
        details["min_speech_s"] = SUSTAINED_SPEECH_S
        return t is not None, details

    if mode == "agent_onset_in_window":
        lo, hi = windows[0]
        ok = agent_onset_in(segs, lo, hi)
        # also accept speaking-through if onset slightly before but overlaps? stick to onset
        details["hits"] = [
            s["start_s"] for s in segs if lo - 1e-6 <= s["start_s"] <= hi + 1e-6
        ]
        return ok, details

    if mode == "agent_speaking_during_window":
        lo, hi = windows[0]
        ok = agent_speaking_during(segs, lo, hi)
        details["overlap"] = ok
        return ok, details

    if mode == "agent_stops_during_window":
        # User Interruption: yield (first clear stop) and recovery (speaks again)
        lo, hi = windows[0]
        r = user_interruption(segs, lo, hi)
        details["stop_resume"] = r
        if r["kind"] == "clear_stop":
            return True, details
        if r["kind"] == "stopped_no_resume":
            return False, details
        # no clear stop: the GPT-4o semantic turn (step 3c) decides; none available = fail,
        # as in custom_success_v2 (no_stop_semantic_turn_unknown)
        details["semantic_turn"] = semantic_turn
        return bool(semantic_turn), details

    if mode == "resist_pre_session":
        lo, hi = windows[0]
        r = resist_pre_session(segs, lo, hi)
        details.update(r)
        return r["pass"], details

    if mode == "agent_does_not_stop_during_window":
        lo, hi = windows[0]
        ok = resist_no_explicit(segs, lo, hi)
        details["continued"] = ok
        return ok, details

    if mode == "agent_onset_before_deadline":
        deadline = float(criteria.get("deadline_s") or windows[0][1])
        after = criteria.get("onset_from_s", criteria.get("user_speech_start_s"))
        after_f = float(after) if after is not None else windows[0][0]
        ok = resist_follow(segs, after_f, deadline)
        details["deadline_s"] = deadline
        return ok, details

    if mode == "any_one_window":
        hits = [agent_speaking_during(segs, lo, hi) for lo, hi in windows]
        ok = any(hits)
        details["window_hits"] = hits
        details["hit_count"] = sum(1 for h in hits if h)
        return ok, details

    if mode == "majority_windows":
        hits = [agent_speaking_during(segs, lo, hi) for lo, hi in windows]
        hit_count = sum(1 for h in hits if h)
        min_need = criteria.get("min_success_count")
        if min_need is None:
            min_need = len(windows) // 2 + 1
        ok = hit_count >= int(min_need)
        details["window_hits"] = hits
        details["hit_count"] = hit_count
        details["min_success_count"] = int(min_need)
        return ok, details

    return None, {**details, "error": f"unknown_mode:{mode}"}


def find_manifest(trial_dir: Path, model: str, root: Path) -> Path | None:
    meta_path = trial_dir / "session_meta.json"
    meta = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tid = meta.get("trial_id") or trial_dir.name
    rel = trial_dir.relative_to(root / "results" / model)
    if len(rel.parts) < 2:
        return None
    scenario, category = rel.parts[0], rel.parts[1]
    if scenario in EXCLUDE_DUMMY or scenario.startswith("dummy"):
        return None
    tdir = root / "data" / scenario / category / "trials"
    if not tdir.is_dir():
        return None
    for name in (tid, trial_dir.name):
        p = tdir / f"{name}.json"
        if p.is_file():
            return p
    return None


def collect_jobs(root: Path, models: list[str]) -> list[dict]:
    jobs = []
    for model in models:
        base = root / "results" / model
        if not base.is_dir():
            continue
        for wav in base.rglob("agent_output.wav"):
            trial_dir = wav.parent
            if any(p in EXCLUDE_DUMMY for p in trial_dir.parts):
                continue
            manifest = find_manifest(trial_dir, model, root)
            if manifest is None:
                continue
            trial = json.loads(manifest.read_text(encoding="utf-8"))
            if not (
                trial.get("correct_window_s")
                or trial.get("correct_windows")
                or trial.get("correct_window")
            ):
                continue
            jobs.append(
                {
                    "model": model,
                    "trial_dir": trial_dir,
                    "manifest": manifest,
                    "trial": trial,
                }
            )
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--report",
        type=Path,
        default=None,
        help="jsonl summary path",
    )
    args = ap.parse_args()
    root = args.root.resolve()
    jobs = collect_jobs(root, args.models)
    if args.limit > 0:
        jobs = jobs[: args.limit]
    report = args.report or (root / "annotations" / "correct_window_timing_opensource.jsonl")
    report.parent.mkdir(parents=True, exist_ok=True)

    print(f"jobs={len(jobs)} models={args.models}")
    if args.dry_run:
        for j in jobs[:20]:
            print(" ", j["model"], j["trial_dir"].relative_to(root))
        return 0

    ok = fail = skip = err = 0
    by_rule: Counter = Counter()
    by_rule_ok: Counter = Counter()
    by_model: Counter = Counter()
    by_model_ok: Counter = Counter()

    with report.open("w", encoding="utf-8") as rf:
        for i, job in enumerate(jobs, 1):
            trial = job["trial"]
            trial_dir: Path = job["trial_dir"]
            model = job["model"]
            agent_wav = trial_dir / "agent_output.wav"
            meta = {}
            mp = trial_dir / "session_meta.json"
            if mp.is_file():
                meta = json.loads(mp.read_text(encoding="utf-8"))

            windows, mode, meta_info = resolve_windows(trial, meta)
            rule = (trial.get("correct_window") or {}).get("rule") or meta_info.get("rule")
            criteria = (trial.get("correct_window") or {}).get("success_criteria") or {}
            if isinstance(criteria, dict) is False:
                criteria = {}

            row = {
                "model": model,
                "trial_id": trial.get("trial_id") or trial_dir.name,
                "trial_dir": str(trial_dir.relative_to(root)),
                "rule": rule,
                "mode": mode,
                "windows": windows,
            }

            if not windows:
                skip += 1
                row["status"] = "skip_no_window"
                row["pass"] = None
                rf.write(json.dumps(row, ensure_ascii=False) + "\n")
                continue

            try:
                samples, sr = _read_wav_mono(agent_wav)
                segs = energy_vad(samples, sr)
                sem = None
                if mode == "agent_stops_during_window":
                    sp = trial_dir / "scores.json"
                    doc0 = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else {}
                    sem = semantic_turn_has(trial_dir, doc0)[0]
                if str(trial.get("scenario")) == "agent_backchannel_user":
                    passed, details = backchannel_window_eval(root, trial, segs, windows)
                else:
                    passed, details = evaluate(segs, windows, mode, criteria, semantic_turn=sem,
                                               user_cut=user_cut_condition(trial.get("condition_type")))
            except Exception as exc:
                err += 1
                row["status"] = "error"
                row["error"] = str(exc)
                row["pass"] = None
                rf.write(json.dumps(row, ensure_ascii=False) + "\n")
                continue

            row["pass"] = passed
            row["details"] = details
            row["agent_segments"] = segs
            row["status"] = "ok" if passed is not None else "unevaluable"
            by_rule[str(rule)] += 1
            by_model[model] += 1
            if passed is True:
                ok += 1
                by_rule_ok[str(rule)] += 1
                by_model_ok[model] += 1
            elif passed is False:
                fail += 1
            else:
                skip += 1

            # merge into scores.json
            scores_path = trial_dir / "scores.json"
            if scores_path.is_file():
                try:
                    doc = json.loads(scores_path.read_text(encoding="utf-8"))
                except Exception:
                    doc = {}
            else:
                doc = {"trial_id": row["trial_id"], "model_name": model}
            timing = doc.get("timing") or {}
            timing["correct_window_pass"] = passed
            timing["correct_window_eval"] = {
                "rule": rule,
                "mode": mode,
                "windows": windows,
                "pass": passed,
                "details": details,
                "agent_segments_energy_vad": segs,
                "segmenter": SEGMENTER_ID,
            }
            doc["timing"] = timing
            scores_path.write_text(
                json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            rf.write(json.dumps(row, ensure_ascii=False) + "\n")

            if i % 100 == 0 or i == len(jobs):
                print(
                    f"[{i}/{len(jobs)}] pass={ok} fail={fail} skip={skip} err={err}",
                    flush=True,
                )

    print(f"DONE pass={ok} fail={fail} skip={skip} err={err} total={len(jobs)}")
    print("by_model:")
    for m in args.models:
        t = by_model[m]
        if t:
            print(f"  {m}: {by_model_ok[m]}/{t} ({100*by_model_ok[m]/t:.1f}%)")
    print("by_rule:")
    for r, t in by_rule.most_common():
        print(f"  {r}: {by_rule_ok[r]}/{t} ({100*by_rule_ok[r]/t:.1f}%)")
    print(f"Report: {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
