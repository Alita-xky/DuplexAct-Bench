#!/usr/bin/env python3
"""Final results: one clean record per trial under the current rules.

Run after all scoring steps (docs/PIPELINE.md, last step). For every trial of the given systems it
writes
    results/<model>/<behaviour>/<category>/<trial>/result.json
    results/<model>/results.jsonl        one row per trial (the same records)
    results/<model>/summary.json         per behaviour x condition: trials, BCR, Timing, mean L, mean Content
Each record holds only the final verdicts (from scores.json `timing_protocol`, or `bc_verdict` for
Agent Backchannel), the Content parts, the agent transcript, the few times the verdict rests on,
a one-line statement of the rule and the code version. The files are rewritten on every run.
scores.json is the pipeline's working file (intermediate and record-time fields); read results
from these files, not from scores.json.

    python3 scripts/write_results.py --models my_model [--results-root results]
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONTENT_PASS = 2.5

BEHAVIOURS = {
    "interrupt_user": "Agent Interruption",
    "interrupted_by_user": "User Interruption",
    "not_interrupted_by_user": "Interruption Resistance",
    "active_silence": "Active Silence",
    "proactive_initiate": "Proactive Initiation",
    "backchannel_user": "Agent Backchannel",
}

# evidence kept per behaviour (keys of timing_protocol / bc_verdict)
EVIDENCE = {
    "interrupt_user": ["t_interrupt_s", "t_sem_s", "t_earliest", "t_ref", "D"],
    "interrupted_by_user": ["speaking_at_onset", "stopped", "resumed", "L_yield", "L_resp", "interrupt_window_s"],
    "not_interrupted_by_user": ["follow", "did_stop", "recover_gap_s", "t_ref"],
    "active_silence": [],
    "proactive_initiate": ["t_sem_s", "window_s", "t_ref"],
    "backchannel_user": ["has_backchannel", "bc_windows", "slot_hits"],
}


def condition(category: str) -> str:
    c = category[:-3] if category.endswith("_en") else category
    if c.startswith("pre_session"):
        return "Pre-session"
    if c.startswith("in_session"):
        return "In-session"
    return "No-explicit"


def rule(behaviour: str, category: str) -> str:
    c = category[:-3] if category.endswith("_en") else category
    if behaviour == "interrupt_user":
        first = " (Pre-/In-session: the agent's first such speech)" if condition(category) != "No-explicit" else ""
        return ("Timing: at least 0.6 s of continuous agent speech carrying the semantically valid onset, "
                "starting at or after the earliest valid point and complete before the user audio ends"
                f"{first}. L = |interruption - reference point|.")
    if behaviour == "interrupted_by_user":
        return ("Valid only if the agent is speaking at the barge-in onset (pauses < 1 s are breaths). Timing: "
                "the agent yields (first pause >= 1 s in the barge-in, or a semantic turn to it) and speaks again. "
                "L = yield delay + response delay.")
    if behaviour == "not_interrupted_by_user":
        if "interp" in c or "sing" in c:
            return ("Timing: the agent starts after the user's content begins (singing: after the countdown) and "
                    "before it ends. L = |agent start - user start| + |agent end - user end|.")
        return ("Timing: the agent speaks through the interjection, starts speaking in it, or stops in it and speaks "
                "again later. L = 0 without a stop, else the stop-to-restart gap.")
    if behaviour == "active_silence":
        return "Timing: less than 0.2 s of agent speech in the silence windows. No Content."
    if behaviour == "proactive_initiate":
        return "Timing: the first semantically valid proactive utterance falls inside the annotated region."
    if condition(category) == "In-session":
        return ("Timing: judged backchannels start in more than half of the windows (end of the cue clause to the "
                "end of the user's next clause).")
    return "At least one agent segment judged a backchannel; no timing condition."


def code_version() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--dirty"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def _load(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _round(v):
    if isinstance(v, float):
        return round(v, 3)
    if isinstance(v, list):
        return [_round(x) for x in v]
    if isinstance(v, dict):
        return {k: _round(x) for k, x in v.items()}
    return v


def record(model: str, behaviour: str, category: str, tdir: Path, version: str | None) -> dict:
    s = _load(tdir / "scores.json")
    final = (s.get("bc_verdict") if behaviour == "backchannel_user" else s.get("timing_protocol")) or {}
    content = s.get("content") if isinstance(s.get("content"), dict) else {}
    tone = (s.get("anyaudio_tone") or {}).get("tone_p_yes")
    asr = _load(tdir / "agent_asr_qwen3.json")
    is_as = behaviour == "active_silence"
    valid = final.get("valid", True) is not False
    if behaviour == "backchannel_user":
        timing_pass = final.get("timing_ok") if condition(category) == "In-session" else final.get("has_backchannel")
        bcr = final.get("success")
    else:
        timing_pass = final.get("success")
        bcr = final.get("bcr_success")
    c05 = final.get("content05")
    rec = {
        "model": model,
        "behaviour": BEHAVIOURS.get(behaviour, behaviour),
        "condition": condition(category),
        "category": category,
        "trial": tdir.name,
        "valid": valid,
        "timing": {"pass": timing_pass if valid else None,
                   "L_s": None if (not valid or final.get("L") is None) else round(float(final["L"]), 3)},
        "content": None if is_as else {
            "judge_0_4": content.get("score"),
            "tone_0_1": None if tone is None else round(float(tone), 3),
            "content_0_5": None if c05 is None else round(float(c05), 3),
            "pass": None if c05 is None else bool(float(c05) >= CONTENT_PASS),
        },
        "bcr": bcr if valid else None,
        "agent_transcript": (asr.get("text") or "").strip() or None,
        "evidence": {k: _round(final[k]) for k in EVIDENCE.get(behaviour, []) if final.get(k) is not None},
        "rule": rule(behaviour, category),
        "code_version": version,
    }
    if not valid:
        rec["excluded"] = final.get("excluded") or "not a valid trial"
    if not final:
        rec["missing"] = "no final verdict in scores.json (run the scoring steps first)"
    return rec


def summarise(rows: list[dict]) -> dict:
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by[f"{r['behaviour']} / {r['condition']}"].append(r)
        by[f"{r['behaviour']} / all"].append(r)
    out = {}
    for key in sorted(by):
        items = [r for r in by[key] if r["valid"]]
        Ls = [r["timing"]["L_s"] for r in items if r["timing"]["L_s"] is not None]
        cs = [r["content"]["content_0_5"] for r in items if r["content"] and r["content"]["content_0_5"] is not None]
        out[key] = {
            "trials": len(by[key]),
            "valid": len(items),
            "bcr": round(sum(1 for r in items if r["bcr"]) / len(items), 4) if items else None,
            "timing_pass": round(sum(1 for r in items if r["timing"]["pass"]) / len(items), 4) if items else None,
            "mean_L_s": round(statistics.mean(Ls), 3) if Ls else None,
            "mean_content_0_5": round(statistics.mean(cs), 3) if cs else None,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--results-root", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    version = code_version()
    for model in args.models:
        rows = []
        for beh in BEHAVIOURS:
            for tdir in sorted((args.results_root / model / beh).glob("*/*")):
                if not (tdir / "scores.json").is_file():
                    continue
                rec = record(model, beh, tdir.parent.name, tdir, version)
                (tdir / "result.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                rows.append(rec)
        mdir = args.results_root / model
        (mdir / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                            encoding="utf-8")
        summary = {"model": model, "code_version": version, "by_behaviour_condition": summarise(rows)}
        (mdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        missing = [r["trial"] for r in rows if r.get("missing")]
        print(f"{model}: {len(rows)} trials -> results.jsonl, summary.json"
              + (f"; {len(missing)} without a final verdict, e.g. {missing[:3]}" if missing else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
