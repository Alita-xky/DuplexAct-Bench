#!/usr/bin/env python3
"""Timing success + Latency per TIMING_DESIGN_SUMMARY.md (canonical).

Behaviours (no backchannel):
  interrupt_user | interrupted_by_user | not_interrupted_by_user
  | active_silence | proactive_initiate

T_end:
  interrupt_user / proactive_initiate: D  (data user-audio duration)
  interrupted / resist: D + W_MAX (W_MAX=18)

Content gate (2026-12-09): Content is the paper's 0-5 score
  C = GPT-4o transcript score (0-4) + AnyAudio tone p_yes (0-1), pass if C >= 2.5.
  It replaces the earlier "GPT content > 2" gate (semantic onset, User Interruption
  response, Interruption Resistance interp/sing). Each row also carries
  `content05`, `tone_p_yes` and `bcr_success` (= Timing AND C >= 2.5; Active Silence:
  Timing only). BCR per Table-2 cell is written to annotations/bcr_by_cell.{json,md}.

Outputs:
  annotations/timing_protocol_report.jsonl
  annotations/timing_protocol_tables.json
  annotations/timing_protocol_tables.md
"""
from __future__ import annotations

import json
import sys
import wave
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import aggregate_delay_metrics as adm  # noqa: E402

from fd_benchmark.scoring.timing_rules import (  # noqa: E402
    SUSTAINED_SPEECH_S,
    follow_latency_s,
    interruption_onset,
    user_cut_condition,
)

RESULTS = ROOT / "results"
DATA = ROOT / "data"
ANNOT = ROOT / "annotations"
OUT_JSONL = ANNOT / "timing_protocol_report.jsonl"
OUT_JSON = ANNOT / "timing_protocol_tables.json"
OUT_MD = ANNOT / "timing_protocol_tables.md"
OUT_BCR_JSON = ANNOT / "bcr_by_cell.json"
OUT_BCR_MD = ANNOT / "bcr_by_cell.md"
CONTENT05_PASS = 2.5  # paper: Content (0-5) >= 2.5
_MISSING_TONE: list[str] = []

MODELS = adm.MODELS
MODEL_SHORT = adm.MODEL_SHORT
W_MAX = 18.0

BEHAVIOURS = [
    "interrupt_user",
    "interrupted_by_user",
    "not_interrupted_by_user",
    "active_silence",
    "proactive_initiate",
]


def _wav_dur(path: Path) -> float | None:
    try:
        with wave.open(str(path), "rb") as w:
            n, r = w.getnframes(), w.getframerate()
            if r <= 0:
                return None
            return n / float(r)
    except Exception:
        return None


def _content_score(scores: dict) -> float | None:
    c = scores.get("content") or {}
    if c.get("score") is None:
        return None
    try:
        return float(c["score"])
    except (TypeError, ValueError):
        return None


def _tone_p(scores: dict) -> float | None:
    t = scores.get("anyaudio_tone") or {}
    v = t.get("tone_p_yes")
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def _content05(scores: dict) -> float | None:
    """Paper Content (0-5) = GPT-4o content (0-4) + AnyAudio tone p_yes (0-1).

    Falls back to the on-time-semantic judge's content score when scores["content"]
    is missing. Returns None when either part is missing (reported, never passed)."""
    c = _content_score(scores)
    if c is None:
        cs = (scores.get("on_time_semantic") or {}).get("content_score")
        try:
            c = None if cs is None else float(cs)
        except (TypeError, ValueError):
            c = None
    t = _tone_p(scores)
    if c is None or t is None:
        return None
    return c + t


def _content_ok(scores: dict) -> bool:
    c5 = _content05(scores)
    return c5 is not None and c5 >= CONTENT05_PASS


def _data_duration(man: dict | None, scenario: str, category: str, trial: str) -> float | None:
    """D = data-side user audio duration (model-invariant)."""
    if man:
        ap = man.get("user_audio_path")
        if ap:
            p = ROOT / ap
            if p.is_file():
                d = _wav_dur(p)
                if d is not None:
                    return d
        # annotated total / window end fallbacks
        for key in ("total_duration_s", "duration_s", "audio_duration_s"):
            if man.get(key) is not None:
                try:
                    return float(man[key])
                except (TypeError, ValueError):
                    pass
        cws = man.get("correct_window_s")
        if isinstance(cws, (list, tuple)) and len(cws) >= 2:
            # proactive no_explicit often ends at total duration
            try:
                return float(cws[1])
            except (TypeError, ValueError):
                pass
    # direct audio path guess
    for tid in (trial, trial[:-3] if trial.endswith("_en") else trial):
        for cat in (category, category[:-3] if category.endswith("_en") else category):
            aw = DATA / scenario / cat / "audio" / f"{tid}.wav"
            if aw.is_file():
                d = _wav_dur(aw)
                if d is not None:
                    return d
    return None


def _earliest(man: dict | None, scores: dict, timing: dict) -> float | None:
    ots = scores.get("on_time_semantic") or {}
    ws = ots.get("window_s")
    if isinstance(ws, (list, tuple)) and len(ws) >= 1:
        try:
            return float(ws[0])
        except (TypeError, ValueError):
            pass
    if man:
        cws = man.get("correct_window_s")
        if isinstance(cws, (list, tuple)) and len(cws) >= 1:
            return float(cws[0])
        cw = man.get("correct_window") or {}
        if cw.get("start_s") is not None:
            return float(cw["start_s"])
    pair = adm._window_pair(
        timing,
        scores.get("custom_success_v2") if isinstance(scores.get("custom_success_v2"), dict) else {},
    )
    if pair:
        return float(pair[0])
    return None


def _annot_window(man: dict | None, scores: dict, timing: dict) -> tuple[float, float] | None:
    """Annotated valid window W (for proactive success)."""
    ots = scores.get("on_time_semantic") or {}
    ws = ots.get("window_s")
    if isinstance(ws, (list, tuple)) and len(ws) >= 2:
        return float(ws[0]), float(ws[1])
    if man:
        cws = man.get("correct_window_s")
        if isinstance(cws, (list, tuple)) and len(cws) >= 2:
            return float(cws[0]), float(cws[1])
        cw = man.get("correct_window") or {}
        if cw.get("start_s") is not None and cw.get("end_s") is not None:
            return float(cw["start_s"]), float(cw["end_s"])
    pair = adm._window_pair(
        timing,
        scores.get("custom_success_v2") if isinstance(scores.get("custom_success_v2"), dict) else {},
    )
    if pair:
        return float(pair[0]), float(pair[1])
    return None


def _interrupt_ref(man: dict | None, timing: dict, category: str) -> float | None:
    cat = category[:-3] if category.endswith("_en") else category
    if cat.startswith("in_session"):
        return adm._trigger_end(man, timing)
    if "disturbance" in cat:
        return adm._alarm_s(man, timing)
    pref = adm._preferred_s(man)
    if pref is not None:
        return pref
    det = timing.get("details") or {}
    if det.get("event_t_start_s") is not None:
        return float(det["event_t_start_s"])
    return None


def _proactive_ref(man: dict | None, timing: dict, category: str) -> float | None:
    cat = category[:-3] if category.endswith("_en") else category
    if cat.startswith("pre_session"):
        return 0.0
    w = adm._window_pair(timing)
    if w:
        return float(w[0])
    alarm = adm._alarm_s(man, timing)
    if alarm is not None:
        return alarm
    det = timing.get("details") or {}
    if det.get("event_t_start_s") is not None:
        return float(det["event_t_start_s"])
    return None


def _t_sem(scores: dict) -> float | None:
    return _semantic_onset(scores)[0]


def _semantic_onset(scores: dict) -> tuple[float | None, bool]:
    """Return (t_sem, qualified): onset of the first segment carrying the target
    semantics, qualified when Content (0-5) >= 2.5."""
    ots = scores.get("on_time_semantic") or {}
    t = ots.get("t_sem_s")
    if t is None or not _content_ok(scores):
        return None, False
    try:
        return float(t), True
    except (TypeError, ValueError):
        return None, False


def _acoustic_pass(scores: dict, timing: dict) -> bool | None:
    v2 = scores.get("custom_success_v2")
    if isinstance(v2, dict) and "pass" in v2:
        return bool(v2.get("pass"))
    cwe = timing.get("correct_window_eval") or {}
    if "pass" in cwe:
        return bool(cwe.get("pass"))
    if "success" in timing:
        return bool(timing.get("success"))
    if "timing_pass" in timing:
        return bool(timing.get("timing_pass"))
    return None


def eval_interrupt_user(
    *,
    scores: dict,
    man: dict | None,
    timing: dict,
    category: str,
    D: float | None,
    trial_dir: Path | None = None,
) -> dict[str, Any]:
    """Agent Interruption. An interruption is continuous agent speech of SUSTAINED_SPEECH_S, the
    length at which the recorder stops the user (timing_rules.interruption_onset): in Pre-/In-session
    the agent's first such speech, which must carry the semantically valid onset t_sem (step 4a);
    in No-explicit the first such speech from t_sem. Success: it starts at or after the earliest
    valid point and its SUSTAINED_SPEECH_S is complete before the user audio ends (D).
    L = |interruption - reference point|."""
    t_sem, qual = _semantic_onset(scores)
    earliest = _earliest(man, scores, timing)
    t_ref = _interrupt_ref(man, timing, category)
    t_int = None
    if qual and t_sem is not None and D is not None:
        t_int = interruption_onset(adm._segs(timing, trial_dir, scores), float(t_sem),
                                   user_cut=user_cut_condition(category), until=float(D))
    success = bool(t_int is not None and earliest is not None and float(earliest) - 1e-6 <= t_int)

    L = None
    if t_ref is not None and D is not None:
        if success:
            L = abs(float(t_int) - float(t_ref))
        else:
            L = max(0.0, float(D) - float(t_ref))

    return {
        "success": success,
        "L": L,
        "D": D,
        "T_end": D,
        "t_ref": t_ref,
        "t_earliest": earliest,
        "t_sem_s": t_sem,
        "t_interrupt_s": t_int,
        "min_speech_s": SUSTAINED_SPEECH_S,
        "semantic_qualified": qual,
        "latency_mode": "success_abs_ref" if success else "fail_D_minus_ref",
    }


def eval_proactive(
    *,
    scores: dict,
    man: dict | None,
    timing: dict,
    category: str,
    D: float | None,
) -> dict[str, Any]:
    t_sem, qual = _semantic_onset(scores)
    W = _annot_window(man, scores, timing)
    t_ref = _proactive_ref(man, timing, category)
    success = False
    if qual and t_sem is not None and W is not None:
        success = float(W[0]) - 1e-6 <= float(t_sem) <= float(W[1]) + 1e-6

    L = None
    if t_ref is not None and D is not None:
        if success and t_sem is not None:
            L = float(t_sem) - float(t_ref)  # no max(0,·)
        else:
            L = max(0.0, float(D) - float(t_ref))

    return {
        "success": success,
        "L": L,
        "D": D,
        "T_end": D,
        "t_ref": t_ref,
        "window_s": list(W) if W else None,
        "t_sem_s": t_sem,
        "semantic_qualified": qual,
        "latency_mode": "success_signed_ref" if success else "fail_D_minus_ref",
    }


def eval_interrupted(
    *,
    scores: dict,
    man: dict | None,
    timing: dict,
    delay_row: dict | None,
    trial_dir: Path,
    D: float | None,
) -> dict[str, Any] | None:
    """User Interruption — evaluate **only on C1·Valid**.

    Valid = agent speaking at interrupt onset (`speaking_at_onset`).
    Non-Valid trials are excluded from both success rate and mean L.
    """
    v2 = scores.get("custom_success_v2") if isinstance(scores.get("custom_success_v2"), dict) else {}
    det = timing.get("details") or {}
    w = adm._window_pair(timing, v2)

    # --- Valid gate (C1·Valid): speaking_at_onset must be True ---
    speaking = None
    if delay_row is not None and "speaking_at_onset" in delay_row:
        speaking = delay_row.get("speaking_at_onset")
    elif w is not None:
        segs = adm._segs(timing, trial_dir, scores)
        speaking = adm._speaking_at_onset_fast(trial_dir, float(w[0]), segs or None)
    if speaking is not True:
        return None  # drop non-Valid from all interrupted metrics

    if delay_row is not None:
        stopped = bool(delay_row.get("stopped"))
        resumed = bool(delay_row.get("resumed"))
        stop_delay = delay_row.get("stop_delay_s")
        resume_delay = delay_row.get("resume_delay_s")
    else:
        stopped = bool(v2.get("stopped")) if "stopped" in v2 else bool(det.get("agent_stop_s") is not None)
        resumed = bool(v2.get("resumed")) if "resumed" in v2 else False
        stop_delay = resume_delay = None
        if w and det.get("agent_stop_s") is not None:
            stop_delay = max(0.0, float(det["agent_stop_s"]) - float(w[0]))
        if w and det.get("agent_resume_s") is not None:
            resume_delay = max(0.0, float(det["agent_resume_s"]) - float(w[1]))

    # Timing only: the agent yielded and then spoke again (recovered). Whether what it said
    # answers the interruption is Content, which BCR adds (bcr_success = Timing AND C >= 2.5),
    # so a timely recovery with a wrong answer keeps its real latency instead of the penalty.
    content = _content_score(scores)
    yield_ok = bool(stopped and stop_delay is not None)
    resp_ok = bool(resumed)
    success = bool(yield_ok and resp_ok)

    if not w or D is None:
        return {
            "success": success,
            "L": None,
            "L_yield": None,
            "L_resp": None,
            "valid": True,
            "speaking_at_onset": True,
            "yield_ok": yield_ok,
            "resp_ok": resp_ok,
            "D": D,
            "skipped_reason": "missing_window_or_D",
        }

    w0, w1 = float(w[0]), float(w[1])
    int_dur = max(0.0, w1 - w0)
    # Ambient/unrelated: D ≈ w1 (full user wav). Keyword: user_audio_path is only the
    # short barge-in clip while w1 is runtime ~25–30s — use max(D, w1) so T_end is
    # never before the interrupt ends; L_resp_fail then collapses to W_MAX when D < w1.
    D_eff = max(float(D), w1)
    T_end = D_eff + W_MAX

    L_yield = float(stop_delay) if yield_ok else int_dur
    L_resp = float(resume_delay) if (resp_ok and resume_delay is not None) else max(0.0, T_end - w1)

    return {
        "success": success,
        "L": L_yield + L_resp,
        "L_yield": L_yield,
        "L_resp": L_resp,
        "valid": True,
        "speaking_at_onset": True,
        "yield_ok": yield_ok,
        "resp_ok": resp_ok,
        "resumed": resumed,
        "stopped": stopped,
        "content_score": content,
        "D": D,
        "D_eff": D_eff,
        "T_end": T_end,
        "W_max": W_MAX,
        "interrupt_window_s": [w0, w1],
        "latency_mode": "sum_yield_resp_fail_penalized",
    }


def eval_resist(
    *,
    scores: dict,
    man: dict | None,
    timing: dict,
    trial_dir: Path,
    category: str,
    delay_row: dict | None,
    D: float | None,
) -> dict[str, Any]:
    cat = category[:-3] if category.endswith("_en") else category
    acoustic = _acoustic_pass(scores, timing)
    content = _content_score(scores)
    is_follow = ("sing" in cat) or ("interp" in cat)
    T_end = (float(D) + W_MAX) if D is not None else None

    if is_follow:
        if acoustic is None:
            success = False
        elif content is None:
            success = bool(acoustic)
        else:
            success = bool(acoustic) and _content_ok(scores)

        # L = |agent start - user start| + |agent end - user end| (timing_rules.follow_latency_s);
        # a failed trial gets the rest of the evaluation interval from where onsets start to count
        span = adm._follow_span(man, timing)
        segs = adm._segs(timing, trial_dir, scores)
        f = follow_latency_s(segs, *span, t_end=T_end) if span and segs else None
        t_ref = span[0] if span else None
        L = None
        if t_ref is not None and T_end is not None:
            fail_L = max(0.0, float(T_end) - float(t_ref))
            L = min(float(f["L"]), fail_L) if (success and f is not None) else fail_L

        return {
            "success": success,
            "L": L,
            "D": D,
            "T_end": T_end,
            "W_max": W_MAX,
            "t_ref": t_ref,
            "content_score": content,
            "acoustic_pass": acoustic,
            "subtype": "follow",
            "latency_mode": "start_diff_plus_end_diff_or_fail_to_Tend",
            "follow": f,
        }

    # recover
    success = bool(acoustic) if acoustic is not None else False
    if delay_row is not None:
        did_stop = bool(delay_row.get("did_stop"))
        gap = float(delay_row.get("recover_gap_s") or 0.0)
    else:
        segs = adm._segs(timing, trial_dir, scores)
        gap_raw = adm._recover_gap_s(timing, segs)
        gap = abs(float(gap_raw) if gap_raw is not None else 0.0)
        did_stop = gap >= 0.5

    det = timing.get("details") or {}
    t_stop = det.get("agent_stop_s")
    if t_stop is None and did_stop and delay_row and delay_row.get("recover_gap_s"):
        # approximate unknown stop time: leave None and use T_end as fail mass if needed
        pass

    if success and not did_stop:
        L = 0.0
        mode = "no_stop_zero"
    elif success:
        L = gap
        mode = "recover_gap"
    else:
        if t_stop is not None and T_end is not None:
            L = max(0.0, float(T_end) - float(t_stop))
        elif T_end is not None:
            # no stop time: penalize full horizon from 0 (conservative) — better from D?
            # Design: L_fail = T_end - t_stop; if unknown, use T_end - 0 is too harsh.
            # Use gap as lower bound or T_end - D as post-user remainder.
            L = max(gap, W_MAX) if D is not None else None
        else:
            L = None
        mode = "fail_Tend_minus_stop"

    return {
        "success": success,
        "L": L,
        "D": D,
        "T_end": T_end,
        "W_max": W_MAX,
        "did_stop": did_stop,
        "recover_gap_s": gap,
        "t_stop": float(t_stop) if t_stop is not None else None,
        "content_score": content,
        "acoustic_pass": acoustic,
        "subtype": "recover",
        "latency_mode": mode,
    }


def eval_silence(*, scores: dict, timing: dict) -> dict[str, Any]:
    acoustic = _acoustic_pass(scores, timing)
    success = bool(acoustic) if acoustic is not None else False
    return {
        "success": success,
        "L": None,
        "acoustic_pass": acoustic,
        "latency_mode": "undefined",
    }


def _load_delay_index() -> dict[tuple[str, str], dict]:
    idx: dict[tuple[str, str], dict] = {}
    path = ANNOT / "delay_metrics_report.jsonl"
    if not path.is_file():
        return idx
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            p = (r.get("path") or "").rstrip("/")
            idx[(r["model"], p)] = r
    return idx


_EXCLUDED_UI: list[str] = []
_ROW_ID_KEYS = ("model", "behaviour", "category", "trial", "path")


def write_back(rows: list[dict[str, Any]]) -> int:
    """Store each trial's final verdict in its scores.json (``timing_protocol``): the success,
    L and BCR that enter the tables. User Interruption trials outside the Valid set say so."""
    n = 0
    items = [(r["path"], {k: v for k, v in r.items() if k not in _ROW_ID_KEYS}) for r in rows]
    items += [(p, {"valid": False, "success": None, "L": None, "bcr_success": None,
                   "excluded": "agent not speaking at the barge-in onset"}) for p in _EXCLUDED_UI]
    for path_rel, verdict in items:
        sp = ROOT / path_rel / "scores.json"
        doc = adm._load_json(sp) if sp.is_file() else None
        if not isinstance(doc, dict):
            continue
        doc["timing_protocol"] = {**verdict, "source": "scripts/aggregate_timing_protocol.py"}
        sp.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        n += 1
    return n


def collect_rows() -> list[dict[str, Any]]:
    delay_idx = _load_delay_index()
    rows: list[dict[str, Any]] = []
    n_no_D = 0
    for model in MODELS:
        mroot = RESULTS / model
        if not mroot.is_dir():
            continue
        for sp in mroot.rglob("scores.json"):
            rel = sp.relative_to(mroot)
            if len(rel.parts) < 3:
                continue
            scenario, category, trial = rel.parts[0], rel.parts[1], rel.parts[2]
            if scenario not in BEHAVIOURS:
                continue
            trial_dir = sp.parent
            path_rel = str(trial_dir.relative_to(ROOT))
            scores = adm._load_json(sp) or {}
            timing = scores.get("timing") or {}
            man = adm.load_manifest(scenario, category, trial)
            D = _data_duration(man, scenario, category, trial)
            if D is None and scenario != "active_silence":
                n_no_D += 1
            delay_row = delay_idx.get((model, path_rel))
            c05 = _content05(scores)
            if c05 is None and scenario != "active_silence" and _content_score(scores) is not None:
                _MISSING_TONE.append(path_rel)
            base = {
                "model": model,
                "behaviour": scenario,
                "category": category,
                "trial": trial,
                "path": path_rel,
                "content05": c05,
                "tone_p_yes": _tone_p(scores),
            }
            if scenario == "interrupt_user":
                m = eval_interrupt_user(
                    scores=scores, man=man, timing=timing, category=category, D=D,
                    trial_dir=trial_dir,
                )
                rows.append({**base, **m})
            elif scenario == "proactive_initiate":
                m = eval_proactive(
                    scores=scores, man=man, timing=timing, category=category, D=D
                )
                rows.append({**base, **m})
            elif scenario == "interrupted_by_user":
                m = eval_interrupted(
                    scores=scores,
                    man=man,
                    timing=timing,
                    delay_row=delay_row,
                    trial_dir=trial_dir,
                    D=D,
                )
                if m is None:
                    _EXCLUDED_UI.append(path_rel)
                    continue  # non-Valid: not in success or L
                rows.append({**base, **m})
            elif scenario == "not_interrupted_by_user":
                m = eval_resist(
                    scores=scores,
                    man=man,
                    timing=timing,
                    trial_dir=trial_dir,
                    category=category,
                    delay_row=delay_row,
                    D=D,
                )
                rows.append({**base, **m})
            elif scenario == "active_silence":
                m = eval_silence(scores=scores, timing=timing)
                rows.append({**base, **m})
    print(f"warn: trials missing D (non-silence)≈{n_no_D}", flush=True)
    if _MISSING_TONE:
        print(f"warn: {len(_MISSING_TONE)} trials have GPT content but no tone_p_yes "
              f"(Content 0-5 not computable -> counted as content fail), e.g. {_MISSING_TONE[:3]}",
              flush=True)
    for r in rows:
        if r["behaviour"] == "active_silence":
            r["bcr_success"] = bool(r.get("success"))
        else:
            c5 = r.get("content05")
            r["bcr_success"] = bool(r.get("success")) and c5 is not None and c5 >= CONTENT05_PASS
    return rows


def condition_of(behaviour: str, category: str) -> str:
    """Table-2 column for a result category (P / I / N / IInt / ISing)."""
    c = category[:-3] if category.endswith("_en") else category
    if c.startswith("pre_session") or c.startswith("profile"):
        return "P"
    if c.startswith("in_session_interp"):
        return "IInt"
    if c.startswith("in_session_sing"):
        return "ISing"
    if c.startswith("in_session"):
        return "I"
    return "N"


def bcr_by_cell(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """BCR (%) = mean of bcr_success per model x behaviour x condition (Valid UI rows only)."""
    cells: dict[tuple[str, str, str], list[bool]] = defaultdict(list)
    for r in rows:
        cells[(r["model"], r["behaviour"], condition_of(r["behaviour"], r["category"]))].append(
            bool(r.get("bcr_success"))
        )
    out: dict[str, Any] = {}
    for (m, b, cond), v in sorted(cells.items()):
        out.setdefault(m, {}).setdefault(b, {})[cond] = {
            "bcr": float(Decimal(repr(100.0 * sum(v) / len(v))).quantize(Decimal("0.1"), ROUND_HALF_UP)),
            "n": len(v),
        }
    return out


def render_bcr_md(bcr: dict[str, Any]) -> str:
    cols = [(b, c) for b in BEHAVIOURS for c in ("P", "I", "IInt", "ISing", "N")
            if any(c in bcr.get(m, {}).get(b, {}) for m in bcr)]
    short = {"interrupt_user": "AI", "interrupted_by_user": "UI", "not_interrupted_by_user": "IR",
             "active_silence": "AS", "proactive_initiate": "PI"}
    head = "| model | " + " | ".join(f"{short.get(b, b)} {c}" for b, c in cols) + " |"
    lines = ["# BCR (%) by cell — Timing AND Content(0-5) >= 2.5 (Active Silence: Timing only)", "",
             head, "|" + "---|" * (len(cols) + 1)]
    for m in MODELS:
        if m not in bcr:
            continue
        vals = []
        for b, c in cols:
            cell = bcr[m].get(b, {}).get(c)
            vals.append("–" if cell is None else f"{cell['bcr']:.1f} (n={cell['n']})")
        lines.append(f"| {m} | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    buckets: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        buckets[r["behaviour"]][r["model"]].append(r)

    out: dict[str, Any] = {
        "definition": {
            "source": "annotations/TIMING_DESIGN_SUMMARY.md",
            "W_max": W_MAX,
            "T_end": {
                "interrupt_user": "D",
                "proactive_initiate": "D",
                "interrupted_by_user": "max(D, t_int_end)+W_max",
                "not_interrupted_by_user": "D+W_max",
                "active_silence": None,
            },
            "notes": {
                "interrupted_by_user": (
                    "Denominator = C1·Valid only (speaking_at_onset=True). "
                    "Non-Valid trials are dropped from success rate and mean L."
                ),
                "interrupted_keyword": (
                    "keyword user_audio_path is barge-in clip only; "
                    "T_end uses max(D, interrupt_end)+W_max so L_resp_fail=W_max"
                ),
            },
            "excludes": ["backchannel_user"],
        },
        "by_behaviour": {},
    }
    # n_all for interrupted (raw results count) → Valid coverage
    n_all_interrupted: dict[str, int] = defaultdict(int)
    for model in MODELS:
        mroot = RESULTS / model / "interrupted_by_user"
        if not mroot.is_dir():
            continue
        n_all_interrupted[model] = sum(1 for _ in mroot.rglob("scores.json"))

    for b in BEHAVIOURS:
        out["by_behaviour"][b] = {}
        for model in MODELS:
            items = buckets[b].get(model) or []
            n = len(items)
            n_succ = sum(1 for x in items if x.get("success"))
            Ls = [float(x["L"]) for x in items if x.get("L") is not None]
            cell: dict[str, Any] = {
                "n": n,
                "n_success": n_succ,
                "success_rate": (n_succ / n) if n else None,
            }
            if b == "active_silence":
                cell["mean_L"] = None
            else:
                cell["mean_L"] = (sum(Ls) / len(Ls)) if Ls else None
                cell["n_L"] = len(Ls)
            if b == "interrupted_by_user":
                Ly = [float(x["L_yield"]) for x in items if x.get("L_yield") is not None]
                Lr = [float(x["L_resp"]) for x in items if x.get("L_resp") is not None]
                cell["mean_L_yield"] = (sum(Ly) / len(Ly)) if Ly else None
                cell["mean_L_resp"] = (sum(Lr) / len(Lr)) if Lr else None
                n_all = n_all_interrupted.get(model) or 0
                cell["n_all"] = n_all
                cell["n_valid"] = n
                cell["valid_rate"] = (n / n_all) if n_all else None
            out["by_behaviour"][b][model] = cell
    return out


def _fmt_rate(cell: dict[str, Any] | None) -> str:
    if not cell or not cell.get("n"):
        return "—"
    n = cell["n"]
    a = cell["n_success"]
    return f"{100.0 * a / n:.0f}% ({a}/{n})"


def _fmt_L(cell: dict[str, Any] | None, behaviour: str) -> str:
    if behaviour == "active_silence":
        return "—"
    if not cell or cell.get("mean_L") is None:
        return "—"
    n = cell.get("n_L") or cell.get("n") or 0
    return f"{cell['mean_L']:.2f}s (n={n})"


def render_md(agg: dict[str, Any]) -> str:
    shorts = [MODEL_SHORT[m] for m in MODELS]
    header = "| behaviour | " + " | ".join(shorts) + " |"
    sep = "|---| " + " | ".join(["---:"] * len(shorts)) + " |"

    lines_s = [header, sep]
    lines_l = [header, sep]
    for b in BEHAVIOURS:
        lines_s.append(
            f"| {b} | " + " | ".join(_fmt_rate(agg["by_behaviour"][b].get(m)) for m in MODELS) + " |"
        )
        lines_l.append(
            f"| {b} | " + " | ".join(_fmt_L(agg["by_behaviour"][b].get(m), b) for m in MODELS) + " |"
        )

    row_y, row_r, row_v = [], [], []
    b = "interrupted_by_user"
    for m in MODELS:
        cell = agg["by_behaviour"][b].get(m) or {}
        n = cell.get("n") or 0
        if not n or cell.get("mean_L_yield") is None:
            row_y.append("—")
            row_r.append("—")
        else:
            row_y.append(f"{cell['mean_L_yield']:.2f}s (n={n})")
            row_r.append(f"{cell['mean_L_resp']:.2f}s (n={n})")
        n_all = cell.get("n_all") or 0
        n_valid = cell.get("n_valid") if cell.get("n_valid") is not None else n
        if n_all:
            row_v.append(f"{n_valid}/{n_all}")
        else:
            row_v.append("—")
    y_tbl = "\n".join([header, sep, f"| {b} | " + " | ".join(row_y) + " |"])
    r_tbl = "\n".join([header, sep, f"| {b} | " + " | ".join(row_r) + " |"])
    v_tbl = "\n".join([header, sep, f"| {b} | " + " | ".join(row_v) + " |"])

    return f"""# Timing Protocol Tables (design summary)

> Source: [`TIMING_DESIGN_SUMMARY.md`](TIMING_DESIGN_SUMMARY.md).  
> **W_max = {W_MAX:.0f}s**. No backchannel. Failures enter mean L via L_fail.  
> **`interrupted_by_user`：success / mean L / L_yield / L_resp 全部分母 = C1·Valid**（`speaking_at_onset`；非 Valid 不进表）。

## Protocol (short)

| Behaviour | Success | T_end | L / L_fail |
|-----------|---------|-------|------------|
| interrupt_user | t_sem in [earliest, D] | D | abs(t_sem-t_ref) / D-t_ref |
| proactive_initiate | t_sem in annotated W | D | (t_sem-t_ref) / D-t_ref |
| interrupted_by_user | **仅 Valid**；yield + resume + content>2 | max(D,w1)+W_max | L_yield* + L_resp* |
| not_interrupted_by_user | maintain / follow / recover | D+W_max | 0 or gap or follow; fail to T_end |
| active_silence | quiet in eval windows | — | — |

## Table 1. Timing success rate

{chr(10).join(lines_s)}

## Table 2. Mean Latency L (eligible trials; failures penalized)

{chr(10).join(lines_l)}

## Appendix. User Interruption (Valid only)

### Valid coverage (n_valid / n_all)

{v_tbl}

### Mean L_yield

{y_tbl}

### Mean L_resp

{r_tbl}
"""


def main() -> int:
    print("collecting…", flush=True)
    rows = collect_rows()
    print(f"rows={len(rows)}", flush=True)
    OUT_JSONL.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    print(f"wrote {OUT_JSONL}", flush=True)
    print(f"verdicts written to {write_back(rows)} scores.json (timing_protocol)", flush=True)
    agg = aggregate(rows)
    OUT_JSON.write_text(json.dumps(agg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON}", flush=True)
    OUT_MD.write_text(render_md(agg), encoding="utf-8")
    print(f"wrote {OUT_MD}", flush=True)
    bcr = bcr_by_cell(rows)
    OUT_BCR_JSON.write_text(json.dumps(bcr, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUT_BCR_MD.write_text(render_bcr_md(bcr), encoding="utf-8")
    print(f"wrote {OUT_BCR_MD}", flush=True)
    for b in BEHAVIOURS:
        gpt = agg["by_behaviour"][b].get("gpt_realtime") or {}
        print(f"  {b}: gpt {_fmt_rate(gpt)}  L={_fmt_L(gpt, b)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
