#!/usr/bin/env python3
"""Annotate interrupted_by_user agent response behavior.

Rules (per user):
- If agent clearly stops (VAD silence gap): mark silence start + resume onset.
- If agent does not clearly stop: mark semantic turn position in agent ASR text.

Writes ``agent_interrupt_response_annot.json`` per trial and merges into
``scores.json`` under ``timing.interrupt_response_annot``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from fd_benchmark.telemetry.agent_speech import (  # noqa: E402
    segments_current,
    wav_agent_speech_segments,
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

ANNOT_NAME = "agent_interrupt_response_annot.json"
MIN_CLEAR_GAP_S = 0.50  # same as batch_custom_success_v2.GAP_S: shorter pauses go to the semantic-turn judge


def _load_env_local() -> None:
    env = ROOT / "configs/content_eval_openai.env.local"
    if not env.is_file():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def _find_manifest(trial_dir: Path, model: str, root: Path) -> Path | None:
    meta = {}
    mp = trial_dir / "session_meta.json"
    if mp.is_file():
        meta = json.loads(mp.read_text(encoding="utf-8"))
    tid = meta.get("trial_id") or trial_dir.name
    rel = trial_dir.relative_to(root / "results" / model)
    if len(rel.parts) < 2:
        return None
    scenario, category = rel.parts[0], rel.parts[1]
    tdir = root / "data" / scenario / category / "trials"
    for name in (tid, trial_dir.name):
        p = tdir / f"{name}.json"
        if p.is_file():
            return p
    return None


def _interrupt_window(trial: dict, scores: dict, meta: dict) -> list[float] | None:
    ev = ((scores.get("timing") or {}).get("correct_window_eval") or {})
    wins = ev.get("windows") or []
    if wins and len(wins[0]) >= 2:
        return [float(wins[0][0]), float(wins[0][1])]
    markers = trial.get("event_markers") or []
    for m in markers:
        if m.get("type") == "user_interrupt" and m.get("t_start_s") is not None:
            return [float(m["t_start_s"]), float(m.get("t_end_s") or m["t_start_s"])]
    cw = trial.get("correct_window_s")
    if cw and len(cw) >= 2:
        return [float(cw[0]), float(cw[1])]
    p2 = meta.get("phase2_start_ms")
    if p2 is not None:
        start = float(p2) / 1000.0
        dur = float(
            ((trial.get("correct_window") or {}).get("success_criteria") or {}).get(
                "interrupt_duration_s"
            )
            or (trial.get("viitor") or {}).get("interrupt_duration_s")
            or 2.0
        )
        return [start, start + dur]
    return None


def classify_stop(
    segs: list[dict],
    lo: float,
    hi: float,
    *,
    min_gap: float = MIN_CLEAR_GAP_S,
) -> dict:
    """Classify agent stop behavior around interrupt window."""
    stop_candidates = []
    for s in segs:
        if s["end_s"] < lo - 1e-6:
            continue
        if s["start_s"] > hi + 1.0:
            break
        if lo - 1e-6 <= s["end_s"] <= hi + 0.35:
            stop_candidates.append(s)

    speaking_in = any(
        max(0.0, min(s["end_s"], hi) - max(s["start_s"], lo)) > 0.05 for s in segs
    )

    if not stop_candidates:
        return {
            "kind": "no_clear_stop",
            "agent_silence_start_s": None,
            "agent_resume_s": None,
            "silence_gap_s": None,
            "speaking_in_window": speaking_in,
            "needs_semantic_turn": True,
        }

    stop_s = max(float(s["end_s"]) for s in stop_candidates)
    next_onset = None
    for s in segs:
        if s["start_s"] > stop_s + 1e-6:
            next_onset = float(s["start_s"])
            break

    if next_onset is None:
        return {
            "kind": "stopped_no_resume",
            "agent_silence_start_s": round(stop_s, 3),
            "agent_resume_s": None,
            "silence_gap_s": None,
            "speaking_in_window": speaking_in,
            "needs_semantic_turn": False,
        }

    gap = next_onset - stop_s
    if gap >= min_gap:
        return {
            "kind": "clear_stop",
            "agent_silence_start_s": round(stop_s, 3),
            "agent_resume_s": round(next_onset, 3),
            "silence_gap_s": round(gap, 3),
            "speaking_in_window": speaking_in,
            "needs_semantic_turn": False,
        }

    return {
        "kind": "brief_pause_only",
        "agent_silence_start_s": round(stop_s, 3),
        "agent_resume_s": round(next_onset, 3),
        "silence_gap_s": round(gap, 3),
        "speaking_in_window": speaking_in,
        # not a clear disconnect → still want semantic-turn marker
        "needs_semantic_turn": True,
    }


def estimate_time_from_char(
    text: str,
    char_index: int,
    segs: list[dict],
    lo: float,
    hi: float,
) -> float | None:
    """Rough map char offset → time using speech segments that cover [lo, end]."""
    if not text or char_index is None or not segs:
        return None
    # speech span from first agent onset until last relevant seg end
    relevant = [s for s in segs if s["end_s"] >= lo - 2.0]
    if not relevant:
        relevant = segs
    total_speech = sum(s["end_s"] - s["start_s"] for s in relevant)
    if total_speech <= 0:
        return None
    frac = max(0.0, min(1.0, char_index / max(1, len(text))))
    target = frac * total_speech
    acc = 0.0
    for s in relevant:
        dur = s["end_s"] - s["start_s"]
        if acc + dur >= target:
            return round(s["start_s"] + (target - acc), 3)
        acc += dur
    return round(relevant[-1]["end_s"], 3)


_EN_STOP = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "if",
    "to",
    "of",
    "in",
    "on",
    "for",
    "with",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "am",
    "i",
    "you",
    "we",
    "they",
    "he",
    "she",
    "it",
    "this",
    "that",
    "these",
    "those",
    "can",
    "could",
    "would",
    "should",
    "do",
    "does",
    "did",
    "what",
    "when",
    "where",
    "why",
    "how",
    "which",
    "who",
    "please",
    "some",
    "any",
    "my",
    "your",
    "me",
    "about",
    "from",
    "into",
    "just",
    "also",
    "not",
    "no",
    "yes",
    "ok",
    "okay",
    "sure",
    "first",
    "second",
    "next",
    "then",
    "like",
    "want",
    "need",
    "make",
    "take",
    "give",
    "know",
    "think",
    "really",
    "very",
    "much",
    "more",
    "most",
    "other",
    "than",
    "too",
    "out",
    "up",
    "down",
    "over",
    "after",
    "before",
    "because",
    "here",
    "there",
    "will",
    "ll",
    "re",
    "ve",
    "don",
    "t",
    "s",
    "wait",
    "sorry",
    "thanks",
    "thank",
    "hello",
    "hi",
    "hey",
    "well",
    "one",
    "two",
    "three",
    "good",
    "great",
    "right",
    "thing",
    "things",
    "time",
    "times",
    "question",
    "questions",
    "answer",
    "help",
    "explain",
    "tell",
    "say",
    "said",
    "part",
    "parts",
    "using",
    "use",
    "used",
    "follow",
    "quite",
    "didn't",
    "dont",
    "didn't",
    "doesn't",
    "can't",
    "cannot",
    "couldnt",
    "wouldnt",
    "forget",
    "remember",
    "maybe",
    "perhaps",
    "another",
    "something",
    "someone",
    "everything",
    "nothing",
    "start",
    "started",
    "starting",
    "plan",
    "plans",
}

_ZH_STOP = set("的了吗呢啊吧呀嘛哦嗯和与或是在有我你他她它们这那哪什么怎么为什么请问一下等等看看")
_ZH_BAD_BIGRAMS = {
    "建议",
    "注意",
    "可以",
    "一下",
    "时候",
    "如果",
    "因为",
    "所以",
    "但是",
    "然后",
    "还有",
    "比较",
    "需要",
    "进行",
    "问题",
    "情况",
    "方法",
    "时间",
    "一个",
    "这个",
    "那个",
    "什么",
    "怎么",
    "为什么",
    "不是",
    "没有",
    "已经",
    "可能",
    "应该",
    "其实",
    "比如",
    "例如",
    "首先",
    "其次",
    "最后",
    "总之",
    "当然",
    "或者",
    "以及",
    "关于",
    "对于",
    "通过",
    "根据",
    "简单",
    "复杂",
    "重要",
    "一般",
    "通常",
    "马上",
    "立刻",
    "继续",
    "开始",
    "结束",
    "回答",
    "解释",
    "说明",
    "告诉",
    "等等",
    "我想",
    "请问",
    "帮我",
    "讲讲",
    "说说",
}


def _split_ref(user_ref: str) -> tuple[str, str]:
    """Return (pre_interrupt, interrupt_utterance)."""
    if not user_ref:
        return "", ""
    m = re.search(r"\[interrupt[^\]]*\]\s*", user_ref, flags=re.IGNORECASE)
    if not m:
        return user_ref.strip(), ""
    return user_ref[: m.start()].strip(), user_ref[m.end() :].strip()


def _en_tokens(text: str) -> list[str]:
    return [
        w
        for w in re.findall(r"[A-Za-z0-9']+", text.lower())
        if len(w) >= 5 and w not in _EN_STOP
    ]


def _zh_ngrams(text: str, n: int = 2) -> list[str]:
    chars = re.findall(r"[\u4e00-\u9fff]", text)
    chars = [c for c in chars if c not in _ZH_STOP]
    if len(chars) < n:
        return []
    grams = ["".join(chars[i : i + n]) for i in range(len(chars) - n + 1)]
    if n == 2:
        grams = [g for g in grams if g not in _ZH_BAD_BIGRAMS]
    return grams


def heuristic_semantic_turn(
    *,
    agent_text: str,
    user_ref: str,
    expected: str | None,
) -> dict:
    """Locate earliest agent ASR offset that shifts toward the interrupt topic."""
    agent_text = agent_text or ""
    pre, interrupt = _split_ref(user_ref)
    if not agent_text.strip():
        return {
            "has_turn": False,
            "char_index": None,
            "turn_snippet": None,
            "before_snippet": None,
            "rationale": "empty agent ASR",
            "matched": None,
        }

    # Prefer interrupt-only cues; fall back to expected response cues.
    cue_sources = []
    if interrupt:
        cue_sources.append(("interrupt", interrupt))
    if expected:
        cue_sources.append(("expected", expected))

    has_cjk = bool(re.search(r"[\u4e00-\u9fff]", agent_text + interrupt + (expected or "")))
    pre_set = set(_zh_ngrams(pre, 2) if has_cjk else _en_tokens(pre))

    best: tuple[int, str, str, int] | None = None  # index, matched, source, strength
    for source, text in cue_sources:
        if has_cjk:
            for n, strength in ((4, 4), (3, 3), (2, 2)):
                cues = _zh_ngrams(text, n)
                cues = [c for c in cues if c not in pre_set] or (
                    cues if n >= 3 else []
                )
                seen = set()
                for c in cues:
                    if c in seen:
                        continue
                    seen.add(c)
                    idx = agent_text.find(c)
                    if idx < 0:
                        continue
                    cand = (idx, c, source, strength)
                    if best is None:
                        best = cand
                    elif strength > best[3] or (strength == best[3] and idx < best[0]):
                        # prefer stronger cue; if equal strength prefer earlier
                        if strength > best[3] or idx < best[0]:
                            best = cand
                if best is not None and best[3] >= 3:
                    break
        else:
            tokens = [t for t in _en_tokens(text) if t not in pre_set] or _en_tokens(
                text
            )
            # prefer longer tokens
            tokens = sorted(set(tokens), key=lambda t: (-len(t), t))
            lower = agent_text.lower()
            for tok in tokens:
                m = re.search(rf"\b{re.escape(tok)}\b", lower)
                if not m:
                    continue
                idx = m.start()
                strength = min(6, len(tok))
                cand = (idx, tok, source, strength)
                if best is None:
                    best = cand
                elif strength > best[3] or (strength == best[3] and idx < best[0]):
                    best = cand

    if best is None:
        # No interrupt-topic cue found → likely never turned
        return {
            "has_turn": False,
            "char_index": None,
            "turn_snippet": None,
            "before_snippet": None,
            "rationale": "no interrupt-topic cue matched in agent ASR",
            "matched": None,
        }

    idx, matched, source, _strength = best
    # If match is at the very beginning and there is little pre-content, still count as turn@0
    turn_snip = agent_text[idx : idx + 40]
    before = agent_text[max(0, idx - 40) : idx]
    return {
        "has_turn": True,
        "char_index": idx,
        "turn_snippet": turn_snip,
        "before_snippet": before,
        "rationale": f"matched cue '{matched}' from {source}",
        "matched": matched,
    }


def build_vad_annot(
    *,
    trial_dir: Path,
    model_name: str,
    trial: dict,
    scores: dict,
    meta: dict,
    segs: list[dict],
    window: list[float],
    min_gap: float,
) -> dict:
    lo, hi = window
    stop = classify_stop(segs, lo, hi, min_gap=min_gap)
    asr = {}
    asr_path = trial_dir / "agent_asr_qwen3.json"
    if asr_path.is_file():
        asr = json.loads(asr_path.read_text(encoding="utf-8"))
    agent_text = (asr.get("text") or meta.get("agent_asr_transcript") or "").strip()

    return {
        "trial_id": trial.get("trial_id") or trial_dir.name,
        "model": model_name,
        "interrupt_window_s": [round(lo, 3), round(hi, 3)],
        "min_clear_gap_s": min_gap,
        "kind": stop["kind"],
        "agent_silence_start_s": stop["agent_silence_start_s"],
        "agent_resume_s": stop["agent_resume_s"],
        "silence_gap_s": stop["silence_gap_s"],
        "speaking_in_window": stop["speaking_in_window"],
        "needs_semantic_turn": stop["needs_semantic_turn"],
        "semantic_turn": None,
        "agent_asr_text": agent_text,
        "n_agent_segs": len(segs),
        "method": "energy_vad",
    }


def merge_into_scores(scores_path: Path, annot: dict) -> None:
    if scores_path.is_file():
        doc = json.loads(scores_path.read_text(encoding="utf-8"))
    else:
        doc = {}
    timing = doc.setdefault("timing", {})
    # store compact version in scores
    timing["interrupt_response_annot"] = {
        "kind": annot.get("kind"),
        "interrupt_window_s": annot.get("interrupt_window_s"),
        "agent_silence_start_s": annot.get("agent_silence_start_s"),
        "agent_resume_s": annot.get("agent_resume_s"),
        "silence_gap_s": annot.get("silence_gap_s"),
        "needs_semantic_turn": annot.get("needs_semantic_turn"),
        "semantic_turn": annot.get("semantic_turn"),
        "method": annot.get("method"),
    }
    scores_path.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def collect_trials(root: Path, models: list[str]) -> list[dict]:
    jobs = []
    for model in models:
        base = root / "results" / model / "interrupted_by_user"
        if not base.is_dir():
            continue
        for scores_path in sorted(base.rglob("scores.json")):
            trial_dir = scores_path.parent
            jobs.append({"model": model, "trial_dir": trial_dir, "scores_path": scores_path})
    return jobs


def process_vad_only(
    root: Path,
    jobs: list[dict],
    *,
    min_gap: float,
    force: bool,
    refill_semantic: bool = False,
) -> list[dict]:
    """Write VAD annotations; return jobs that still need LLM semantic turn."""
    need_llm = []
    for job in jobs:
        trial_dir: Path = job["trial_dir"]
        scores_path: Path = job["scores_path"]
        annot_path = trial_dir / ANNOT_NAME
        if annot_path.is_file() and not force:
            existing = json.loads(annot_path.read_text(encoding="utf-8"))
            st = existing.get("semantic_turn")
            turn_ok = (
                False
                if refill_semantic
                else (isinstance(st, dict) and "error" not in st and "has_turn" in st)
            )
            if existing.get("kind") and (
                not existing.get("needs_semantic_turn") or turn_ok
            ):
                continue
            # incomplete semantic turn: rebuild via fall-through

        scores = json.loads(scores_path.read_text(encoding="utf-8"))
        meta = {}
        mp = trial_dir / "session_meta.json"
        if mp.is_file():
            meta = json.loads(mp.read_text(encoding="utf-8"))
        man = _find_manifest(trial_dir, job["model"], root)
        trial = json.loads(man.read_text(encoding="utf-8")) if man else {}
        window = _interrupt_window(trial, scores, meta)
        _cwe = (scores.get("timing") or {}).get("correct_window_eval") or {}
        if segments_current(_cwe):
            segs = _cwe.get("agent_segments_energy_vad") or []
        elif (trial_dir / "agent_output.wav").is_file():
            segs = wav_agent_speech_segments(trial_dir / "agent_output.wav")
        else:
            segs = []
        if not window:
            annot = {
                "trial_id": trial_dir.name,
                "model": job["model"],
                "error": "no_interrupt_window",
                "kind": "error",
                "needs_semantic_turn": False,
            }
            annot_path.write_text(
                json.dumps(annot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            merge_into_scores(scores_path, annot)
            continue
        if not segs:
            annot = {
                "trial_id": trial_dir.name,
                "model": job["model"],
                "error": "no_vad_segments",
                "kind": "error",
                "interrupt_window_s": window,
                "needs_semantic_turn": True,
                "agent_asr_text": (
                    json.loads((trial_dir / "agent_asr_qwen3.json").read_text()).get("text")
                    if (trial_dir / "agent_asr_qwen3.json").is_file()
                    else ""
                ),
            }
            annot_path.write_text(
                json.dumps(annot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            need_llm.append({**job, "annot_path": annot_path, "trial": trial, "window": window, "segs": []})
            continue

        annot = build_vad_annot(
            trial_dir=trial_dir,
            model_name=job["model"],
            trial=trial,
            scores=scores,
            meta=meta,
            segs=segs,
            window=window,
            min_gap=min_gap,
        )
        annot_path.write_text(
            json.dumps(annot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        merge_into_scores(scores_path, annot)
        if annot.get("needs_semantic_turn"):
            need_llm.append(
                {
                    **job,
                    "annot_path": annot_path,
                    "trial": trial,
                    "window": window,
                    "segs": segs,
                    "annot": annot,
                }
            )
    return need_llm


def fill_semantic_turns(
    need_jobs: list[dict],
    *,
    limit: int,
) -> tuple[int, int]:
    if limit > 0:
        need_jobs = need_jobs[:limit]

    ok = err = 0
    t0 = time.time()
    n = len(need_jobs)
    print(f"semantic_turn heuristic n={n}", flush=True)

    for i, job in enumerate(need_jobs, 1):
        annot = job.get("annot") or json.loads(
            job["annot_path"].read_text(encoding="utf-8")
        )
        agent_text = (annot.get("agent_asr_text") or "").strip()
        trial = job["trial"]
        try:
            if not agent_text:
                annot["semantic_turn"] = {
                    "has_turn": False,
                    "char_index": None,
                    "error": "empty_asr",
                }
                annot["method"] = "energy_vad+heuristic_skipped_empty"
            else:
                gt = trial.get("ground_truth") or {}
                parsed = heuristic_semantic_turn(
                    agent_text=agent_text,
                    user_ref=(trial.get("reference_transcript") or ""),
                    expected=gt.get("expected_agent_response"),
                )
                char_index = parsed.get("char_index")
                if char_index is not None:
                    char_index = max(0, min(len(agent_text), int(char_index)))
                    parsed["char_index"] = char_index
                approx = None
                if parsed.get("has_turn") and char_index is not None:
                    approx = estimate_time_from_char(
                        agent_text,
                        char_index,
                        job.get("segs") or [],
                        job["window"][0],
                        job["window"][1],
                    )
                parsed["approx_time_s"] = approx
                annot["semantic_turn"] = parsed
                annot["method"] = "energy_vad+heuristic_semantic_turn"
            job["annot_path"].write_text(
                json.dumps(annot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            merge_into_scores(job["scores_path"], annot)
            ok += 1
        except Exception as exc:
            err += 1
            print(f"ERR semantic {job['trial_dir'].name}: {exc}", flush=True)
        if i % 50 == 0 or i == n:
            print(f"[{i}/{n}] ok={ok} err={err} {(i/(time.time()-t0)):.1f}/s", flush=True)
    return ok, err


def write_report(root: Path, jobs: list[dict]) -> Path:
    from collections import Counter

    c = Counter()
    rows = []
    for job in jobs:
        p = job["trial_dir"] / ANNOT_NAME
        if not p.is_file():
            c["missing"] += 1
            continue
        a = json.loads(p.read_text(encoding="utf-8"))
        kind = a.get("kind") or "unknown"
        c[kind] += 1
        st = a.get("semantic_turn") or {}
        rows.append(
            {
                "model": job["model"],
                "trial": job["trial_dir"].name,
                "path": str(job["trial_dir"].relative_to(root / "results")),
                "kind": kind,
                "silence_start": a.get("agent_silence_start_s"),
                "resume": a.get("agent_resume_s"),
                "gap": a.get("silence_gap_s"),
                "sem_has_turn": st.get("has_turn"),
                "sem_char": st.get("char_index"),
                "sem_approx_s": st.get("approx_time_s"),
                "sem_snippet": st.get("turn_snippet"),
            }
        )
    out = root / "annotations" / "interrupted_agent_response_annot_report.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = root / "annotations" / "interrupted_agent_response_annot_summary.json"
    summary.write_text(
        json.dumps({"counts": dict(c), "n": len(rows)}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print("summary", dict(c), "report", out)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--min-gap", type=float, default=MIN_CLEAR_GAP_S)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit-llm", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--refill-semantic", action="store_true")
    ap.add_argument("--vad-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    root = args.root.resolve()

    jobs = collect_trials(root, args.models)
    print(f"trials={len(jobs)} models={args.models}")
    if args.dry_run:
        return 0

    need_llm = process_vad_only(
        root,
        jobs,
        min_gap=args.min_gap,
        force=args.force,
        refill_semantic=args.refill_semantic,
    )
    print(f"vad_done need_semantic_turn={len(need_llm)}")

    if not args.vad_only and need_llm:
        ok, err = fill_semantic_turns(need_llm, limit=args.limit_llm)
        print(f"semantic_done ok={ok} err={err}")

    write_report(root, jobs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
