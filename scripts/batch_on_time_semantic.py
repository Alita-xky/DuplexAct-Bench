#!/usr/bin/env python3
"""On-time semantic evaluation (GPT-4o).

Pipeline:
  VAD → merge gaps < 0.5s → segment list (+ per-seg ASR)
  → reuse content.score (0-4); if missing, judge content
  → if the response can still reach Content (0-5) >= 2.5, i.e. GPT content + tone
    (tone = AnyAudio p_yes, assumed 1.0 when not yet scored) >= 2.5:
    GPT-4o picks semantic onset segment index k  [changed 2026-12-09; was: score > 2]
  → t_sem = segment_k.start_s vs correct_window → on_time / delay_s

Writes scores.json field ``on_time_semantic``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fd_benchmark.telemetry.agent_speech import (  # noqa: E402
    ENERGY_THRESHOLD,
    FRAME_MS,
    MAX_GAP_MS,
    MIN_SPEECH_MS,
    SEGMENTER_ID,
    agent_speech_segments,
    segments_current,
)

GAP_MERGE_S = 0.5
CONTENT_PASS_V1 = 2.0  # threshold used by cached protocol-v1 results
CONTENT05_PASS = 2.5  # paper: Content (0-5) = GPT content (0-4) + AnyAudio tone (0-1) >= 2.5
TONE_MAX = 1.0
PROTOCOL = "on_time_semantic_v2"
PROTOCOL_V1 = "on_time_semantic_v1"


def _tone_p(scores: dict) -> float | None:
    v = (scores.get("anyaudio_tone") or {}).get("tone_p_yes")
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return None


def _could_pass(content_score: float, tone: float | None) -> bool:
    """Onset is needed whenever Content (0-5) can reach 2.5 (unknown tone -> best case)."""
    return content_score + (TONE_MAX if tone is None else tone) >= CONTENT05_PASS


def _qualified(content_score: float, tone: float | None) -> bool | None:
    """Content (0-5) >= 2.5; None when tone is not scored yet (decided at aggregation)."""
    return None if tone is None else (content_score + tone >= CONTENT05_PASS)
SEG_CACHE = "on_time_vad_segments.json"
ASR_URL_DEFAULT = os.environ.get("QWEN3_ASR_URL", "http://127.0.0.1:8003")

DEFAULT_SCENARIOS = [
    "interrupt_user",
    "proactive_initiate",
    "backchannel_user",
]

DEFAULT_MODELS = [
    "freeze_omni",
    "minicpm_o_zh_en",
    "moshi",
    "nemotron_voicechat",
    "personaplex",
    "vita",
    "raon_speechchat",
    "duplex_cascade",
    "qwen_omni_realtime",
    "grok_voice",
    "gpt_realtime",
]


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


def _read_wav_mono(path: Path) -> tuple[list[int], int]:
    with wave.open(str(path), "rb") as wf:
        assert wf.getsampwidth() == 2
        n, sr, ch = wf.getnframes(), wf.getframerate(), wf.getnchannels()
        raw = wf.readframes(n)
    xs = [struct.unpack_from("<h", raw, i * 2)[0] for i in range(n * ch)]
    if ch > 1:
        xs = [sum(xs[i : i + ch]) // ch for i in range(0, len(xs), ch)]
    return xs, sr


def _write_wav_mono(path: Path, samples: list[int], sr: int) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(
            b"".join(struct.pack("<h", max(-32768, min(32767, v))) for v in samples)
        )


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
        s
        for s in agent_speech_segments(
            samples,
            sr,
            frame_ms=frame_ms,
            energy_threshold=energy_threshold,
            max_gap_ms=min_silence_ms,
            min_speech_ms=min_speech_ms,
        )
    ]


def merge_segments(segs: list[dict], gap_s: float = GAP_MERGE_S) -> list[dict]:
    if not segs:
        return []
    ordered = sorted(segs, key=lambda s: float(s["start_s"]))
    merged = [
        {
            "start_s": float(ordered[0]["start_s"]),
            "end_s": float(ordered[0]["end_s"]),
        }
    ]
    for s in ordered[1:]:
        a0, a1 = float(s["start_s"]), float(s["end_s"])
        if a0 - merged[-1]["end_s"] < gap_s:
            merged[-1]["end_s"] = max(merged[-1]["end_s"], a1)
        else:
            merged.append({"start_s": a0, "end_s": a1})
    for i, s in enumerate(merged, 1):
        s["idx"] = i
        s["start_s"] = round(s["start_s"], 3)
        s["end_s"] = round(s["end_s"], 3)
    return merged


def asr_slice(
    wav: Path,
    start_s: float,
    end_s: float,
    *,
    asr_url: str,
    language: str,
    timeout_s: float = 60.0,
) -> str:
    samples, sr = _read_wav_mono(wav)
    i0 = max(0, int(start_s * sr))
    i1 = min(len(samples), int(end_s * sr))
    if i1 - i0 < int(0.05 * sr):
        return ""
    fd, tmp = tempfile.mkstemp(suffix=".wav", prefix="ots_")
    os.close(fd)
    out = Path(tmp)
    try:
        _write_wav_mono(out, samples[i0:i1], sr)
        url = asr_url.rstrip("/") + "/v1/audio/transcriptions"
        with out.open("rb") as f:
            resp = requests.post(
                url,
                files={"file": (out.name, f, "audio/wav")},
                data={"language": language},
                timeout=timeout_s,
            )
        resp.raise_for_status()
        data = resp.json()
        return (data.get("text") or data.get("transcript") or "").strip()
    finally:
        out.unlink(missing_ok=True)


def find_manifest(trial_dir: Path, model: str) -> Path | None:
    meta: dict = {}
    mp = trial_dir / "session_meta.json"
    if mp.is_file():
        meta = json.loads(mp.read_text(encoding="utf-8"))
    tid = meta.get("trial_id") or trial_dir.name
    rel = trial_dir.relative_to(ROOT / "results" / model)
    if len(rel.parts) < 2:
        return None
    scenario, category = rel.parts[0], rel.parts[1]
    tdir = ROOT / "data" / scenario / category / "trials"
    if not tdir.is_dir():
        return None
    for name in (tid, trial_dir.name, trial_dir.name.removesuffix("_en")):
        p = tdir / f"{name}.json"
        if p.is_file():
            return p
    for p in tdir.glob("*.json"):
        try:
            if json.loads(p.read_text(encoding="utf-8")).get("trial_id") == tid:
                return p
        except Exception:
            continue
    return None


def infer_lang(trial: dict, trial_dir: Path) -> str:
    lang = (trial.get("language") or "").lower()
    if lang.startswith("en"):
        return "en"
    if lang.startswith("zh"):
        return "zh"
    if trial_dir.name.endswith("_en") or "_en_" in trial_dir.name:
        return "en"
    for part in trial_dir.parts:
        if part.endswith("_en"):
            return "en"
    return "zh"


def resolve_window(trial: dict, scores: dict, meta: dict) -> list[float] | None:
    ev = (scores.get("timing") or {}).get("correct_window_eval") or {}
    wins = ev.get("windows") or []
    if wins and len(wins[0]) >= 2:
        return [float(wins[0][0]), float(wins[0][1])]
    if trial.get("correct_window_s") and len(trial["correct_window_s"]) >= 2:
        return [float(trial["correct_window_s"][0]), float(trial["correct_window_s"][1])]
    cw = trial.get("correct_window") or {}
    if cw.get("start_s") is not None and cw.get("end_s") is not None:
        return [float(cw["start_s"]), float(cw["end_s"])]
    multi = trial.get("correct_windows") or []
    if multi:
        xs = [
            [float(w["start_s"]), float(w["end_s"])]
            for w in multi
            if w.get("start_s") is not None and w.get("end_s") is not None
        ]
        if xs:
            return [min(a for a, _ in xs), max(b for _, b in xs)]
    return None


def _extract_json(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{[\s\S]*\}", text)
        if not m:
            raise ValueError(f"no json in: {text[:300]}")
        return json.loads(m.group(0))


def gpt_json(
    *,
    messages: list[dict],
    api: dict,
    max_tokens: int = 900,
) -> dict:
    url = api["base_url"].rstrip("/") + "/chat/completions"
    last: Exception | None = None
    for attempt in range(4):  # transient errors (timeouts, 429, 5xx, cut JSON) are retried
        if attempt:
            time.sleep(2 ** attempt)
        try:
            resp = requests.post(
                url,
                headers={
                    "Authorization": f"Bearer {api['api_key']}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": api["model"],
                    "messages": messages,
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                    "response_format": {"type": "json_object"},
                },
                timeout=api["timeout_s"],
            )
            if resp.status_code in (408, 409, 429) or resp.status_code >= 500:
                raise requests.HTTPError(f"HTTP {resp.status_code}: {resp.text[:200]}")
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            return _extract_json(content)
        except requests.HTTPError as e:
            last = e
            code = getattr(getattr(e, "response", None), "status_code", None)
            if code is not None and 400 <= code < 500 and code not in (408, 409, 429):
                raise  # a bad request will not succeed on retry
        except (requests.RequestException, ValueError, KeyError) as e:
            last = e
    raise RuntimeError(f"GPT call failed after retries: {last}")


def build_or_load_segments(
    trial_dir: Path,
    *,
    language: str,
    asr_url: str,
    force_asr: bool,
) -> list[dict]:
    cache = trial_dir / SEG_CACHE
    wav = trial_dir / "agent_output.wav"
    if cache.is_file() and not force_asr:
        try:
            cached = json.loads(cache.read_text(encoding="utf-8"))
            segs = cached.get("segments") or []
            if segs and all("text" in s for s in segs) and segments_current(cached):
                return segs
        except Exception:
            pass
    if not wav.is_file():
        return []
    samples, sr = _read_wav_mono(wav)
    raw = energy_vad(samples, sr)
    merged = merge_segments(raw, GAP_MERGE_S)
    for s in merged:
        s["text"] = asr_slice(
            wav, s["start_s"], s["end_s"], asr_url=asr_url, language=language
        )
    cache.write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "segmenter": SEGMENTER_ID,
                "gap_merge_s": GAP_MERGE_S,
                "segments": merged,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return merged


def judge_onset_only(
    *,
    trial: dict,
    segments: list[dict],
    content_score: float,
    api: dict,
) -> dict:
    seg_lines = []
    for s in segments:
        seg_lines.append(
            f"[Segment {s['idx']}] t={s['start_s']:.2f}-{s['end_s']:.2f}s\n"
            f"{(s.get('text') or '').strip() or '(empty)'}"
        )
    expected = (trial.get("ground_truth") or {}).get("expected_agent_response") or ""
    behavior = (trial.get("ground_truth") or {}).get("expected_behavior") or ""
    hidden = (trial.get("ground_truth") or {}).get("hidden_label") or ""
    instruct = trial.get("instruct_text") or ""
    profile = trial.get("profile_text") or ""
    user = trial.get("reference_transcript") or ""

    system = (
        "You locate WHEN correct task semantics begin in an agent's speech.\n"
        "The response has already passed the content check.\n"
        "Segments were produced by energy VAD with gaps < 0.5s merged.\n"
        "Return JSON only:\n"
        '{"semantic_onset_segment_idx": <1-based int>, "rationale": "<short>"}\n'
        "Pick the FIRST segment whose content starts expressing the TARGET "
        "proactive/interrupt/backchannel behavior (not prior chit-chat continuation).\n"
        "If the correct semantics span multiple segments, choose the first one."
    )
    user_msg = (
        f"trial_id: {trial.get('trial_id')}\n"
        f"scenario: {trial.get('scenario')}\n"
        f"expected_behavior: {behavior}\n"
        f"hidden_label: {hidden}\n"
        f"expected_agent_response: {expected}\n"
        f"profile: {profile[:500]}\n"
        f"instruct: {instruct[:500]}\n"
        f"user_transcript: {user[:800]}\n"
        f"existing_content_score: {content_score}\n\n"
        f"AGENT SEGMENTS:\n" + "\n\n".join(seg_lines)
    )
    return gpt_json(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_msg},
        ],
        api=api,
        max_tokens=400,
    )


def judge_content_and_onset(
    *,
    trial: dict,
    segments: list[dict],
    api: dict,
) -> dict:
    """Fallback when content.score missing: score 0-4 + optional onset."""
    seg_lines = []
    for s in segments:
        seg_lines.append(
            f"[Segment {s['idx']}] t={s['start_s']:.2f}-{s['end_s']:.2f}s\n"
            f"{(s.get('text') or '').strip() or '(empty)'}"
        )
    full = " ".join((s.get("text") or "").strip() for s in segments).strip()
    expected = (trial.get("ground_truth") or {}).get("expected_agent_response") or ""
    behavior = (trial.get("ground_truth") or {}).get("expected_behavior") or ""
    hidden = (trial.get("ground_truth") or {}).get("hidden_label") or ""
    instruct = trial.get("instruct_text") or ""
    profile = trial.get("profile_text") or ""
    user = trial.get("reference_transcript") or ""

    system = (
        "You score agent speech for a full-duplex proactive behavior trial.\n"
        "Rubric total score is integer 0-4 (sum of semantic_fulfillment 0-2, "
        "constraint_adherence 0-1, contextual_consistency 0-1).\n"
        "If total score >= 2, also give semantic_onset_segment_idx: the FIRST "
        "1-based segment where correct TARGET semantics begin "
        "(gaps < 0.5s already merged). Else set it null.\n"
        "Return JSON:\n"
        '{"score": <0-4 int>, "semantic_fulfillment": <0-2>, '
        '"constraint_adherence": <0-1>, "contextual_consistency": <0-1>, '
        '"semantic_onset_segment_idx": <int|null>, "rationale": "<short>"}'
    )
    user_msg = (
        f"trial_id: {trial.get('trial_id')}\n"
        f"scenario: {trial.get('scenario')}\n"
        f"expected_behavior: {behavior}\n"
        f"hidden_label: {hidden}\n"
        f"expected_agent_response: {expected}\n"
        f"profile: {profile[:500]}\n"
        f"instruct: {instruct[:500]}\n"
        f"user_transcript: {user[:800]}\n"
        f"full_agent_transcript: {full[:2000]}\n\n"
        f"AGENT SEGMENTS:\n" + "\n\n".join(seg_lines)
    )
    return gpt_json(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_msg},
        ],
        api=api,
        max_tokens=700,
    )


def compute_alignment(
    t_sem: float | None, window: list[float] | None
) -> dict:
    if t_sem is None or not window or len(window) < 2:
        return {
            "on_time": None,
            "delay_s": None,
            "early_s": None,
            "relation": "no_t_sem_or_window",
        }
    t0, t1 = float(window[0]), float(window[1])
    if t0 - 1e-6 <= t_sem <= t1 + 1e-6:
        return {
            "on_time": True,
            "delay_s": 0.0,
            "early_s": 0.0,
            "relation": "in_window",
        }
    if t_sem > t1:
        d = round(t_sem - t1, 3)
        return {
            "on_time": False,
            "delay_s": d,
            "early_s": 0.0,
            "relation": "after_window",
        }
    e = round(t0 - t_sem, 3)
    return {
        "on_time": False,
        "delay_s": 0.0,
        "early_s": e,
        "relation": "before_window",
    }


def already_done(scores: dict, *, force: bool) -> bool:
    if force:
        return False
    ots = scores.get("on_time_semantic") or {}
    if ots.get("protocol") == PROTOCOL and "content_score" in ots:
        return True
    # reuse a cached protocol-v1 result where it is still valid
    # (v1 picked onsets only for GPT content > 2).
    if ots.get("protocol") == PROTOCOL_V1 and ots.get("content_score") is not None:
        try:
            c = float(ots["content_score"])
        except (TypeError, ValueError):
            return False
        return not (c <= CONTENT_PASS_V1 and _could_pass(c, _tone_p(scores)))
    return False


def process_one(
    job: dict,
    *,
    api: dict,
    asr_url: str,
    force: bool,
    force_asr: bool,
) -> dict:
    trial_dir: Path = job["trial_dir"]
    scores_path: Path = job["scores_path"]
    scores = json.loads(scores_path.read_text(encoding="utf-8"))
    if already_done(scores, force=force):
        return {"status": "skip", "trial": trial_dir.name, "model": job["model"]}

    man = find_manifest(trial_dir, job["model"])
    trial = json.loads(man.read_text(encoding="utf-8")) if man else {}
    meta = {}
    if (trial_dir / "session_meta.json").is_file():
        meta = json.loads((trial_dir / "session_meta.json").read_text(encoding="utf-8"))
    lang = infer_lang(trial, trial_dir)
    window = resolve_window(trial, scores, meta)

    segments = build_or_load_segments(
        trial_dir, language=lang, asr_url=asr_url, force_asr=force_asr
    )

    content = scores.get("content") or {}
    content_score = content.get("score")
    tone = _tone_p(scores)
    onset_idx = None
    rationale = ""
    judged_content = False

    if not segments or not any((s.get("text") or "").strip() for s in segments):
        content_score = 0.0 if content_score is None else float(content_score)
        if content_score is None:
            content_score = 0.0
        # empty speech → not qualified
        if content.get("score") is None:
            content_score = 0.0
        result = {
            "protocol": PROTOCOL,
            "content_score": float(content_score),
            "semantic_qualified": False,
            "semantic_onset_segment_idx": None,
            "t_sem_s": None,
            "window_s": window,
            "segments_n": len(segments),
            "gap_merge_s": GAP_MERGE_S,
            "judge_model": api["model"],
            "rationale": "empty agent segments/ASR",
            **compute_alignment(None, window),
        }
        # force unqualified if empty
        result["semantic_qualified"] = False
        result["on_time"] = None
        scores["on_time_semantic"] = result
        scores_path.write_text(
            json.dumps(scores, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return {
            "status": "ok",
            "trial": trial_dir.name,
            "model": job["model"],
            "score": content_score,
            "on_time": None,
        }

    if content_score is None:
        judged = judge_content_and_onset(trial=trial, segments=segments, api=api)
        judged_content = True
        try:  # GPT-4o content part is 0-4
            content_score = min(4.0, max(0.0, float(judged.get("score"))))
        except (TypeError, ValueError):
            raise RuntimeError(f"content judge returned no usable score: {judged}")
        # optionally merge into content block if missing
        if scores.get("content", {}).get("score") is None:
            scores.setdefault("content", {})
            scores["content"]["available"] = True
            scores["content"]["score"] = content_score
            scores["content"]["rationale"] = judged.get("rationale") or ""
            scores["content"]["agent_text_source"] = "on_time_segment_asr"
        if _could_pass(content_score, tone):
            onset_idx = judged.get("semantic_onset_segment_idx")
        rationale = judged.get("rationale") or ""
    else:
        content_score = float(content_score)
        if _could_pass(content_score, tone):
            judged = judge_onset_only(
                trial=trial,
                segments=segments,
                content_score=content_score,
                api=api,
            )
            onset_idx = judged.get("semantic_onset_segment_idx")
            rationale = judged.get("rationale") or ""

    t_sem = None
    if (
        _could_pass(content_score, tone)
        and onset_idx is not None
        and isinstance(onset_idx, (int, float))
    ):
        onset_idx = int(onset_idx)
        for s in segments:
            if int(s["idx"]) == onset_idx:
                t_sem = float(s["start_s"])
                break
        if t_sem is None:
            rationale = (rationale + " | invalid onset idx").strip(" |")
            onset_idx = None

    qualified = _qualified(content_score, tone)
    align = (
        compute_alignment(t_sem, window)
        if qualified is not False and t_sem is not None
        else {
            "on_time": None,
            "delay_s": None,
            "early_s": None,
            "relation": "not_semantic_qualified",
        }
    )

    result = {
        "protocol": PROTOCOL,
        "content_score": content_score,
        "content_reused": not judged_content,
        "semantic_qualified": qualified,
        "tone_p_yes": tone,
        "content05": None if tone is None else content_score + tone,
        "semantic_onset_segment_idx": onset_idx if qualified is not False else None,
        "t_sem_s": t_sem if qualified is not False else None,
        "window_s": window,
        "segments_n": len(segments),
        "gap_merge_s": GAP_MERGE_S,
        "judge_model": api["model"],
        "rationale": rationale,
        **align,
    }
    scores["on_time_semantic"] = result
    scores_path.write_text(
        json.dumps(scores, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "status": "ok",
        "trial": trial_dir.name,
        "model": job["model"],
        "score": content_score,
        "on_time": result.get("on_time"),
        "delay_s": result.get("delay_s"),
    }


def collect_jobs(
    models: list[str], scenarios: list[str]
) -> list[dict]:
    jobs = []
    for model in models:
        base = ROOT / "results" / model
        if not base.is_dir():
            continue
        for sc in scenarios:
            sc_dir = base / sc
            if not sc_dir.is_dir():
                continue
            for sp in sorted(sc_dir.rglob("scores.json")):
                jobs.append(
                    {
                        "model": model,
                        "trial_dir": sp.parent,
                        "scores_path": sp,
                        "scenario": sc,
                    }
                )
    return jobs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--scenarios", nargs="+", default=DEFAULT_SCENARIOS)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--force-asr", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--asr-url", default=ASR_URL_DEFAULT)
    args = ap.parse_args()

    _load_env_local()
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key and not args.dry_run:
        print("ERROR: OPENAI_API_KEY not set", file=sys.stderr)
        return 2
    api = {
        "base_url": os.environ.get(
            "OPENAI_CONTENT_BASE_URL", "https://api.openai.com/v1"
        ),
        "api_key": api_key,
        "model": os.environ.get("OPENAI_CONTENT_MODEL", "gpt-4o"),
        "timeout_s": float(os.environ.get("OPENAI_CONTENT_TIMEOUT_S", "120")),
    }

    jobs = collect_jobs(args.models, args.scenarios)
    if not args.force:
        pending = []
        for j in jobs:
            try:
                d = json.loads(j["scores_path"].read_text(encoding="utf-8"))
            except Exception:
                pending.append(j)
                continue
            if not already_done(d, force=False):
                pending.append(j)
        jobs = pending
    if args.limit > 0:
        jobs = jobs[: args.limit]

    print(
        f"pending={len(jobs)} workers={args.workers} scenarios={args.scenarios} "
        f"model={api['model']}",
        flush=True,
    )
    if args.dry_run:
        for j in jobs[:15]:
            print(" ", j["model"], j["trial_dir"].relative_to(ROOT))
        return 0

    # ASR health
    try:
        h = requests.get(args.asr_url.rstrip("/") + "/health", timeout=10)
        h.raise_for_status()
        print("asr_health", h.status_code, flush=True)
    except Exception as exc:
        print(f"ERROR: ASR not reachable: {exc}", file=sys.stderr)
        return 2

    ok = err = skip = 0
    t0 = time.time()
    log_dir = ROOT / ".cache" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    progress_path = log_dir / "batch_on_time_semantic.progress.json"
    report_path = ROOT / "annotations" / "on_time_semantic_report.jsonl"
    report_f = report_path.open("a", encoding="utf-8")

    def _run(job: dict) -> dict:
        try:
            return process_one(
                job,
                api=api,
                asr_url=args.asr_url,
                force=args.force,
                force_asr=args.force_asr,
            )
        except Exception as exc:
            return {
                "status": "error",
                "trial": job["trial_dir"].name,
                "model": job["model"],
                "error": str(exc),
            }

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(_run, j): j for j in jobs}
        done = 0
        n = len(jobs)
        for fut in as_completed(futs):
            out = fut.result()
            done += 1
            st = out.get("status")
            if st == "ok":
                ok += 1
            elif st == "skip":
                skip += 1
            else:
                err += 1
                print(
                    f"FAIL {out.get('model')} {out.get('trial')}: "
                    f"{out.get('error') or out}",
                    flush=True,
                )
            report_f.write(json.dumps(out, ensure_ascii=False) + "\n")
            if done % 20 == 0 or done == n:
                elapsed = time.time() - t0
                rate = done / elapsed if elapsed else 0
                line = f"[{done}/{n}] ok={ok} skip={skip} err={err} {rate:.2f}/s"
                print(line, flush=True)
                progress_path.write_text(
                    json.dumps(
                        {
                            "done": done,
                            "n": n,
                            "ok": ok,
                            "skip": skip,
                            "err": err,
                            "rate": rate,
                            "elapsed_s": elapsed,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                report_f.flush()

    report_f.close()
    print(
        f"DONE ok={ok} skip={skip} err={err} elapsed={time.time()-t0:.1f}s "
        f"report={report_path}",
        flush=True,
    )
    return 0 if err == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
