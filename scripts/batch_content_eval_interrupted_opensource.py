#!/usr/bin/env python3
"""Content-eval interrupted_by_user for open-source models (GPT-4o).

Rules:
  - clear_stop / stopped_no_resume:
      score agent speech AFTER resume (2nd segment). If no resume → empty → 0.
  - no_clear_stop / brief_pause_only (and error-with-ASR):
      GPT-4o locates semantic turn (or none).
      - has turn → score agent ASR text AFTER the turn
      - no turn  → score agent speech AFTER user-interrupt end (wav slice + ASR)

Writes/updates scores.json ``content`` and ``content_interrupted_meta``.
"""
from __future__ import annotations

import argparse
import json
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
from fd_benchmark.scoring.http_retry import post_json  # noqa: E402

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
ASR_URL_DEFAULT = os.environ.get("QWEN3_ASR_URL", "http://127.0.0.1:8003")

CLEAR_KINDS = {"clear_stop", "stopped_no_resume"}
TURN_KINDS = {"no_clear_stop", "brief_pause_only", "error"}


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


def _infer_lang(trial: dict, trial_dir: Path) -> str:
    lang = (trial.get("language") or "").lower()
    if lang.startswith("en"):
        return "en"
    if lang.startswith("zh"):
        return "zh"
    if trial_dir.name.endswith("_en"):
        return "en"
    return "zh"


def _read_wav(path: Path) -> tuple[list[int], int, int]:
    with wave.open(str(path), "rb") as wf:
        assert wf.getsampwidth() == 2
        n, sr, ch = wf.getnframes(), wf.getframerate(), wf.getnchannels()
        raw = wf.readframes(n)
    xs = [struct.unpack_from("<h", raw, i * 2)[0] for i in range(n * ch)]
    if ch > 1:
        xs = [sum(xs[i : i + ch]) // ch for i in range(0, len(xs), ch)]
        ch = 1
    return xs, sr, ch


def _write_wav_mono(path: Path, samples: list[int], sr: int) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"".join(struct.pack("<h", max(-32768, min(32767, v))) for v in samples))


def slice_wav(src: Path, start_s: float, end_s: float | None = None) -> Path | None:
    samples, sr, _ = _read_wav(src)
    i0 = max(0, int(start_s * sr))
    i1 = len(samples) if end_s is None else min(len(samples), int(end_s * sr))
    if i1 - i0 < int(0.05 * sr):
        return None
    fd, tmp = tempfile.mkstemp(suffix=".wav", prefix="agent_slice_")
    os.close(fd)
    out = Path(tmp)
    _write_wav_mono(out, samples[i0:i1], sr)
    return out


def asr_wav(wav: Path, *, asr_url: str, language: str, timeout_s: float = 120.0) -> str:
    url = asr_url.rstrip("/") + "/v1/audio/transcriptions"
    with wav.open("rb") as f:
        resp = requests.post(
            url,
            files={"file": (wav.name, f, "audio/wav")},
            data={"language": language},
            timeout=timeout_s,
        )
    resp.raise_for_status()
    data = resp.json()
    return (data.get("text") or data.get("transcript") or "").strip()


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


def gpt_chat(
    *,
    messages: list[dict],
    base_url: str,
    api_key: str,
    model: str,
    timeout_s: float,
    temperature: float = 0.0,
    max_tokens: int = 768,
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    data = post_json(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        payload={
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        },
        timeout_s=timeout_s,
    )
    return (((data.get("choices") or [{}])[0].get("message") or {}).get("content")) or "{}"


SEMANTIC_TURN_SYSTEM = """You locate where an agent's spoken transcript semantically turns
after a user interruption (topic shift / answering the interrupt / abandoning the original answer).

Return ONLY JSON:
{
  "has_turn": true/false,
  "char_index": <int or null>,  // 0-based index in agent_transcript where NEW topic/answer starts
  "turn_snippet": "<8-40 chars from the turn or null>",
  "before_snippet": "<up to 40 chars before turn or null>",
  "rationale": "<one short sentence>"
}

Rules:
- Prefer the earliest clear turn after the agent started answering the original request.
- If the agent never addresses the interrupt and never shifts topic, has_turn=false and char_index=null.
- If the whole transcript is only the interrupt answer, has_turn=true and char_index=0.
- char_index MUST be a valid offset into the given agent_transcript string.
"""


def gpt_semantic_turn(
    *,
    agent_text: str,
    user_ref: str,
    expected: str | None,
    interrupt_window: list[float] | None,
    api: dict,
) -> dict:
    payload = {
        "agent_transcript": agent_text,
        "user_reference_transcript": user_ref,
        "expected_agent_response": expected,
        "interrupt_window_s": interrupt_window,
    }
    raw = gpt_chat(
        messages=[
            {"role": "system", "content": SEMANTIC_TURN_SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        **api,
        max_tokens=400,
    )
    parsed = _extract_json(raw)
    idx = parsed.get("char_index")
    if isinstance(idx, float):
        idx = int(idx)
    if idx is not None:
        idx = max(0, min(len(agent_text), int(idx)))
    return {
        "has_turn": str(parsed.get("has_turn")).strip().lower() in ("true", "yes", "1"),
        "char_index": idx if parsed.get("has_turn") else None,
        "turn_snippet": parsed.get("turn_snippet"),
        "before_snippet": parsed.get("before_snippet"),
        "rationale": parsed.get("rationale"),
    }


DIMS = ("semantic_fulfillment", "constraint_adherence", "contextual_consistency")
DIM_RANGE = {
    "semantic_fulfillment": (0, 2),
    "constraint_adherence": (0, 1),
    "contextual_consistency": (0, 1),
}


def _parse_dim(val, lo: int, hi: int) -> int | None:
    try:
        n = int(val)
    except (TypeError, ValueError):
        return None
    if lo <= n <= hi:
        return n
    return None


def empty_content_result(source: str | None = None) -> dict:
    return {
        "available": True,
        "behavior": None,
        "score": 0.0,
        "rubric": {d: "0" for d in DIMS},
        "rubric_rationale": {d: "Agent transcript is empty." for d in DIMS},
        "expected_match_score": None,
        "expected_match_rationale": None,
        "agent_text_source": source,
        "rationale": "Agent transcript is empty; all dimensions=0; score=0.",
    }


def content_from_rubric_json(raw: str, *, agent_text_source: str | None) -> dict:
    try:
        parsed = _extract_json(raw)
    except Exception:
        return {
            "available": False,
            "score": None,
            "rubric": {},
            "rubric_rationale": {},
            "agent_text_source": agent_text_source,
            "rationale": f"Could not parse rubric JSON: {raw[:500]}",
        }
    rubric_raw = parsed.get("rubric") or {}
    rationale_raw = parsed.get("rationale") or {}
    rubric: dict[str, str] = {}
    for dim in DIMS:
        lo, hi = DIM_RANGE[dim]
        score = _parse_dim(rubric_raw.get(dim), lo, hi)
        if score is None:
            return {
                "available": False,
                "score": None,
                "rubric": {},
                "rubric_rationale": {},
                "agent_text_source": agent_text_source,
                "rationale": f"Invalid rubric value for {dim}: {rubric_raw.get(dim)!r}",
            }
        rubric[dim] = str(score)
    rationale = {}
    if isinstance(rationale_raw, dict):
        for dim in DIMS:
            rationale[dim] = str(rationale_raw.get(dim, ""))
    total = sum(int(rubric[d]) for d in DIMS)
    return {
        "available": True,
        "behavior": None,
        "score": float(total),
        "rubric": rubric,
        "rubric_rationale": rationale,
        "expected_match_score": None,
        "expected_match_rationale": None,
        "agent_text_source": agent_text_source,
        "rationale": f"score={total}; " + "; ".join(f"{d}={rubric[d]}" for d in DIMS),
    }


def gpt_content_score(
    *,
    trial_id: str,
    scenario: str,
    language: str,
    profile: str | None,
    user_transcript: str,
    agent_transcript: str,
    expected: str | None,
    hidden: str | None,
    api: dict,
) -> dict:
    from fd_benchmark.services.prompts import (
        build_content_rubric_message,
        build_content_rubric_system,
    )

    if not (agent_transcript or "").strip():
        return empty_content_result("interrupted_segment")

    user_msg = build_content_rubric_message(
        trial_id=trial_id,
        scenario=scenario,
        language=language,
        profile=profile,
        user_transcript=user_transcript,
        agent_transcript=agent_transcript,
        expected_agent_response=expected,
        hidden_label=hidden,
        instruct=None,
    )
    raw = gpt_chat(
        messages=[
            {"role": "system", "content": build_content_rubric_system()},
            {"role": "user", "content": user_msg},
        ],
        **api,
        temperature=0.1,
        max_tokens=768,
    )
    return content_from_rubric_json(raw, agent_text_source="interrupted_segment_qwen3_asr")


def already_scored(scores_path: Path, *, force: bool) -> bool:
    if force or not scores_path.is_file():
        return False
    try:
        d = json.loads(scores_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    c = d.get("content") or {}
    meta = d.get("content_interrupted_meta") or {}
    return bool(
        c.get("available")
        and c.get("score") is not None
        and meta.get("protocol") == "interrupted_v1"
    )


def collect_jobs(root: Path, models: list[str], *, force: bool) -> list[dict]:
    jobs = []
    for model in models:
        base = root / "results" / model / "interrupted_by_user"
        if not base.is_dir():
            continue
        for annot_path in sorted(base.rglob(ANNOT_NAME)):
            trial_dir = annot_path.parent
            scores_path = trial_dir / "scores.json"
            if already_scored(scores_path, force=force):
                continue
            man = _find_manifest(trial_dir, model, root)
            if man is None:
                continue
            asr_path = trial_dir / "agent_asr_qwen3.json"
            full_text = ""
            if asr_path.is_file():
                full_text = (json.loads(asr_path.read_text()).get("text") or "").strip()
            jobs.append(
                {
                    "model": model,
                    "trial_dir": trial_dir,
                    "annot_path": annot_path,
                    "scores_path": scores_path,
                    "manifest": man,
                    "full_asr": full_text,
                    "wav": trial_dir / "agent_output.wav",
                }
            )
    return jobs


def process_one(job: dict, *, api: dict, asr_url: str) -> dict:
    trial = json.loads(job["manifest"].read_text(encoding="utf-8"))
    annot = json.loads(job["annot_path"].read_text(encoding="utf-8"))
    kind = annot.get("kind") or "error"
    window = annot.get("interrupt_window_s") or []
    interrupt_end = float(window[1]) if len(window) >= 2 else None
    lang = _infer_lang(trial, job["trial_dir"])
    gt = trial.get("ground_truth") or {}
    expected = gt.get("expected_agent_response")
    hidden = gt.get("hidden_label")
    user_ref = trial.get("reference_transcript") or ""
    profile = trial.get("profile_text")
    tid = trial.get("trial_id") or job["trial_dir"].name

    meta: dict = {
        "protocol": "interrupted_v1",
        "kind": kind,
        "interrupt_window_s": window,
        "score_span": None,
        "agent_text_scored": None,
        "semantic_turn_gpt": None,
        "slice_start_s": None,
    }

    agent_text = ""
    span = None

    if kind in CLEAR_KINDS:
        resume = annot.get("agent_resume_s")
        if resume is None:
            agent_text = ""
            span = "no_resume_empty"
            meta["slice_start_s"] = annot.get("agent_silence_start_s")
        else:
            meta["slice_start_s"] = float(resume)
            tmp = None
            try:
                if job["wav"].is_file():
                    tmp = slice_wav(job["wav"], float(resume))
                    if tmp is not None:
                        agent_text = asr_wav(tmp, asr_url=asr_url, language=lang)
                span = "after_resume_vad"
            finally:
                if tmp is not None:
                    tmp.unlink(missing_ok=True)

    else:
        # no clear stop → GPT semantic turn on full ASR
        full = job["full_asr"] or (annot.get("agent_asr_text") or "").strip()
        if not full:
            agent_text = ""
            span = "empty_full_asr"
        else:
            turn = gpt_semantic_turn(
                agent_text=full,
                user_ref=user_ref,
                expected=expected,
                interrupt_window=window if window else None,
                api=api,
            )
            meta["semantic_turn_gpt"] = turn
            # also persist into annot file
            annot["semantic_turn_gpt4o"] = turn
            job["annot_path"].write_text(
                json.dumps(annot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

            if turn.get("has_turn") and turn.get("char_index") is not None:
                agent_text = full[int(turn["char_index"]) :].strip()
                span = "after_semantic_turn"
            else:
                # from user interrupt end
                if interrupt_end is None or not job["wav"].is_file():
                    agent_text = full  # fallback
                    span = "full_asr_fallback_no_interrupt_end"
                else:
                    meta["slice_start_s"] = interrupt_end
                    tmp = None
                    try:
                        tmp = slice_wav(job["wav"], interrupt_end)
                        if tmp is not None:
                            agent_text = asr_wav(tmp, asr_url=asr_url, language=lang)
                            span = "after_interrupt_end"
                        else:
                            agent_text = ""
                            span = "after_interrupt_end_empty_slice"
                    finally:
                        if tmp is not None:
                            tmp.unlink(missing_ok=True)

    meta["score_span"] = span
    meta["agent_text_scored"] = agent_text

    content = gpt_content_score(
        trial_id=tid,
        scenario=str(trial.get("scenario") or "agent_interrupted_by_user"),
        language=lang,
        profile=profile,
        user_transcript=user_ref,
        agent_transcript=agent_text,
        expected=expected,
        hidden=hidden,
        api=api,
    )
    content["agent_text_source"] = "interrupted_segment"
    content["interrupted_score_span"] = span

    # merge scores.json
    if job["scores_path"].is_file():
        doc = json.loads(job["scores_path"].read_text(encoding="utf-8"))
    else:
        doc = {}
    doc.setdefault("trial_id", tid)
    doc.setdefault("model_name", job["model"])
    doc["content"] = content
    doc["content_interrupted_meta"] = meta
    job["scores_path"].write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "ok": bool(content.get("available") and content.get("score") is not None),
        "score": content.get("score"),
        "span": span,
        "kind": kind,
        "trial": tid,
        "model": job["model"],
        "rationale": (content.get("rationale") or "")[:200],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--asr-url", default=ASR_URL_DEFAULT)
    ap.add_argument(
        "--kinds",
        nargs="+",
        default=None,
        help="Optional filter: clear_stop no_clear_stop brief_pause_only ...",
    )
    args = ap.parse_args()
    root = args.root.resolve()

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

    jobs = collect_jobs(root, args.models, force=args.force)
    if args.kinds:
        want = set(args.kinds)
        filtered = []
        for j in jobs:
            kind = json.loads(j["annot_path"].read_text()).get("kind")
            if kind in want:
                filtered.append(j)
        jobs = filtered

    if args.limit > 0:
        jobs = jobs[: args.limit]

    print(
        f"pending={len(jobs)} workers={args.workers} model={api['model']} "
        f"base={api['base_url']}",
        flush=True,
    )
    if args.dry_run:
        for j in jobs[:20]:
            a = json.loads(j["annot_path"].read_text())
            print(" ", j["model"], j["trial_dir"].name, a.get("kind"))
        return 0

    ok = err = 0
    t0 = time.time()
    report_path = root / "annotations" / "interrupted_content_eval_report.jsonl"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_f = report_path.open("w", encoding="utf-8")

    def _run(job: dict) -> dict:
        try:
            return process_one(job, api=api, asr_url=args.asr_url)
        except Exception as exc:
            return {
                "ok": False,
                "score": None,
                "span": None,
                "kind": None,
                "trial": job["trial_dir"].name,
                "model": job["model"],
                "rationale": str(exc),
            }

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(_run, j): j for j in jobs}
        done = 0
        n = len(jobs)
        for fut in as_completed(futs):
            out = fut.result()
            done += 1
            if out.get("ok"):
                ok += 1
            else:
                err += 1
                print(
                    f"FAIL {out.get('model')} {out.get('trial')}: {out.get('rationale')}",
                    flush=True,
                )
            report_f.write(json.dumps(out, ensure_ascii=False) + "\n")
            if done % 20 == 0 or done == n:
                print(
                    f"[{done}/{n}] ok={ok} err={err} "
                    f"{done/(time.time()-t0):.2f}/s",
                    flush=True,
                )

    report_f.close()
    print(f"DONE ok={ok} err={err} elapsed={time.time()-t0:.1f}s report={report_path}")
    return 0 if err == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
