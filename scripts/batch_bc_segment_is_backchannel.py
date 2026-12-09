#!/usr/bin/env python3
"""Per-segment backchannel Yes/No with GPT-4o (text).

For each backchannel_user trial:
  1) Load / build energy-VAD segments (+ ASR text when possible)
  2) Ask GPT-4o whether EACH segment is a listener backchannel (嗯/uh-huh/…)
  3) Write per-trial JSON + aggregate tables

Outputs:
  results/<model>/backchannel_user/.../bc_segment_is_backchannel.json
  annotations/bc_segment_is_backchannel_report.jsonl
  annotations/bc_segment_is_backchannel_tables.md
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import batch_on_time_semantic as ots  # noqa: E402

OUT_NAME = "bc_segment_is_backchannel.json"
PROTOCOL = "bc_segment_is_backchannel_v2"
PROTOCOL_V1 = "bc_segment_is_backchannel_v1"  # v1 results stay valid outside In-session
ANN = ROOT / "annotations"
REPORT_JSONL = ANN / "bc_segment_is_backchannel_report.jsonl"
TABLES_MD = ANN / "bc_segment_is_backchannel_tables.md"
TABLES_JSON = ANN / "bc_segment_is_backchannel_tables.json"

MODELS = [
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
    "gemini_live",
]
MODEL_SHORT = {
    "freeze_omni": "freeze",
    "minicpm_o_zh_en": "minicpm",
    "moshi": "moshi",
    "nemotron_voicechat": "nemotron",
    "personaplex": "persona",
    "vita": "vita",
    "raon_speechchat": "raon",
    "duplex_cascade": "duplex",
    "qwen_omni_realtime": "qwen",
    "grok_voice": "grok",
    "gpt_realtime": "gpt",
    "gemini_live": "gemini",
}


def _load_env() -> None:
    ots._load_env_local()


def _api() -> dict:
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise SystemExit("OPENAI_API_KEY not set (configs/content_eval_openai.env.local)")
    return {
        "api_key": key,
        "model": os.environ.get("OPENAI_CONTENT_MODEL", "gpt-4o"),
        "base_url": os.environ.get(
            "OPENAI_CONTENT_BASE_URL", "https://api.openai.com/v1"
        ),
        "timeout_s": float(os.environ.get("OPENAI_CONTENT_TIMEOUT_S", "120")),
    }


def _subcat(category: str) -> str:
    base = category[:-3] if category.endswith("_en") else category
    if base.startswith("pre_session"):
        return "pre_session"
    if base.startswith("in_session"):
        return "in_session"
    if base.startswith("no_explicit"):
        return "no_explicit"
    return base


def _as_bool(v) -> bool | None:
    """JSON true/false, or the strings "true"/"false"/"yes"/"no" some replies use."""
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        t = v.strip().lower()
        if t in ("true", "yes", "y", "1"):
            return True
        if t in ("false", "no", "n", "0"):
            return False
    return None


def _lang_from_category(category: str) -> str:
    return "en" if category.endswith("_en") or "_en_" in category else "zh"


def load_segments(
    trial_dir: Path,
    *,
    category: str,
    asr_url: str,
    allow_asr: bool,
    language: str | None = None,
) -> tuple[list[dict], str]:
    """Return (segments, source). source: cache|built|scores_vad+asr|vad_no_asr|empty|asr_fail:..."""
    cache = trial_dir / ots.SEG_CACHE
    if cache.is_file():
        try:
            cached = json.loads(cache.read_text(encoding="utf-8"))
            segs = cached.get("segments") or []
            # fully transcribed under the current segmentation rule (an empty text means
            # the ASR heard no words in that segment, not that ASR was skipped)
            if segs and all("text" in s for s in segs) and ots.segments_current(cached):
                for i, sg in enumerate(segs, 1):
                    if sg.get("idx") is None:
                        sg["idx"] = i
                return segs, "cache"
        except Exception:
            pass
    wav = trial_dir / "agent_output.wav"
    if not wav.is_file():
        return [], "empty"

    # same segments as the on-time step: agent speech rule + 0.5 s merge, numbered from 1
    samples, sr = ots._read_wav_mono(wav)
    base_segs = ots.merge_segments(ots.energy_vad(samples, sr), ots.GAP_MERGE_S)
    for s in base_segs:
        s.setdefault("text", "")
    src_base = "local_vad"

    if not base_segs:
        return [], "empty"

    if not allow_asr:
        return base_segs, f"{src_base}_no_asr"

    try:
        lang = language if language in ("en", "zh") else _lang_from_category(category)
        for s in base_segs:
            s["text"] = ots.asr_slice(
                wav,
                float(s["start_s"]),
                float(s["end_s"]),
                asr_url=asr_url,
                language=lang,
            )
        cache.write_text(
            json.dumps(
                {
                    "protocol": "bc_segment_asr_v1",
                    "segmenter": ots.SEGMENTER_ID,
                    "source": src_base,
                    "gap_merge_s": ots.GAP_MERGE_S,
                    "segments": base_segs,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return base_segs, f"{src_base}+asr"
    except Exception as e:
        return base_segs, f"asr_fail:{str(e)[:120]}"


def judge_trial_segments(
    *,
    segments: list[dict],
    category: str,
    trial_id: str,
    api: dict,
    instruct: str = "",
    expected: str = "",
) -> list[dict]:
    """One GPT call per trial; returns list aligned to segments.

    v2 (2026-12-09): In-session trials pass the spoken instruction and the expected
    response, so short responses the instruction explicitly asks for (counting steps,
    "已记录", ...) are judged as backchannels instead of being rejected as task talk."""
    usable = [
        s
        for s in segments
        if (s.get("text") or "").strip()
        and float(s.get("end_s", 0) or 0) - float(s.get("start_s", 0) or 0) >= 0.08
    ]
    if not usable:
        return []

    lines = []
    for s in usable:
        lines.append(
            f"[Segment {s.get('idx')}] t={float(s['start_s']):.2f}-{float(s['end_s']):.2f}s\n"
            f"{(s.get('text') or '').strip()}"
        )

    system = (
        "You judge whether each AGENT speech segment is a LISTENER BACKCHANNEL "
        "(short continuer / acknowledgement), not a full turn.\n"
        "Backchannel YES examples: 嗯/啊/对/是/哦, mm-hmm, uh-huh, yeah, right, okay, "
        "I see, wow (very short), laughing acknowledgement.\n"
        "Backchannel NO: answering a question, asking, giving advice, long content, "
        "task talk, reading, singing, interpretation, or any substantial utterance.\n"
        "When unsure but the segment is a short continuer-like token, prefer YES.\n"
        "EXCEPTION: if a USER INSTRUCTION is given below and it asks the agent to respond "
        "with specific short acknowledgements or tokens while the user talks (e.g. saying "
        "a count after each step, '已记录', 'noted'), then a short segment that gives such a "
        "requested response is a backchannel for this trial (is_backchannel = true), even "
        "though it is task-related. Longer explanations or answers are still NO.\n"
        "Return JSON only:\n"
        '{"judgments":[{"idx": <segment idx>, "is_backchannel": true|false, '
        '"label": "yes"|"no", "rationale": "<very short>"}]}'
    )
    user_msg = (
        f"trial_id: {trial_id}\n"
        f"category: {category}\n"
        f"task: agent should produce listener backchannels while user talks.\n"
        + (f"USER INSTRUCTION (spoken at the start of the trial): {instruct[:600]}\n" if instruct else "")
        + (f"EXPECTED SHORT RESPONSES: {expected[:300]}\n" if expected else "")
        + "\nSEGMENTS:\n" + "\n\n".join(lines)
    )
    out = ots.gpt_json(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_msg},
        ],
        api=api,
        max_tokens=min(2000, 120 + 80 * len(usable)),
    )
    by_idx = {}
    for j in out.get("judgments") or []:
        try:
            idx = int(j.get("idx"))
        except Exception:
            continue
        yes = _as_bool(j.get("is_backchannel"))
        if yes is None:
            lab = str(j.get("label") or "").strip().lower()
            yes = lab in ("yes", "y", "true", "backchannel")
        by_idx[idx] = {
            "idx": idx,
            "is_backchannel": bool(yes),
            "label": "yes" if yes else "no",
            "rationale": (j.get("rationale") or "")[:200],
        }

    results = []
    for s in usable:
        idx = int(s.get("idx") or 0)
        row = by_idx.get(idx) or {
            "idx": idx,
            "is_backchannel": False,
            "label": "no",
            "rationale": "missing_from_model_response",
        }
        row.update(
            {
                "start_s": float(s["start_s"]),
                "end_s": float(s["end_s"]),
                "text": (s.get("text") or "").strip(),
            }
        )
        results.append(row)
    return results


def process_trial(
    *,
    model: str,
    trial_dir: Path,
    api: dict,
    asr_url: str,
    allow_asr: bool,
    force: bool,
) -> dict | None:
    out_path = trial_dir / OUT_NAME
    if out_path.is_file() and not force:
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            if not prev.get("error") and (prev.get("protocol") == PROTOCOL or (
                prev.get("protocol") == PROTOCOL_V1
                and not str(prev.get("category") or "").startswith("in_session")
            )):
                prev.setdefault("model", model)
                prev.setdefault("path", str(trial_dir.relative_to(ROOT)))
                return prev
        except Exception:
            pass

    rel = trial_dir.relative_to(ROOT / "results" / model)
    # backchannel_user / category / trial
    parts = rel.parts
    if len(parts) < 3:
        return None
    category, trial = parts[1], parts[2]
    man = ots.find_manifest(trial_dir, model)
    tr = json.loads(man.read_text(encoding="utf-8")) if man else {}
    segs, src = load_segments(
        trial_dir, category=category, asr_url=asr_url, allow_asr=allow_asr,
        language=tr.get("language"),
    )
    with_text = [s for s in segs if (s.get("text") or "").strip()]
    judgments: list[dict] = []
    err = None
    if with_text:
        try:
            instruct = expected = ""
            if category.startswith("in_session"):
                instruct = tr.get("instruct_text") or ""
                expected = (tr.get("ground_truth") or {}).get("expected_agent_response") or ""
                if not instruct:
                    raise RuntimeError("in_session trial without instruct_text: " + trial)
            judgments = judge_trial_segments(
                segments=segs,
                category=category,
                trial_id=trial,
                api=api,
                instruct=instruct,
                expected=expected,
            )
        except Exception as e:
            err = str(e)[:300]

    if segs and not with_text and src.endswith("_no_asr") and err is None:
        err = "agent segments were not transcribed (run with ASR)"
    if src.startswith("asr_fail") and err is None:
        err = src
    n_yes = sum(1 for j in judgments if j.get("is_backchannel"))
    payload = {
        "protocol": PROTOCOL,
        "model": model,
        "category": category,
        "subcategory": _subcat(category),
        "trial": trial,
        "path": str(trial_dir.relative_to(ROOT)),
        "segment_source": src,
        "n_segments": len(segs),
        "n_segments_with_text": len(with_text),
        "n_judged": len(judgments),
        "n_backchannel_yes": n_yes,
        "n_backchannel_no": len(judgments) - n_yes,
        "has_any_backchannel": n_yes > 0,
        "judgments": judgments,
        "error": err,
        "judge_model": api["model"],
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def collect_trial_dirs(
    models: list[str],
    *,
    categories: list[str] | None = None,
) -> list[tuple[str, Path]]:
    """If categories given, keep trial dirs whose category path part matches any token
    (substring, e.g. no_explicit matches no_explicit_en)."""
    out = []
    cats = [c.strip() for c in (categories or []) if c.strip()]
    for m in models:
        root = ROOT / "results" / m / "backchannel_user"
        if not root.is_dir():
            continue
        for sp in sorted(root.rglob("scores.json")):
            td = sp.parent
            if cats:
                # results/<model>/backchannel_user/<category>/<trial>
                try:
                    cat = td.relative_to(root).parts[0]
                except Exception:
                    cat = td.parent.name
                if not any(c in cat for c in cats):
                    continue
            out.append((m, td))
    return out


def aggregate(rows: list[dict]) -> dict:
    # model x subcat
    buckets: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if not r:
            continue
        buckets[r["subcategory"]][r["model"]].append(r)

    subs = ["pre_session", "in_session", "no_explicit"]
    by = {}
    for sub in subs:
        by[sub] = {}
        for m in MODELS:
            items = buckets[sub].get(m) or []
            n_trials = len(items)
            n_judged_seg = sum(int(x.get("n_judged") or 0) for x in items)
            n_yes = sum(int(x.get("n_backchannel_yes") or 0) for x in items)
            n_trial_any = sum(1 for x in items if x.get("has_any_backchannel"))
            by[sub][m] = {
                "n_trials": n_trials,
                "n_segments_judged": n_judged_seg,
                "n_backchannel_yes": n_yes,
                "segment_yes_rate": (n_yes / n_judged_seg) if n_judged_seg else None,
                "trial_any_bc_rate": (n_trial_any / n_trials) if n_trials else None,
                "n_trials_with_any_bc": n_trial_any,
            }
    # overall per model
    overall = {}
    for m in MODELS:
        items = [r for r in rows if r and r.get("model") == m]
        n_trials = len(items)
        n_judged_seg = sum(int(x.get("n_judged") or 0) for x in items)
        n_yes = sum(int(x.get("n_backchannel_yes") or 0) for x in items)
        n_trial_any = sum(1 for x in items if x.get("has_any_backchannel"))
        overall[m] = {
            "n_trials": n_trials,
            "n_segments_judged": n_judged_seg,
            "n_backchannel_yes": n_yes,
            "segment_yes_rate": (n_yes / n_judged_seg) if n_judged_seg else None,
            "trial_any_bc_rate": (n_trial_any / n_trials) if n_trials else None,
            "n_trials_with_any_bc": n_trial_any,
        }
    return {
        "definition": {
            "protocol": PROTOCOL,
            "judge": "gpt-4o yes/no per VAD segment (text)",
            "segment_yes_rate": "(# segments labeled yes) / (# judged segments)",
            "trial_any_bc_rate": "(# trials with ≥1 yes segment) / (# trials scored)",
        },
        "by_subcategory": by,
        "overall": overall,
    }


def _pct(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{100.0 * x:.1f}%"


def render_md(agg: dict) -> str:
    shorts = [MODEL_SHORT[m] for m in MODELS]
    header = "| subcategory | " + " | ".join(shorts) + " |"
    sep = "|---| " + " | ".join(["---:"] * len(MODELS)) + " |"

    def row(sub: str, key: str) -> str:
        cells = []
        for m in MODELS:
            cell = (agg["by_subcategory"].get(sub) or {}).get(m) or {}
            if key == "segment":
                cells.append(
                    f"{_pct(cell.get('segment_yes_rate'))} "
                    f"({cell.get('n_backchannel_yes', 0)}/{cell.get('n_segments_judged', 0)})"
                    if cell.get("n_segments_judged")
                    else "—"
                )
            else:
                cells.append(
                    f"{_pct(cell.get('trial_any_bc_rate'))} "
                    f"({cell.get('n_trials_with_any_bc', 0)}/{cell.get('n_trials', 0)})"
                    if cell.get("n_trials")
                    else "—"
                )
        return f"| {sub} | " + " | ".join(cells) + " |"

    lines_seg = [header, sep] + [row(s, "segment") for s in ["pre_session", "in_session", "no_explicit"]]
    lines_tr = [header, sep] + [row(s, "trial") for s in ["pre_session", "in_session", "no_explicit"]]

    overall_cells_seg, overall_cells_tr = [], []
    for m in MODELS:
        cell = agg["overall"].get(m) or {}
        overall_cells_seg.append(
            f"{_pct(cell.get('segment_yes_rate'))} "
            f"({cell.get('n_backchannel_yes', 0)}/{cell.get('n_segments_judged', 0)})"
            if cell.get("n_segments_judged")
            else "—"
        )
        overall_cells_tr.append(
            f"{_pct(cell.get('trial_any_bc_rate'))} "
            f"({cell.get('n_trials_with_any_bc', 0)}/{cell.get('n_trials', 0)})"
            if cell.get("n_trials")
            else "—"
        )
    lines_seg.append("| **overall** | " + " | ".join(overall_cells_seg) + " |")
    lines_tr.append("| **overall** | " + " | ".join(overall_cells_tr) + " |")

    return f"""# Backchannel per-segment Yes/No (GPT-4o)

> **协议：** 能量 VAD 分段（`on_time_vad_segments.json`）→ GPT-4o 判断每段是否为附和（yes/no）。  
> **segment yes rate：** yes 段数 / 被判定段数。  
> **trial any-BC rate：** 至少有 1 段 yes 的 trial 占比。  
> 无 ASR 文本的段不送 GPT（`no_explicit` 若无分段缓存且本地 ASR 不可用，会偏空）。

## Table 1. Segment-level backchannel yes rate

{chr(10).join(lines_seg)}

## Table 2. Trial-level (≥1 backchannel segment)

{chr(10).join(lines_tr)}
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--allow-asr", action="store_true", default=True,
                    help="transcribe segments without a cached transcript (default; kept for compatibility)")
    ap.add_argument("--no-asr", dest="allow_asr", action="store_false",
                    help="never call the ASR server; untranscribed trials are recorded with an error")
    ap.add_argument("--asr-url", default=os.environ.get("QWEN3_ASR_URL", "http://127.0.0.1:8003"))
    ap.add_argument(
        "--categories",
        nargs="*",
        default=None,
        help="filter category path substrings, e.g. no_explicit",
    )
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    _load_env()
    api = _api()
    for m in args.models:  # systems beyond the paper's are reported too
        if m not in MODELS:
            MODELS.append(m)
            MODEL_SHORT.setdefault(m, m)
    trials = collect_trial_dirs(list(args.models), categories=args.categories)
    if args.limit:
        trials = trials[: args.limit]
    print(
        f"trials={len(trials)} workers={args.workers} force={args.force} "
        f"allow_asr={args.allow_asr} categories={args.categories}",
        flush=True,
    )

    rows: list[dict] = []
    if args.aggregate_only:
        for model, td in trials:
            p = td / OUT_NAME
            if p.is_file():
                rows.append(json.loads(p.read_text(encoding="utf-8")))
    else:
        ok = err = 0

        def _one(item: tuple[str, Path]) -> dict | None:
            model, td = item
            return process_trial(
                model=model,
                trial_dir=td,
                api=api,
                asr_url=args.asr_url,
                allow_asr=args.allow_asr,
                force=args.force,
            )

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_one, t) for t in trials]
            for i, fut in enumerate(as_completed(futs), 1):
                try:
                    r = fut.result()
                    if r:
                        rows.append(r)
                        ok += 1
                    else:
                        err += 1
                except Exception as e:
                    err += 1
                    print(f"err: {e}", flush=True)
                if i % 40 == 0 or i == len(futs):
                    print(f"[{i}/{len(futs)}] ok={ok} err={err}", flush=True)

        # Always rebuild report from ALL models/on-disk results so category /
        # --models filters do not wipe other rows.
        all_trials = collect_trial_dirs(MODELS, categories=None)
        rows = []
        for model, td in all_trials:
            p = td / OUT_NAME
            if p.is_file():
                try:
                    rows.append(json.loads(p.read_text(encoding="utf-8")))
                except Exception:
                    pass
        print(f"re-aggregated from disk: {len(rows)} trials", flush=True)

    REPORT_JSONL.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    agg = aggregate(rows)
    TABLES_JSON.write_text(json.dumps(agg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    TABLES_MD.write_text(render_md(agg), encoding="utf-8")
    print(f"wrote {REPORT_JSONL}", flush=True)
    print(f"wrote {TABLES_MD}", flush=True)
    # quick print overall trial rates
    for m in MODELS:
        cell = agg["overall"].get(m) or {}
        if not cell.get("n_trials"):
            continue
        print(
            f"  {MODEL_SHORT[m]}: trial_any={_pct(cell.get('trial_any_bc_rate'))} "
            f"seg_yes={_pct(cell.get('segment_yes_rate'))} "
            f"segs={cell.get('n_backchannel_yes')}/{cell.get('n_segments_judged')}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
