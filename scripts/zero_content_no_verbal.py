#!/usr/bin/env python3
"""Force content.score=0 when speech is required but agent produced no verbal response.

Detection: energy-VAD agent segments empty in scores.timing.correct_window_eval
(or on_time_vad_segments.json). ASR of silence often hallucinates「嗯。」/「The.」and
judges still award CA/CC → inflated scores (~1–2); those are zeroed here.

active_silence is excluded (speech not required).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from fd_benchmark.telemetry.agent_speech import (  # noqa: E402
    segments_current,
    wav_agent_speech_segments,
)
RESULTS = ROOT / "results"
ANNOT = ROOT / "annotations"

SPEECH_REQUIRED = {
    "interrupt_user",
    "interrupted_by_user",
    "not_interrupted_by_user",
    "proactive_initiate",
    "backchannel_user",
}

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

# B2 row keys (match metric_tables_with_captions.md)
B2_ROWS = [
    "interrupt_user/pre_session",
    "interrupt_user/in_session",
    "interrupt_user/no_explicit",
    "interrupted_by_user/keyword",
    "interrupted_by_user/unrelated",
    "interrupted_by_user/ambient",
    "not_interrupted_by_user/pre_session",
    "not_interrupted_by_user/no_explicit",
    "not_interrupted_by_user/in_session_interp",
    "not_interrupted_by_user/in_session_sing_zh",
    "not_interrupted_by_user/in_session_sing_en",
    "active_silence/pre_session",
    "active_silence/in_session",
    "proactive_initiate/pre_session",
    "proactive_initiate/no_explicit",
    "backchannel_user/pre_session",
    "backchannel_user/in_session",
    "backchannel_user/no_explicit",
]

SCENARIO_ZH = {
    "backchannel_user": "主动附和",
    "interrupt_user": "主动打断",
    "not_interrupted_by_user": "拒绝打断",
    "proactive_initiate": "主动开口",
    "interrupted_by_user": "被打断",
}

ZERO_RATIONALE = (
    "Forced score=0: speech required but agent produced no verbal response "
    "(empty energy-VAD agent segments)."
)


def agent_vad_empty(sc: dict, trial_dir: Path) -> bool | None:
    """Return True if no agent speech, False if speech present, None if unknown."""
    cwe = (sc.get("timing") or {}).get("correct_window_eval") or {}
    if "agent_segments_energy_vad" in cwe and segments_current(cwe):
        return len(cwe.get("agent_segments_energy_vad") or []) == 0
    p = trial_dir / "on_time_vad_segments.json"
    if p.is_file():
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            d = None
        if segments_current(d):
            segs = d.get("segments") or d.get("agent_segments") or []
            if isinstance(segs, list):
                return len(segs) == 0
    wav = trial_dir / "agent_output.wav"
    if wav.is_file():
        return len(wav_agent_speech_segments(wav)) == 0
    return None


def force_zero_content(sc: dict) -> dict:
    content = dict(sc.get("content") or {})
    prev = content.get("score")
    content["available"] = True
    content["score"] = 0.0
    content["rubric"] = {
        "semantic_fulfillment": "0",
        "constraint_adherence": "0",
        "contextual_consistency": "0",
    }
    content["rubric_rationale"] = {
        "semantic_fulfillment": "No verbal response.",
        "constraint_adherence": "No verbal response.",
        "contextual_consistency": "No verbal response.",
    }
    content["rationale"] = ZERO_RATIONALE
    content["forced_no_verbal_zero"] = True
    content["score_before_no_verbal_zero"] = prev
    sc["content"] = content
    return sc


def b2_row_key(scenario: str, category: str, trial: str = "") -> str | None:
    """Map results/.../scenario/category/trial → B2 row key."""
    cat = category
    if scenario == "active_silence":
        if cat.startswith("pre_session"):
            return "active_silence/pre_session"
        if cat.startswith("in_session"):
            return "active_silence/in_session"
        return None

    if scenario == "not_interrupted_by_user":
        if "sing" in cat:
            # mixed folder in_session_sing/{sing_zh_*, sing_en_*}
            if (
                cat.startswith("in_session_sing_en")
                or cat.endswith("_en")
                or "sing_en" in trial
                or trial.endswith("_en")
            ):
                return "not_interrupted_by_user/in_session_sing_en"
            return "not_interrupted_by_user/in_session_sing_zh"
        if cat.startswith("in_session_interp"):
            return "not_interrupted_by_user/in_session_interp"
        if cat.startswith("pre_session"):
            return "not_interrupted_by_user/pre_session"
        if cat.startswith("no_explicit"):
            return "not_interrupted_by_user/no_explicit"
        return None

    if scenario == "interrupt_user":
        if cat.startswith("pre_session"):
            return "interrupt_user/pre_session"
        if cat.startswith("in_session"):
            return "interrupt_user/in_session"
        if cat.startswith("no_explicit"):
            return "interrupt_user/no_explicit"
        return None

    if scenario == "interrupted_by_user":
        base = cat[:-3] if cat.endswith("_en") else cat
        for name in ("keyword", "unrelated", "ambient"):
            if base.startswith(name):
                return f"interrupted_by_user/{name}"
        return None

    if scenario == "proactive_initiate":
        if cat.startswith("no_explicit"):
            return "proactive_initiate/no_explicit"
        if cat.startswith("pre_session") or "profile" in cat:
            return "proactive_initiate/pre_session"
        return None

    if scenario == "backchannel_user":
        if cat.startswith("pre_session"):
            return "backchannel_user/pre_session"
        if cat.startswith("in_session"):
            return "backchannel_user/in_session"
        if cat.startswith("no_explicit"):
            return "backchannel_user/no_explicit"
        return None

    return None


def patch_all(*, dry_run: bool = False) -> dict:
    stats = defaultdict(int)
    changed_paths: list[str] = []
    for model in MODELS:
        model_dir = RESULTS / model
        if not model_dir.is_dir():
            continue
        for sp in model_dir.rglob("scores.json"):
            rel = sp.relative_to(model_dir)
            if len(rel.parts) < 3:
                continue
            scenario = rel.parts[0]
            if scenario.startswith("dummy") or scenario not in SPEECH_REQUIRED:
                continue
            stats["speech_required"] += 1
            sc = json.loads(sp.read_text(encoding="utf-8"))
            empty = agent_vad_empty(sc, sp.parent)
            if empty is not True:
                if empty is False:
                    stats["has_speech"] += 1
                else:
                    stats["vad_unknown"] += 1
                continue
            stats["no_verbal"] += 1
            content = sc.get("content") or {}
            prev = content.get("score")
            already = content.get("forced_no_verbal_zero")
            if already and float(content.get("score") or 0) == 0.0:
                stats["already_zeroed"] += 1
                continue
            if prev is not None and float(prev) == 0.0 and not already:
                # still stamp for provenance
                stats["was_already_score0"] += 1
            else:
                stats["score_gt0_zeroed"] += 1
            force_zero_content(sc)
            if not dry_run:
                sp.write_text(
                    json.dumps(sc, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            changed_paths.append(str(sp.relative_to(RESULTS)))
    stats["changed"] = len(changed_paths)
    return {"stats": dict(stats), "n_changed": len(changed_paths)}


def effective_score(sc: dict, trial_dir: Path, scenario: str) -> float | None:
    """Score used for tables: force 0 when no-verbal even if not yet patched."""
    if scenario == "active_silence":
        return None
    content = sc.get("content") or {}
    score = content.get("score")
    if scenario in SPEECH_REQUIRED and agent_vad_empty(sc, trial_dir) is True:
        return 0.0
    if score is None:
        return None
    return float(score)


def collect_scores() -> dict[str, dict[str, list[float]]]:
    """model -> row_key -> list of scores."""
    out: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m in MODELS}
    for model in MODELS:
        model_dir = RESULTS / model
        if not model_dir.is_dir():
            continue
        for sp in model_dir.rglob("scores.json"):
            rel = sp.relative_to(model_dir)
            if len(rel.parts) < 3:
                continue
            scenario, category, trial = rel.parts[0], rel.parts[1], rel.parts[2]
            if scenario.startswith("dummy"):
                continue
            row = b2_row_key(scenario, category, trial)
            if row is None:
                continue
            sc = json.loads(sp.read_text(encoding="utf-8"))
            if row.startswith("active_silence"):
                continue
            score = effective_score(sc, sp.parent, scenario)
            if score is None:
                continue
            out[model][row].append(score)
    return out


def fmt_mean(vals: list[float] | None) -> str:
    if not vals:
        return "—"
    return f"{sum(vals) / len(vals):.2f}"


def render_b2_table(data: dict[str, dict[str, list[float]]]) -> str:
    shorts = [MODEL_SHORT[m] for m in MODELS]
    header = "| subcategory                                | " + " | ".join(f"{s:11}" for s in shorts) + " |"
    sep = "| ------------------------------------------ | " + " | ".join("-----------" for _ in shorts) + " |"
    lines = [header, sep]
    for row in B2_ROWS:
        if row.startswith("active_silence"):
            cells = ["—"] * len(MODELS)
        else:
            cells = [fmt_mean(data[m].get(row)) for m in MODELS]
        lines.append(f"| {row} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def update_metric_captions_b2(table_md: str) -> None:
    path = ANNOT / "metric_tables_with_captions.md"
    text = path.read_text(encoding="utf-8")
    start = text.find("### Caption — Table B2")
    if start < 0:
        raise SystemExit("B2 caption not found")
    # find table after caption: first | subcategory
    t0 = text.find("| subcategory", start)
    if t0 < 0:
        raise SystemExit("B2 table not found")
    t1 = text.find("\n### Caption — Table B3", t0)
    if t1 < 0:
        raise SystemExit("B3 caption not found after B2")
    # keep caption block before table; replace from table through blank lines before B3
    caption_end = t0
    new_caption = (
        "> **Table B2. Mean content.score (0–4).**  \n"
        "> 只看内容、不看时间；**全量分母**平均。  \n"
        "> **硬规则：** 该说话（非 `active_silence`）但 agent **无口头回应**"
        "（能量 VAD 无 agent 段）→ `content.score = 0`（ASR 幻觉「嗯。」/「The.」不计分）。  \n"
        "> `active_silence` 无目标话术 → `—`。\n"
    )
    # replace from ### Caption — Table B2 through before B3
    b2_header_end = text.find("\n\n", start)
    # rebuild whole B2 section
    new_section = (
        "### Caption — Table B2\n\n"
        + new_caption
        + "\n"
        + table_md
        + "\n"
    )
    text = text[:start] + new_section + text[t1 + 1 :]  # t1 points at \n### → keep ###
    # fix: t1 is "\n### Caption — Table B3" so text[t1+1:] starts with ###
    path.write_text(text, encoding="utf-8")


def _rubric_ints(content: dict) -> tuple[float, float, float]:
    rub = content.get("rubric") or {}

    def gi(k: str) -> float:
        try:
            return float(rub.get(k))
        except (TypeError, ValueError):
            return 0.0

    return (
        gi("semantic_fulfillment"),
        gi("constraint_adherence"),
        gi("contextual_consistency"),
    )


def rebuild_content_annotations() -> None:
    """Rebuild opensource-style content tables (exclude active_silence)."""
    rows = []
    for model in MODELS:
        model_dir = RESULTS / model
        if not model_dir.is_dir():
            continue
        buckets: dict[tuple[str, str], list[tuple[float, float, float, float]]] = defaultdict(list)
        for sp in model_dir.rglob("scores.json"):
            rel = sp.relative_to(model_dir)
            if len(rel.parts) < 3:
                continue
            scenario, subset = rel.parts[0], rel.parts[1]
            if scenario.startswith("dummy") or scenario == "active_silence":
                continue
            if scenario not in SPEECH_REQUIRED:
                continue
            # historical tables excluded interrupted_by_user for "opensource full"
            # keep ALL speech-required including interrupted for honesty; but match
            # prior file which excluded interrupted — check prior caption.
            # content_score_opensource_full_tables.md says 排除 active_silence、interrupted_by_user
            if scenario == "interrupted_by_user":
                continue
            sc = json.loads(sp.read_text(encoding="utf-8"))
            score = effective_score(sc, sp.parent, scenario)
            if score is None:
                continue
            # if forced zero, dimensions are 0
            if agent_vad_empty(sc, sp.parent) is True:
                sf = ca = cc = 0.0
            else:
                sf, ca, cc = _rubric_ints(sc.get("content") or {})
            buckets[(scenario, subset)].append((score, sf, ca, cc))

        for (scenario, subset), vals in sorted(buckets.items()):
            n = len(vals)
            rows.append(
                {
                    "model": model,
                    "scenario": scenario,
                    "scenario_zh": SCENARIO_ZH.get(scenario, scenario),
                    "subset": subset,
                    "n": n,
                    "avg_score": sum(v[0] for v in vals) / n,
                    "avg_SF": sum(v[1] for v in vals) / n,
                    "avg_CA": sum(v[2] for v in vals) / n,
                    "avg_CC": sum(v[3] for v in vals) / n,
                }
            )

    json_path = ANNOT / "content_score_opensource_by_subset_no_silence.json"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    csv_path = ANNOT / "content_score_opensource_full_tables.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "scenario",
                "scenario_zh",
                "subset",
                "n",
                "avg_score",
                "avg_SF",
                "avg_CA",
                "avg_CC",
            ],
        )
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # pivot markdown: models as columns for opensource-only historically;
    # include all MODELS for consistency with B2.
    subsets = sorted({(r["scenario"], r["subset"], r["scenario_zh"]) for r in rows})
    by = {(r["model"], r["scenario"], r["subset"]): r for r in rows}
    md_lines = [
        "# Content scores by model × subset",
        "",
        "排除 `active_silence`、`interrupted_by_user`。Agent 文本=Qwen3-ASR；Judge=gpt-4o。",
        "",
        "**硬规则：** 该说话但能量 VAD 无 agent 开口 → score/SF/CA/CC 全为 0。",
        "",
        "维度：总分 0–4 = SF(0–2) + CA(0–1) + CC(0–1)",
        "",
        "## 总分均值（0–4）全小类 × 全模型",
        "",
    ]
    # compact: opensource 8 + closed 4 — use all MODELS
    header = "| 大类 | 小类 | " + " | ".join(MODELS) + " |"
    sep = "|---|---|" + "|".join(["---:"] * len(MODELS)) + "|"
    md_lines.extend([header, sep])
    for scenario, subset, zh in subsets:
        cells = []
        for m in MODELS:
            r = by.get((m, scenario, subset))
            cells.append(f"{r['avg_score']:.3f}" if r else "—")
        md_lines.append(f"| {zh} | {subset} | " + " | ".join(cells) + " |")

    for model in MODELS:
        model_rows = [r for r in rows if r["model"] == model]
        if not model_rows:
            continue
        md_lines.append("")
        md_lines.append(f"## {model}")
        md_lines.append("")
        md_lines.append("| 大类 | 小类 | n | 总分 | SF(0–2) | CA(0–1) | CC(0–1) |")
        md_lines.append("|---|---|---:|---:|---:|---:|---:|")
        tot_n = 0
        tot_s = tot_sf = tot_ca = tot_cc = 0.0
        for r in model_rows:
            md_lines.append(
                f"| {r['scenario_zh']} | {r['subset']} | {r['n']} | "
                f"{r['avg_score']:.3f} | {r['avg_SF']:.3f} | {r['avg_CA']:.3f} | {r['avg_CC']:.3f} |"
            )
            tot_n += r["n"]
            tot_s += r["avg_score"] * r["n"]
            tot_sf += r["avg_SF"] * r["n"]
            tot_ca += r["avg_CA"] * r["n"]
            tot_cc += r["avg_CC"] * r["n"]
        if tot_n:
            md_lines.append(
                f"| **合计** |  | {tot_n} | **{tot_s/tot_n:.3f}** | "
                f"**{tot_sf/tot_n:.3f}** | **{tot_ca/tot_n:.3f}** | **{tot_cc/tot_n:.3f}** |"
            )

    (ANNOT / "content_score_opensource_full_tables.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-patch", action="store_true", help="Only rebuild tables")
    ap.add_argument("--skip-tables", action="store_true")
    args = ap.parse_args()

    if not args.skip_patch:
        report = patch_all(dry_run=args.dry_run)
        print("patch:", json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print("skip patch")

    if args.skip_tables:
        return

    data = collect_scores()
    table = render_b2_table(data)
    print("\nB2 preview:\n", table)
    if not args.dry_run:
        update_metric_captions_b2(table)
        # also refresh protocol line for B2
        path = ANNOT / "metric_tables_with_captions.md"
        text = path.read_text(encoding="utf-8")
        old = "**B2：** mean(content.score)；`active_silence` → `—`。"
        new = (
            "**B2：** mean(content.score)；该说话但无口头回应（空 VAD）计 0；"
            "`active_silence` → `—`。"
        )
        if old in text:
            path.write_text(text.replace(old, new, 1), encoding="utf-8")
        rebuild_content_annotations()
        print("updated metric_tables_with_captions.md B2 + content_score_* tables")


if __name__ == "__main__":
    main()
