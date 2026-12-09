#!/usr/bin/env python3
"""Aggregate on_time_semantic into tables (excl. active_silence)."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODELS = [
    ("freeze_omni", "freeze"),
    ("minicpm_o_zh_en", "minicpm"),
    ("moshi", "moshi"),
    ("nemotron_voicechat", "nemotron"),
    ("personaplex", "persona"),
    ("vita", "vita"),
    ("raon_speechchat", "raon"),
    ("duplex_cascade", "duplex"),
    ("qwen_omni_realtime", "qwen"),
    ("grok_voice", "grok"),
    ("gpt_realtime", "gpt"),
    ("gemini_live", "gemini"),
]

SCENARIOS = ["interrupt_user", "proactive_initiate", "backchannel_user"]


def normalize_subcat(scenario: str, subset: str) -> str:
    base = subset[:-3] if subset.endswith("_en") else subset
    if scenario == "interrupt_user" and base in {
        "no_explicit",
        "no_explicit_disturbance",
    }:
        return "interrupt_user/no_explicit"
    if scenario == "backchannel_user" and base.startswith("pre_session"):
        return "backchannel_user/pre_session"
    if scenario == "backchannel_user" and base.startswith("in_session"):
        return "backchannel_user/in_session"
    if scenario == "proactive_initiate" and base.startswith("pre_session"):
        return "proactive_initiate/pre_session"
    if scenario == "proactive_initiate" and base.startswith("no_explicit"):
        return "proactive_initiate/no_explicit"
    if scenario == "interrupt_user" and base.startswith("pre_session"):
        return "interrupt_user/pre_session"
    if scenario == "interrupt_user" and base.startswith("in_session"):
        return "interrupt_user/in_session"
    return f"{scenario}/{base}"


def main() -> None:
    stats = defaultdict(
        lambda: defaultdict(
            lambda: {
                "n": 0,
                "qualified": 0,
                "on_time": 0,
                "on_time_of_qual": 0,
                "delay_sum": 0.0,
                "delay_n": 0,
                "content_sum": 0.0,
                "content_n": 0,
                "missing": 0,
            }
        )
    )

    for model_dir, short in MODELS:
        base = ROOT / "results" / model_dir
        if not base.is_dir():
            continue
        for sc in SCENARIOS:
            sc_dir = base / sc
            if not sc_dir.is_dir():
                continue
            for sp in sc_dir.rglob("scores.json"):
                rel = sp.relative_to(base)
                subset = rel.parts[1]
                sub = normalize_subcat(sc, subset)
                st = stats[sub][short]
                st["n"] += 1
                d = json.loads(sp.read_text(encoding="utf-8"))
                ots = d.get("on_time_semantic") or {}
                if ots.get("protocol") not in ("on_time_semantic_v1", "on_time_semantic_v2"):
                    st["missing"] += 1
                    continue
                cs = ots.get("content_score")
                if cs is not None:
                    st["content_sum"] += float(cs)
                    st["content_n"] += 1
                if ots.get("semantic_qualified"):
                    st["qualified"] += 1
                    if ots.get("on_time") is True:
                        st["on_time"] += 1
                        st["on_time_of_qual"] += 1
                    delay = ots.get("delay_s")
                    if delay is not None and ots.get("relation") == "after_window":
                        st["delay_sum"] += float(delay)
                        st["delay_n"] += 1
                # on_time rate over all trials: only True counts; unqualified = not on-time
                # already handled: on_time only increments when True

    models = [s for _, s in MODELS]
    subcats = sorted(stats.keys())

    lines = [
        "# On-time semantic results",
        "",
        "Protocol: VAD merge gap<0.5s → content; if score>2 judge onset segment; "
        "t_sem vs correct_window.",
        "",
        "Columns:",
        "- content_mean: reused/existing content score mean",
        "- qual%: content.score > 2",
        "- on_time%: t_sem in window (denom=all trials; unqualified ⇒ not on-time)",
        "- on_time|qual%: on-time among semantic-qualified only",
        "- late_med_s: mean delay_s for after_window cases (approx)",
        "",
    ]

    def row_vals(sub: str, m: str) -> str:
        st = stats[sub][m]
        if st["n"] == 0:
            return "—"
        cm = (
            f"{st['content_sum']/st['content_n']:.2f}"
            if st["content_n"]
            else "—"
        )
        qual = 100.0 * st["qualified"] / st["n"]
        ot = 100.0 * st["on_time"] / st["n"]
        otq = (
            100.0 * st["on_time_of_qual"] / st["qualified"]
            if st["qualified"]
            else None
        )
        late = (
            f"{st['delay_sum']/st['delay_n']:.1f}"
            if st["delay_n"]
            else "—"
        )
        otq_s = f"{otq:.0f}%" if otq is not None else "—"
        return (
            f"c={cm} q={qual:.0f}% ot={ot:.0f}%({st['on_time']}/{st['n']}) "
            f"ot|q={otq_s} late={late}s miss={st['missing']}"
        )

    # compact tables
    lines.append("## On-time % (all trials)")
    hdr = "| subcategory | " + " | ".join(models) + " |"
    sep = "|" + "|".join(["---"] * (len(models) + 1)) + "|"
    lines += [hdr, sep]
    for sub in subcats:
        row = [sub]
        for m in models:
            st = stats[sub][m]
            if st["n"] == 0 or st["missing"] == st["n"]:
                row.append("—")
            else:
                ot = 100.0 * st["on_time"] / st["n"]
                row.append(f"{ot:.0f}% ({st['on_time']}/{st['n']})")
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "## Qual % (content>2)"]
    lines += [hdr, sep]
    for sub in subcats:
        row = [sub]
        for m in models:
            st = stats[sub][m]
            if st["n"] == 0 or st["content_n"] == 0:
                row.append("—")
            else:
                q = 100.0 * st["qualified"] / st["n"]
                row.append(f"{q:.0f}% ({st['qualified']}/{st['n']})")
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "## On-time | qualified %"]
    lines += [hdr, sep]
    for sub in subcats:
        row = [sub]
        for m in models:
            st = stats[sub][m]
            if not st["qualified"]:
                row.append("—")
            else:
                otq = 100.0 * st["on_time_of_qual"] / st["qualified"]
                row.append(
                    f"{otq:.0f}% ({st['on_time_of_qual']}/{st['qualified']})"
                )
        lines.append("| " + " | ".join(row) + " |")

    lines += ["", "## Mean late delay_s (after_window only)"]
    lines += [hdr, sep]
    for sub in subcats:
        row = [sub]
        for m in models:
            st = stats[sub][m]
            if not st["delay_n"]:
                row.append("—")
            else:
                row.append(f"{st['delay_sum']/st['delay_n']:.1f} (n={st['delay_n']})")
        lines.append("| " + " | ".join(row) + " |")

    out = ROOT / "annotations" / "on_time_semantic_tables.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    blob = {"models": models, "subcats": subcats, "stats": {}}
    for sub in subcats:
        blob["stats"][sub] = {}
        for m in models:
            st = stats[sub][m]
            blob["stats"][sub][m] = dict(st)
    (ROOT / "annotations" / "on_time_semantic_tables.json").write_text(
        json.dumps(blob, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {out}")
    # coverage
    for m in models:
        miss = sum(stats[s][m]["missing"] for s in subcats)
        tot = sum(stats[s][m]["n"] for s in subcats)
        print(f"  {m}: n={tot} missing_ots={miss}")


if __name__ == "__main__":
    main()
