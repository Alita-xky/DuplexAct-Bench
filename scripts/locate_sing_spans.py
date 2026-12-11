#!/usr/bin/env python3
"""Co-singing trials: find where the user's singing starts and ends, and write the correct window.

The user audio of a singing trial is a spoken instruction ("... three, two, one, start") followed by
a GTSinger clip. This script finds the clip in the user audio by cross-correlation with the
original GTSinger recording, then takes the sung words from the clip's GTSinger alignment:

    onset_from_s       = where the clip starts (the countdown is over; agent onsets count from here)
    user_speech_start_s = first sung word
    user_speech_end_s   = last sung word (= deadline_s)

and writes them into each manifest's correct_window (and the event marker). Without --write it
only prints the table.

    python3 scripts/locate_sing_spans.py --data data --gtsinger-dir .cache/gtsinger [--write]

The GTSinger clips are read from --gtsinger-dir (same relative paths as in the manifests after
"GTSinger/"); missing ones are downloaded from the HF dataset AaronZ345/GTSinger.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
SUBSET = Path("not_interrupted_by_user") / "in_session_sing" / "trials"
MIN_PEAK = 0.5  # normalised cross-correlation below this means the clip was not found


def _read(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    if sr != SR and len(x):
        n = int(round(len(x) * SR / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)
    return x


def _clip(gtsinger_dir: Path, rel: str) -> Path:
    p = gtsinger_dir / rel
    if not p.is_file():
        from huggingface_hub import hf_hub_download

        hf_hub_download("AaronZ345/GTSinger", rel, repo_type="dataset", local_dir=str(gtsinger_dir))
    return p


def locate(user: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    """(offset of ref inside user in seconds, normalised correlation peak)."""
    n = 1 << int(np.ceil(np.log2(len(user) + len(ref))))
    c = np.fft.irfft(np.fft.rfft(user, n) * np.conj(np.fft.rfft(ref, n)), n)[: len(user)]
    cs = np.concatenate([[0.0], np.cumsum(user**2)])
    lags = np.arange(len(user))
    energy = cs[np.minimum(lags + len(ref), len(user))] - cs[lags]  # user energy under the clip
    nc = c / (np.sqrt(energy + 1e-12) * np.sqrt((ref**2).sum()))
    lag = int(np.argmax(nc))
    return lag / SR, float(nc[lag])


def sung_words(alignment: list[dict]) -> tuple[float, float]:
    words = [w for w in alignment if w.get("word") not in ("<SP>", "<AP>")]
    return float(words[0]["start_time"]), float(words[-1]["end_time"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--gtsinger-dir", type=Path, default=Path(".cache/gtsinger"))
    ap.add_argument("--write", action="store_true", help="update the manifests")
    args = ap.parse_args()
    root = args.data.absolute().parent  # manifest paths start with data/

    bad = 0
    for tp in sorted((args.data / SUBSET).glob("*.json")):
        d = json.loads(tp.read_text(encoding="utf-8"))
        rel = d["reference_sing_audio"].split("GTSinger/", 1)[1]
        user = _read(root / d["user_audio_path"])
        ref = _read(_clip(args.gtsinger_dir, rel))
        offset, peak = locate(user, ref)
        w0, w1 = sung_words(json.loads((root / d["alignment_json"]).read_text(encoding="utf-8")))
        start, end = round(offset + w0, 3), round(offset + min(w1, len(ref) / SR), 3)
        ok = peak >= MIN_PEAK and end <= len(user) / SR + 0.05
        bad += not ok
        old = d.get("correct_window_s")
        print(f"{d['trial_id']}\tclip_at={offset:.3f}\tpeak={peak:.3f}\tsing={start:.3f}-{end:.3f}"
              f"\told_window={old}{'' if ok else '  NOT FOUND'}")
        if not (ok and args.write):
            continue
        onset_from = round(offset, 3)
        cw = d.setdefault("correct_window", {})
        cw.update({"rule": "resist_in_session_speak_before_user_end", "source": "locate_sing_spans.py",
                   "start_s": onset_from, "end_s": end})
        cw["success_criteria"] = {
            "mode": "agent_onset_before_deadline",
            "onset_from_s": onset_from,
            "user_speech_start_s": start,
            "user_speech_end_s": end,
            "deadline_s": end,
            "description": "agent starts after the countdown and before the user's singing ends",
        }
        d["correct_window_s"] = [onset_from, end]
        d["correct_windows"] = [{"start_s": onset_from, "end_s": end, "label": "user_sing_span"}]
        for m in d.get("event_markers") or []:
            if m.get("label") == "duet_sing_overlap":
                m["t_start_s"], m["t_end_s"] = start, end
        tp.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"not found: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
