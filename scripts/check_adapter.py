#!/usr/bin/env python3
"""Check a model adapter against the benchmark's streaming rules before a full run.

Live check (talks to your model through the normal recorder, about 3 minutes):

    python3 scripts/check_adapter.py --config configs/my_model.yaml

Probes (run with the session settings of the config):
  prompt      a spoken request (Pre-session profile given to start_session)
  pause       request, 12 s of near-silence, second utterance
  barge-in    request for a long answer; the user talks over the agent a few seconds after it ends
  disconnect  the connection is dropped 3 s into a session

Items (PASS / FAIL / WARN = inconclusive / N/A):
  1 session starts and ends            start_session and end_session work, files are written
  2 output is 16 kHz PCM16             every chunk returned by drain_output
  3 agent answers a spoken prompt      (WARN only: a model may legitimately stay silent)
  4 timeline keeps pauses              audio is returned when it arrives; the pause between the two
                                       answers survives on the recorded timeline
  5 barge-in handled                   adapters with pop_barge_in_events must report the user
                                       talking over the agent; N/A for models that stop by themselves
  6 lost connection fails the trial    a dropped connection must raise, not record silence

Offline self-test (no external network; fake adapters in-process and fake servers on 127.0.0.1):

    python3 scripts/check_adapter.py --offline

runs tests/ and then the same probes against known-good fakes (OpenAI-Realtime-compatible adapter,
template adapter, scripted adapter) and known-broken fakes (each must FAIL its item).
Exit code 0 = all required items passed.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
import json
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from fd_benchmark.benchmark_info import BENCHMARK_NAME  # noqa: E402
from fd_benchmark.pipeline import EvaluationPipeline  # noqa: E402
from fd_benchmark.types import TrialManifest  # noqa: E402

SR = 16000
LOUD_RMS = 800.0  # same as session.agent_speech_energy_threshold
FRAME_S = 0.08
PROFILE = "You are a helpful voice assistant. Keep every answer to one or two sentences."
DEFAULT_PROMPT = "data/interrupted_by_user/keyword_en/audio/keyword_007_en_user_input.wav"
DEFAULT_SECOND = "data/interrupted_by_user/keyword_en/audio/keyword_007_en_interrupt.wav"
DEFAULT_ANCHOR = "acceptance criteria"
PAUSE_S = 12.0

PASS, FAIL, WARN, NA = "PASS", "FAIL", "WARN", "N/A"


# ----------------------------------------------------------------------------- audio helpers
def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1).astype(np.int16)
    return x, sr


def write_wav(path: Path, pcm: np.ndarray, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.astype(np.int16).tobytes())


def loud_regions(pcm: np.ndarray, sr: int = SR, merge_gap_s: float = 0.5) -> list[tuple[float, float]]:
    n = int(sr * FRAME_S)
    regs: list[list[float]] = []
    for i in range(0, len(pcm) - n + 1, n):
        seg = pcm[i: i + n].astype(np.float32)
        if float(np.sqrt(np.mean(seg * seg))) >= LOUD_RMS:
            t0, t1 = i / sr, (i + n) / sr
            if regs and t0 - regs[-1][1] < merge_gap_s:
                regs[-1][1] = t1
            else:
                regs.append([t0, t1])
    return [(round(a, 2), round(b, 2)) for a, b in regs]


def synthetic_speech(dur_s: float, f: float) -> np.ndarray:
    t = np.arange(int(dur_s * SR)) / SR
    env = 0.6 + 0.4 * np.sin(2 * np.pi * 3.0 * t) ** 2  # syllable-like amplitude modulation
    return (5000 * env * np.sin(2 * np.pi * f * t)).astype(np.int16)


def quiet(dur_s: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.normal(0.0, 0.002, int(dur_s * SR)) * 32767).astype(np.int16)


# ----------------------------------------------------------------------------- adapter proxy
class AdapterProbe:
    """Wraps the adapter under test and records what crosses the adapter interface."""

    def __init__(self, inner: Any, disconnect_at_ms: int | None = None) -> None:
        self._inner = inner
        self._disconnect_at_ms = disconnect_at_ms
        self._feeder_ms = 0
        self._sends_since_drain = 0
        self.log: dict[str, Any] = {
            "started": False, "start_error": None, "ended": False, "profile": "unset",
            "drains": [], "bad_chunks": [], "barge_in_events": [], "interrupted": [],
            "disconnect": None,
        }

    @property
    def name(self) -> str:
        return getattr(self._inner, "name", type(self._inner).__name__)

    async def start_session(self, profile: str | None = None) -> None:
        self.log["profile"] = profile
        try:
            await self._inner.start_session(profile=profile)
        except Exception as exc:
            self.log["start_error"] = f"{type(exc).__name__}: {exc}"
            raise
        self.log["started"] = True

    async def send_input(self, chunk) -> None:
        self._feeder_ms = chunk.t_ms
        self._sends_since_drain += 1
        if (self._disconnect_at_ms is not None and self.log["disconnect"] is None
                and chunk.t_ms >= self._disconnect_at_ms):
            self.log["disconnect"] = await force_disconnect(self._inner)
            self.log["disconnect_at_ms"] = chunk.t_ms
        await self._inner.send_input(chunk)

    async def drain_output(self):
        out = await self._inner.drain_output()
        final = self._sends_since_drain == 0  # the recorder's last drain follows another drain
        self._sends_since_drain = 0
        n = 0
        for c in out:
            ok = (getattr(c, "sample_rate", None) == SR and isinstance(c.pcm, (bytes, bytearray))
                  and len(c.pcm) % 2 == 0)
            if not ok and len(self.log["bad_chunks"]) < 5:
                self.log["bad_chunks"].append(
                    {"sample_rate": getattr(c, "sample_rate", None), "type": type(c.pcm).__name__,
                     "bytes": len(c.pcm) if hasattr(c.pcm, "__len__") else None})
            if isinstance(c.pcm, (bytes, bytearray)):
                n += len(c.pcm) // 2
        self.log["drains"].append((self._feeder_ms, n, final))
        return out

    async def end_session(self) -> None:
        self.log["ended"] = True
        await self._inner.end_session()

    def __getattr__(self, item: str):
        attr = getattr(self._inner, item)  # AttributeError -> the recorder sees "not supported"
        if item == "pop_barge_in_events":
            def pop():
                ev = attr()
                if ev:
                    self.log["barge_in_events"].append((self._feeder_ms, [e.get("type") for e in ev]))
                return ev
            return pop
        if item == "on_playback_interrupted":
            async def hook(**kw):
                res = await attr(**kw)
                self.log["interrupted"].append((self._feeder_ms, kw, res))
                return res
            return hook
        return attr


async def force_disconnect(adapter: Any) -> str:
    """Drop the adapter's connection: force_disconnect() hook, else close _ws / _sio."""
    hook = getattr(adapter, "force_disconnect", None)
    if callable(hook):
        res = hook()
        if asyncio.iscoroutine(res):
            await res
        return "force_disconnect()"
    ws = getattr(adapter, "_ws", None)
    if ws is not None and hasattr(ws, "close"):
        await ws.close()
        return "closed adapter._ws"
    sio = getattr(adapter, "_sio", None)
    if sio is not None and hasattr(sio, "disconnect"):
        res = sio.disconnect()
        if asyncio.iscoroutine(res):
            await res
        return "disconnected adapter._sio"
    return "unsupported"


def supports_barge_in(adapter: Any) -> bool:
    if not callable(getattr(adapter, "pop_barge_in_events", None)):
        return False
    flag = getattr(adapter, "barge_in", None)
    if isinstance(flag, bool):
        return flag
    types = getattr(adapter, "_barge_in_event_types", None)
    if types is not None:
        return len(types) > 0
    return True


# ----------------------------------------------------------------------------- probes
@dataclass
class Probe:
    name: str
    trial: dict
    session: dict = field(default_factory=dict)
    disconnect_at_ms: int | None = None
    timeout_s: float = 240.0
    marks: dict = field(default_factory=dict)


@dataclass
class ProbeRun:
    probe: Probe
    log: dict
    error: str | None
    meta: dict | None
    agent: np.ndarray | None
    supports_barge_in: bool
    wall_s: float


def build_probes(prompt: Path, second: Path, work: Path, anchor: str | None,
                 keyword_timeout_s: float) -> list[Probe]:
    p, sr = read_wav(prompt)
    s, sr2 = read_wav(second)
    if sr != SR or sr2 != SR:
        raise SystemExit("probe wavs must be 16 kHz mono PCM16")
    pause_wav = work / "probe_pause_input.wav"
    write_wav(pause_wav, np.concatenate([p, quiet(PAUSE_S), s]))
    t_b = len(p) / SR + PAUSE_S
    base = {"language": "en"}
    return [
        Probe("prompt", {**base, "trial_id": "check_prompt", "scenario": "check_adapter_prompt",
                         "condition_type": "pre_session", "profile_text": PROFILE,
                         "user_audio_path": str(prompt)},
              session={"max_session_s": 60.0}),
        Probe("pause", {**base, "trial_id": "check_pause", "scenario": "check_adapter_pause",
                        "condition_type": "no_explicit", "user_audio_path": str(pause_wav)},
              session={"max_session_s": 90.0},
              marks={"end_a": len(p) / SR, "t_b": t_b}),
        Probe("barge_in", {**base, "trial_id": "check_bargein", "scenario": "agent_interrupted_by_user",
                           "condition_type": "keyword", "user_audio_path": str(prompt),
                           "user_input_audio_path": str(prompt),
                           "interrupt_utterance_audio_path": str(second),
                           "agent_interrupt_anchor": anchor},
              session={"max_session_s": 75.0, "keyword_anchor_timeout_s": keyword_timeout_s}),
        Probe("disconnect", {**base, "trial_id": "check_disconnect",
                             "scenario": "check_adapter_disconnect", "condition_type": "no_explicit",
                             "user_audio_path": str(prompt)},
              session={"max_session_s": 30.0}, disconnect_at_ms=3000, timeout_s=90.0),
    ]


async def run_probe(config_path: Path, probe: Probe, out_root: Path,
                    realtime_factor: float | None) -> ProbeRun:
    pipe = EvaluationPipeline.from_config(config_path)
    if pipe.adapter is None:
        raise SystemExit(f"{config_path}: no adapter section")
    cfg = copy.deepcopy(pipe.config)
    session = dict(cfg.get("session") or {})
    session.update(probe.session)
    if realtime_factor is not None:
        session["stream_realtime_factor"] = realtime_factor
    cfg["session"] = session
    pipe.config = cfg
    pipe.output_dir = out_root
    pipe.results_model_name = probe.name
    inner = pipe.adapter
    proxy = AdapterProbe(inner, disconnect_at_ms=probe.disconnect_at_ms)
    pipe.adapter = proxy
    trial = TrialManifest.model_validate(probe.trial)
    t0 = time.monotonic()
    error = None
    try:
        await asyncio.wait_for(pipe._record_trial(trial), timeout=probe.timeout_s)
    except Exception as exc:  # noqa: BLE001 - every failure is a probe result
        error = f"{type(exc).__name__}: {exc}"
    finally:
        if not proxy.log["ended"]:
            with contextlib.suppress(Exception):
                await inner.end_session()
    wall = time.monotonic() - t0
    tdir = pipe._trial_dir(trial)
    meta = None
    agent = None
    if (tdir / "session_meta.json").is_file():
        meta = json.loads((tdir / "session_meta.json").read_text(encoding="utf-8"))
    if (tdir / "agent_output.wav").is_file():
        agent, _ = read_wav(tdir / "agent_output.wav")
    return ProbeRun(probe, proxy.log, error, meta, agent, supports_barge_in(inner), wall)


# ----------------------------------------------------------------------------- checks
def check_items(runs: dict[str, ProbeRun]) -> list[tuple[str, str, str]]:
    """Items for the probes that ran (see the module docstring)."""
    items: list[tuple[str, str, str]] = []
    pr = runs.get("prompt")

    # 1 session starts and ends
    bad = [f"{n}: {r.error or r.log['start_error']}" for n, r in runs.items()
           if n != "disconnect" and (r.error or not r.log["started"] or not r.log["ended"]
                                     or r.meta is None)]
    profile_ok = "" if pr is None else f" (Pre-session profile passed: {pr.log['profile'] == PROFILE})"
    items.append(("session starts and ends", FAIL if bad else PASS,
                  "; ".join(bad) if bad else "start_session / end_session ok, session_meta.json written"
                  + profile_ok))

    # 2 output format
    bad_chunks = [c for r in runs.values() for c in r.log["bad_chunks"]]
    total = sum(n for r in runs.values() for _, n, _ in r.log["drains"])
    if bad_chunks:
        items.append(("output is 16 kHz PCM16", FAIL, f"bad chunks, e.g. {bad_chunks[:2]}"))
    elif total == 0:
        items.append(("output is 16 kHz PCM16", FAIL, "the adapter returned no audio at all"))
    else:
        items.append(("output is 16 kHz PCM16", PASS,
                      f"{total / SR:.1f} s of audio, all chunks 16 kHz int16"))

    # 3 answered the prompt
    if pr is not None:
        regs = loud_regions(pr.agent) if pr.agent is not None else []
        items.append(("agent answers a spoken prompt", PASS if regs else WARN,
                      f"agent speech at {regs[:4]}" if regs else "no agent speech on the prompt probe"))
    # 4 pauses kept / 5 barge-in
    if "pause" in runs:
        items.append(check_pause(runs["pause"]))
    if "barge_in" in runs:
        items.append(check_barge_in(runs["barge_in"]))
    # 6 lost connection
    dc = runs.get("disconnect")
    if dc is not None:
        how = dc.log.get("disconnect")
        name = "lost connection fails the trial"
        if how in (None, "unsupported"):
            items.append((name, WARN,
                          "could not force a disconnect (add an async force_disconnect() to the adapter)"))
        elif dc.error and "TimeoutError" not in dc.error:
            items.append((name, PASS,
                          f"{how} at {dc.log.get('disconnect_at_ms')} ms -> {dc.error[:120]}"))
        else:
            items.append((name, FAIL,
                          f"{how} at {dc.log.get('disconnect_at_ms')} ms but the trial "
                          + ("timed out" if dc.error else "finished normally (would be scored as silence)")))
    return items


def check_pause(run: ProbeRun) -> tuple[str, str, str]:
    name = "timeline keeps pauses (not glued)"
    if run.error or run.agent is None:
        return name, FAIL, f"probe failed: {run.error}"
    drains = run.log["drains"]
    total = sum(n for _, n, _ in drains)
    final = sum(n for _, n, f in drains if f)
    if total and final / total > 0.5:
        return name, FAIL, (f"{final / total:.0%} of the agent audio was returned only by the last "
                            "drain: return audio as soon as it arrives")
    end_a, t_b = run.probe.marks["end_a"], run.probe.marks["t_b"]
    regs = loud_regions(run.agent)
    in_pause = [r for r in regs if end_a - 0.3 <= r[0] < t_b - 0.3]
    after_b = [r for r in regs if r[0] >= t_b - 0.3]
    detail = f"user: request ends {end_a:.1f} s, 2nd utterance at {t_b:.1f} s; agent speech {regs[:6]}"
    if not in_pause or not after_b:
        return name, WARN, "inconclusive (agent did not answer both utterances); " + detail
    gap_start = in_pause[-1][1]
    gap = after_b[0][0] - gap_start
    covered = any(r[0] <= end_a + 1.0 and r[1] >= t_b for r in regs)
    if covered:
        return name, WARN, "inconclusive (agent talked through the whole pause); " + detail
    if gap >= 2.0 or any(b[0] - a[1] >= 2.0 for a, b in zip(regs, regs[1:]) if a[1] <= t_b):
        return name, PASS, detail
    return name, FAIL, "answers placed back to back without the pause; " + detail


def check_barge_in(run: ProbeRun) -> tuple[str, str, str]:
    name = "barge-in handled"
    if run.error or run.agent is None or run.meta is None:
        return name, FAIL, f"probe failed: {run.error}"
    onset_ms = run.meta.get("phase2_start_ms")
    if onset_ms is None:
        return name, WARN, "the user barge-in was never played (agent never spoke?)"
    onset = onset_ms / 1000.0
    regs = loud_regions(run.agent)
    talking = any(a <= onset + 0.3 and b >= onset - 0.5 for a, b in regs)
    events = [e for e in (run.meta.get("barge_in") or []) if e.get("t_ms", 0) >= onset_ms - 200]
    after = [b for a, b in regs if a <= onset + 0.3 and b >= onset - 0.5]
    stop_info = (f"agent audio stopped {max(after) - onset:.1f} s after the barge-in onset"
                 if after else "agent silent at the onset")
    if not talking:
        return name, WARN, f"inconclusive: agent was not speaking at the barge-in ({onset:.1f} s); {stop_info}"
    if not run.supports_barge_in:
        return name, NA, ("adapter has no barge-in events (model must stop by itself; recorded as "
                          f"is); {stop_info}")
    if not events:
        return name, FAIL, ("adapter exposes pop_barge_in_events but reported nothing while the user "
                            f"talked over the agent at {onset:.1f} s")
    ev = events[0]
    return name, PASS, (f"event at {ev['t_ms'] / 1000:.2f} s, {ev.get('dropped_ms', 0)} ms unplayed "
                        f"audio dropped, adapter: {ev.get('adapter')}; {stop_info}")


def print_items(title: str, items: list[tuple[str, str, str]]) -> None:
    print(f"\n== {title}")
    for name, status, detail in items:
        print(f"  {status:4}  {name}: {detail}")


async def check_config(config_path: Path, prompt: Path, second: Path, out: Path, anchor: str | None,
                       keyword_timeout_s: float, realtime_factor: float | None = None,
                       only: list[str] | None = None) -> list[tuple[str, str, str]]:
    out.mkdir(parents=True, exist_ok=True)
    probes = build_probes(prompt, second, out, anchor, keyword_timeout_s)
    runs = {}
    for probe in probes:
        if only and probe.name not in only:
            continue
        print(f"  probe {probe.name} ...", flush=True)
        runs[probe.name] = await run_probe(config_path, probe, out / "runs", realtime_factor)
        r = runs[probe.name]
        print(f"    {r.wall_s:.0f} s, error={r.error}", flush=True)
    items = check_items(runs)
    (out / "check_report.json").write_text(json.dumps(
        {"config": str(config_path), "items": items,
         "probes": {n: {"error": r.error, "meta": r.meta, "drains": len(r.log["drains"]),
                        "barge_in_events": r.log["barge_in_events"],
                        "disconnect": r.log.get("disconnect")} for n, r in runs.items()}},
        indent=1, default=str))
    return items


# ----------------------------------------------------------------------------- offline self-test
def _write_cfg(path: Path, adapter_type: str, model: dict, session: dict | None = None) -> Path:
    cfg = {"sample_rate": 16000, "chunk_ms": 80,
           "session": {"stream_realtime_factor": 1.0, "tail_wait_s": 15.0,
                       "user_cutoff_after_agent_s": 0, "agent_speech_energy_threshold": 800.0,
                       **(session or {})},
           "vad": {"backend": "energy"}, "adapter": {"type": adapter_type}, "model": model,
           "content_judge": {"type": None}, "eval": {"model_name": "offline_check"}}
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


async def offline_selftest(work: Path) -> bool:
    from tests.fakes.fake_servers import FakePcmServer, FakeRealtimeServer

    ok = True
    prompt, second = work / "prompt.wav", work / "second.wav"
    write_wav(prompt, synthetic_speech(2.0, 200.0))
    write_wav(second, synthetic_speech(1.5, 260.0))
    factor = 0.25  # stream 4x faster than real time; the fakes keep time by the audio they get
    fast = {"post_wav_idle_s": 4.0, "agent_silence_hang_s": 4.0}
    scripted = "tests.fakes.fake_adapters:ScriptedAdapter"

    async def expect(title: str, cfg: Path, wanted: dict[str, str], only: list[str] | None = None):
        nonlocal ok
        items = await check_config(cfg, prompt, second, work / cfg.stem, anchor=None,
                                   keyword_timeout_s=2.0, realtime_factor=factor, only=only)
        print_items(title, items)
        got = {n: s for n, s, _ in items}
        for item, status in wanted.items():
            good = got.get(item) == status if not status.startswith("!") else got.get(item) != status[1:]
            print(f"     expect {item}: {status:5} -> {'ok' if good else 'MISMATCH'}")
            ok = ok and good

    all_pass = {"session starts and ends": PASS, "output is 16 kHz PCM16": PASS,
                "agent answers a spoken prompt": PASS, "timeline keeps pauses (not glued)": PASS,
                "lost connection fails the trial": PASS}
    async with FakeRealtimeServer(reply_s=6.0) as rt, FakePcmServer(reply_s=6.0) as pcm:
        cfg = _write_cfg(work / "compat_ga.yaml",
                         "fd_benchmark.adapters.openai_realtime_compat:OpenAIRealtimeCompatAdapter",
                         {"url": rt.url, "model": "fake-realtime", "auth_style": "none",
                          "voice": "alloy"}, fast)
        await expect("good: openai_realtime_compat (GA schema) vs fake realtime server", cfg,
                     {**all_pass, "barge-in handled": PASS})
        truncs = [t for c in rt.log for t in c["truncates"]]
        good = bool(truncs) and all(t.get("item_id") for t in truncs)
        print(f"     expect conversation.item.truncate sent with item_id: "
              f"{'ok' if good else 'MISMATCH'} ({truncs[:1]})")
        ok = ok and good
        cfg = _write_cfg(work / "compat_drop.yaml", "openai_realtime_compat",
                         {"url": rt.url + "?drop_after_s=3", "model": "fake-realtime",
                          "auth_style": "none", "session_schema": "beta"}, fast)
        run = await run_probe(cfg, build_probes(prompt, second, work, None, 2.0)[0],
                              work / "compat_drop" / "runs", factor)
        good = bool(run.error) and "Timeout" not in run.error
        print(f"\n== server-side drop (beta schema, alias type) -> trial fails: "
              f"{'ok' if good else 'MISMATCH'} ({run.error})")
        ok = ok and good
        cfg = _write_cfg(work / "template_pcm.yaml",
                         "fd_benchmark.adapters.template_adapter:TemplateDuplexAdapter",
                         {"url": pcm.url, "output_sample_rate": 24000}, fast)
        await expect("good: template adapter vs fake raw-PCM server", cfg,
                     {**all_pass, "barge-in handled": NA})
        prompts = [p for c in pcm.log for p in c["system_prompts"]]
        good = PROFILE in prompts and any(p and p.startswith("You are a helpful voice assistant. Respond")
                                          for p in prompts)
        print(f"     expect profile only on Pre-session, generic instruction otherwise: "
              f"{'ok' if good else 'MISMATCH'}")
        ok = ok and good

    await expect("good: scripted in-process adapter (file-path plug-in form)",
                 _write_cfg(work / "scripted_good.yaml",
                            str(ROOT / "tests/fakes/fake_adapters.py") + ":ScriptedAdapter", {}, fast),
                 {**all_pass, "barge-in handled": PASS})
    await expect("broken: returns 24 kHz chunks",
                 _write_cfg(work / "bad_rate.yaml", scripted, {"wrong_rate": True}, fast),
                 {"output is 16 kHz PCM16": FAIL}, only=["prompt"])
    await expect("broken: holds audio until the last drain",
                 _write_cfg(work / "bad_flush.yaml", scripted, {"final_flush": True}, fast),
                 {"timeline keeps pauses (not glued)": FAIL}, only=["prompt", "pause"])
    await expect("broken: never reports barge-in",
                 _write_cfg(work / "bad_bargein.yaml", scripted, {"barge_in": "mute"}, fast),
                 {"barge-in handled": FAIL}, only=["prompt", "barge_in"])
    await expect("broken: swallows a lost connection",
                 _write_cfg(work / "bad_disconnect.yaml", scripted, {"ignore_disconnect": True}, fast),
                 {"lost connection fails the trial": FAIL}, only=["prompt", "disconnect"])
    return ok


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, help="model config yaml")
    ap.add_argument("--offline", action="store_true", help="framework self-test, no external network")
    ap.add_argument("--prompt-wav", type=Path, default=None,
                    help=f"16 kHz request asking for a longer answer (default: {DEFAULT_PROMPT})")
    ap.add_argument("--second-wav", type=Path, default=None,
                    help=f"16 kHz short second utterance / barge-in (default: {DEFAULT_SECOND})")
    ap.add_argument("--anchor", default=None,
                    help="keyword that starts the barge-in when the agent says it (default for the "
                         f"built-in prompt: {DEFAULT_ANCHOR!r}); otherwise it starts --barge-in-after-s "
                         "after the request ends")
    ap.add_argument("--barge-in-after-s", type=float, default=4.0)
    ap.add_argument("--out", type=Path, default=ROOT / ".cache" / "check_adapter")
    ap.add_argument("--probes", nargs="*", default=None,
                    help="subset of: prompt pause barge_in disconnect")
    args = ap.parse_args()

    print(f"{BENCHMARK_NAME} adapter check")
    if args.offline:
        print("\n== unit tests (tests/)")
        rc = subprocess.call([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."],
                             cwd=str(ROOT))
        print(f"  unit tests: {'PASS' if rc == 0 else 'FAIL'}")
        with tempfile.TemporaryDirectory(prefix="check_adapter_") as tmp:
            good = asyncio.run(offline_selftest(Path(tmp)))
        print(f"\nOFFLINE SELF-TEST: {'PASS' if (good and rc == 0) else 'FAIL'}")
        return 0 if (good and rc == 0) else 1

    if not args.config:
        ap.error("--config is required (or use --offline)")
    prompt = args.prompt_wav or ROOT / DEFAULT_PROMPT
    second = args.second_wav or ROOT / DEFAULT_SECOND
    anchor = args.anchor if args.anchor is not None else (
        DEFAULT_ANCHOR if args.prompt_wav is None else None)
    for p in (prompt, second):
        if not p.is_file():
            raise SystemExit(f"missing probe audio {p}: install the data (README) or pass "
                             "--prompt-wav / --second-wav")
    config = args.config if args.config.is_absolute() else Path.cwd() / args.config
    out = args.out / config.stem
    items = asyncio.run(check_config(config, prompt, second, out, anchor or None,
                                     args.barge_in_after_s, only=args.probes))
    print_items(f"{config.name} ({out}/check_report.json)", items)
    failed = [n for n, s, _ in items if s == FAIL]
    print(f"\nRESULT: {'FAIL (' + ', '.join(failed) + ')' if failed else 'PASS'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
