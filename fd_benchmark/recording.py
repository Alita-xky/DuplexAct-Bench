from __future__ import annotations

import asyncio
import json
import re
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from fd_benchmark.adapters.base import DuplexModelAdapter
from fd_benchmark.scoring.timing_rules import SUSTAINED_SPEECH_S, user_cut_condition
from fd_benchmark.telemetry.agent_speech import ENERGY_THRESHOLD, FRAME_MS, MAX_GAP_MS
from fd_benchmark.types import AudioChunk, TrialManifest

DEFAULT_FILLER_NOISE_STD = 0.002


def load_wav_int16(path: Path, sample_rate: int) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="int16", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1).astype(np.int16)
    if sr != sample_rate:
        import torch
        import torchaudio

        wav = torch.from_numpy(data.astype(np.float32) / 32768.0).unsqueeze(0)
        wav = torchaudio.functional.resample(wav, sr, sample_rate)
        data = (wav.squeeze(0).numpy() * 32767.0).clip(-32768, 32767).astype(np.int16)
    return data


def mild_noise_pcm(
    n_samples: int,
    std: float = DEFAULT_FILLER_NOISE_STD,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Return int16 mild white noise of length n_samples."""
    n = max(0, int(n_samples))
    if n <= 0:
        return np.zeros(0, dtype=np.int16)
    gen = rng if rng is not None else np.random.default_rng()
    x = gen.normal(0.0, float(std), size=n).astype(np.float32)
    x = np.clip(x, -1.0, 1.0)
    return (x * 32767.0).astype(np.int16)


def noise_chunk(
    sample_rate: int,
    chunk_ms: int,
    t_ms: int,
    std: float = DEFAULT_FILLER_NOISE_STD,
    rng: np.random.Generator | None = None,
) -> AudioChunk:
    n = max(1, int(sample_rate * chunk_ms / 1000))
    pcm = mild_noise_pcm(n, std=std, rng=rng)
    return AudioChunk(pcm=pcm.tobytes(), sample_rate=sample_rate, t_ms=t_ms)


def pcm_to_chunks(
    pcm: np.ndarray,
    sample_rate: int,
    chunk_ms: int,
    t_start_ms: int = 0,
) -> list[AudioChunk]:
    chunk_samples = max(1, int(sample_rate * chunk_ms / 1000))
    chunks: list[AudioChunk] = []
    t_ms = t_start_ms
    for start in range(0, len(pcm), chunk_samples):
        piece = pcm[start : start + chunk_samples].astype(np.int16, copy=False)
        chunks.append(
            AudioChunk(pcm=piece.tobytes(), sample_rate=sample_rate, t_ms=t_ms)
        )
        t_ms += chunk_ms
    return chunks


def chunks_to_timeline_pcm(
    chunks: list[AudioChunk],
    sample_rate: int,
    min_duration_s: float = 0.0,
) -> np.ndarray:
    min_samples = int(sample_rate * min_duration_s)
    max_end_ms = 0
    for c in chunks:
        end_ms = int(np.ceil(c.t_ms + len(c.pcm) / 2 / sample_rate * 1000))
        if end_ms > max_end_ms:
            max_end_ms = end_ms
    min_end_ms = int(min_duration_s * 1000)
    total_ms = max(max_end_ms, min_end_ms)
    total_samples = max(min_samples, int(round(total_ms / 1000.0 * sample_rate)))
    buf = np.zeros(total_samples, dtype=np.int16)
    for chunk in chunks:
        pcm = np.frombuffer(chunk.pcm, dtype=np.int16)
        start = int(round(chunk.t_ms / 1000.0 * sample_rate))
        end = min(start + len(pcm), total_samples)
        if end <= start:
            continue
        buf[start:end] = pcm[: end - start]
    return buf


def mix_timelines(user: np.ndarray, agent: np.ndarray) -> np.ndarray:
    n = max(len(user), len(agent))
    u = np.pad(user, (0, max(0, n - len(user))))
    a = np.pad(agent, (0, max(0, n - len(agent))))
    mixed = u.astype(np.float32) + a.astype(np.float32)
    return np.clip(mixed, -32768, 32767).astype(np.int16)


def write_wav(path: Path, pcm: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), pcm.astype(np.int16), sample_rate, subtype="PCM_16")


def resolve_audio_path(root: Path, rel: Path | str | None) -> Path | None:
    if rel is None:
        return None
    p = Path(rel)
    if not p.is_absolute():
        p = root / p
    return p


def stream_mode_for_trial(trial: TrialManifest) -> str:
    scenario = str(trial.scenario)
    if scenario == "agent_interrupt_user":
        return "interrupt_user_cutoff"
    if scenario == "agent_interrupted_by_user":
        cond = str(trial.condition_type or "")
        has_interrupt = bool(trial.interrupt_utterance_audio_path)
        has_anchor = bool(trial.agent_interrupt_anchor)
        tid = str(trial.trial_id or "")
        if cond == "keyword" or has_interrupt or has_anchor or tid.startswith("keyword"):
            return "keyword_two_phase"
    return "continuous"


def _uses_agent_cutoff(trial: TrialManifest, mode: str) -> bool:
    """Cutoff+noise applies to interrupt_user pre_session / in_session."""
    if mode != "interrupt_user_cutoff":
        return False
    return user_cut_condition(str(trial.condition_type or ""))


class _SustainedAgentSpeech:
    """Length of the agent's current speech run on the session clock.

    Uses the benchmark's agent-speech rule (30 ms frames, RMS >= 400, pauses up to
    150 ms bridged), so "the agent has been speaking for 0.6 s" means the same thing
    here as in scoring (timing_rules.sustained_onset).
    """

    def __init__(self) -> None:
        self.run_start_ms: float | None = None
        self.last_loud_end_ms: float | None = None

    def update(self, chunks: list[AudioChunk]) -> float:
        for c in chunks:
            pcm = np.frombuffer(c.pcm, dtype=np.int16).astype(np.float64)
            frame = max(1, int(c.sample_rate * FRAME_MS / 1000))
            for i in range(0, len(pcm), frame):
                fr = pcm[i : i + frame]
                if len(fr) == 0 or float(np.sqrt(np.mean(fr * fr))) < ENERGY_THRESHOLD:
                    continue
                t0 = c.t_ms + i * 1000.0 / c.sample_rate
                t1 = t0 + len(fr) * 1000.0 / c.sample_rate
                if self.last_loud_end_ms is None or t0 - self.last_loud_end_ms > MAX_GAP_MS:
                    self.run_start_ms = t0
                self.last_loud_end_ms = max(t1, self.last_loud_end_ms or t1)
        return self.current_ms()

    def current_ms(self) -> float:
        if self.run_start_ms is None or self.last_loud_end_ms is None:
            return 0.0
        return self.last_loud_end_ms - self.run_start_ms


def _chunk_exact_ms(chunk: AudioChunk) -> float:
    """Duration in ms without rounding (chunk sizes need not be whole milliseconds)."""
    return len(chunk.pcm) / 2 / chunk.sample_rate * 1000.0


async def _drain_adapter_output(
    adapter: DuplexModelAdapter,
    agent_chunks: list[AudioChunk],
    session_t_ms: int | None = None,
    gap_tolerance_ms: int = 240,
) -> list[AudioChunk]:
    """Drain model output and place it on the shared session clock.

    Playback model (changed 2026-12-09, was: every chunk after the first appended
    contiguously, which deleted the silence between responses of systems that only
    send audio while speaking):
    - ``session_t_ms`` is the feeder clock when the audio is drained (its arrival time).
    - Audio that arrives while earlier audio is still playing, or within
      ``gap_tolerance_ms`` of its end (drain-tick / network jitter), continues
      contiguously after it, like a client playback buffer.
    - Audio that arrives later starts at its arrival time, so pauses are kept.
    """
    out = await adapter.drain_output()
    if session_t_ms is None:
        agent_chunks.extend(out)
        return out
    stamped: list[AudioChunk] = []
    arrival = int(session_t_ms)
    if agent_chunks:
        last = agent_chunks[-1]
        last_end = last.t_ms + _chunk_exact_ms(last)
        t = last_end if arrival - last_end <= gap_tolerance_ms else arrival
    else:
        t = arrival
    for c in out:
        stamped.append(
            AudioChunk(pcm=c.pcm, sample_rate=c.sample_rate, t_ms=t)
        )
        agent_chunks.append(stamped[-1])
        t += _chunk_exact_ms(c)  # fractional ms: contiguous audio stays sample-contiguous
    return stamped


async def _apply_barge_in(
    adapter: DuplexModelAdapter,
    agent_chunks: list[AudioChunk],
    now_ms: int,
) -> dict | None:
    """Stop agent playback at ``now_ms`` when the adapter reports a barge-in.

    Audio scheduled at or after ``now_ms`` was never played: it is removed from the agent
    track, and the chunk being played is cut at ``now_ms``. The adapter is then told how
    many samples were played (it clears its own buffer and, for realtime APIs, sends
    ``conversation.item.truncate``). Adapters without ``pop_barge_in_events`` (models
    that stream their own audio continuously) are left unchanged.
    """
    pop = getattr(adapter, "pop_barge_in_events", None)
    if pop is None:
        return None
    events = pop()
    if not events:
        return None
    kept: list[AudioChunk] = []
    dropped_ms = 0
    for c in agent_chunks:
        d = _chunk_exact_ms(c)
        if c.t_ms >= now_ms:
            dropped_ms += d
            continue
        if c.t_ms + d > now_ms:
            keep = int(round((now_ms - c.t_ms) / 1000.0 * c.sample_rate))
            dropped_ms += c.t_ms + d - now_ms
            if keep <= 0:
                continue
            c = AudioChunk(pcm=c.pcm[: keep * 2], sample_rate=c.sample_rate, t_ms=c.t_ms)
        kept.append(c)
    info: dict = {"t_ms": int(now_ms), "events": [e.get("type") for e in events],
                  "dropped_ms": int(dropped_ms)}
    if dropped_ms <= 0:
        return info  # agent was not playing: nothing to stop
    agent_chunks[:] = kept
    hook = getattr(adapter, "on_playback_interrupted", None)
    if hook is not None:
        played = sum(len(c.pcm) // 2 for c in kept)
        info["adapter"] = await hook(played_total_samples=played)
    return info


def _chunk_rms(chunk: AudioChunk) -> float:
    pcm = np.frombuffer(chunk.pcm, dtype=np.int16).astype(np.float32)
    if pcm.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(pcm * pcm)))


def _any_loud(chunks: list[AudioChunk], threshold: float) -> bool:
    return any(_chunk_rms(c) >= threshold for c in chunks)


def _agent_active_recently(
    agent_chunks: list[AudioChunk],
    threshold: float,
    now_ms: int,
    window_ms: int,
) -> bool:
    """True if any agent chunk in [now_ms - window_ms, now_ms] is above threshold."""
    floor = max(0, now_ms - window_ms)
    recent = [c for c in reversed(agent_chunks) if floor <= c.t_ms <= now_ms]
    if not recent:
        return False
    return _any_loud(recent, threshold)


def _normalize_anchor_text(text: str) -> str:
    s = (text or "").casefold()
    s = re.sub(r"\s+", "", s, flags=re.UNICODE)
    s = re.sub(r"[^\w\u4e00-\u9fff]+", "", s, flags=re.UNICODE)
    return s


def _anchor_occurrence_count(transcript: str, anchor: str | None) -> int:
    a = _normalize_anchor_text(anchor or "")
    if not a:
        return 0
    t = _normalize_anchor_text(transcript or "")
    if not t:
        return 0
    count = 0
    start = 0
    while True:
        idx = t.find(a, start)
        if idx < 0:
            break
        count += 1
        start = idx + len(a)
    return count


def _anchor_in_transcript(transcript: str, anchor: str | None) -> bool:
    return _anchor_occurrence_count(transcript, anchor) > 0


def _user_prompt_text_for_anchor(trial: TrialManifest) -> str:
    """Best-effort user prompt text (not interrupt), for echo-aware anchor matching."""
    ref = str(getattr(trial, "reference_transcript", "") or "")
    if ref:
        # "user question [interrupt @ ...] interrupt text"
        cut = re.split(r"\[interrupt\b", ref, maxsplit=1, flags=re.IGNORECASE)
        if cut and cut[0].strip():
            return cut[0].strip()
    viitor = getattr(trial, "viitor", None)
    if viitor is None:
        extra = getattr(trial, "model_extra", None) or {}
        if isinstance(extra, dict):
            viitor = extra.get("viitor")
    if isinstance(viitor, dict):
        for seg in viitor.get("segments") or []:
            if not isinstance(seg, dict):
                continue
            if str(seg.get("role") or "") in {"user_input", "user"}:
                text = str(seg.get("text") or "").strip()
                if text:
                    return text
    return ""


def _keyword_anchor_reached(
    *,
    agent_transcript: str,
    anchor: str | None,
    user_prompt_text: str,
    agent_has_spoken: bool,
) -> bool:
    """True when the agent is audibly speaking and the anchor appears in agent text.

    Matching is agent-transcript only (never the user prompt). The first
    occurrence is enough: as soon as the agent says the keyword while speaking,
    phase-2 may start.
    """
    if not agent_has_spoken:
        return False
    # user_prompt_text kept for call-site compatibility; not used for gating.
    _ = user_prompt_text
    return _anchor_occurrence_count(agent_transcript, anchor) >= 1


def _live_agent_transcript(adapter: DuplexModelAdapter) -> str:
    if hasattr(adapter, "get_agent_transcript"):
        return str(adapter.get_agent_transcript() or "")
    return ""


async def record_trial(
    *,
    root: Path,
    trial: TrialManifest,
    adapter: DuplexModelAdapter,
    trial_dir: Path,
    sample_rate: int = 16000,
    chunk_ms: int = 80,
    realtime_factor: float = 1.0,
    tail_wait_s: float = 12.0,
    user_cutoff_after_agent_s: float = 0.0,
    user_cutoff_min_agent_speech_s: float = SUSTAINED_SPEECH_S,
    agent_speech_energy_threshold: float = 800.0,
    filler_noise_std: float = DEFAULT_FILLER_NOISE_STD,
    agent_silence_hang_s: float = 2.5,
    post_wav_idle_s: float = 1.5,
    keyword_anchor_timeout_s: float = 25.0,
    agent_speech_onset_chunks: int = 2,
    max_tail_after_user_s: float = 300.0,
    max_session_s: float = 90.0,
    agent_gap_tolerance_s: float = 0.24,
) -> dict[str, Any]:
    """Stream user audio into the duplex model on a shared session timeline.

    Feeder rules:
    - Prefer trial user wav chunks while available.
    - After wav ends: stream mild white noise while the agent may still talk.
    - Stop when the agent is quiet (hang/idle).
    - Hard cap: ``max_session_s`` (default 90s) on total session audio length.
    - keyword_two_phase: phase1 user_input → wait for transcript anchor (or
      ``keyword_anchor_timeout_s``, default 25s) → play interrupt; then quiet stop.
    - Agent output chunks are re-stamped to the feeder session clock so
      user_input / agent_output / mixture share one timeline for all adapters.
    - Agent Interruption (pre-/in-session): once the agent has been speaking
      continuously for ``user_cutoff_min_agent_speech_s`` (default 0.6 s, the same length
      scoring requires of an interruption; shorter sounds do not count), the rest of the user audio is replaced by
      low noise, ``user_cutoff_after_agent_s`` later (default 0): the user yields.
    """
    trial_dir.mkdir(parents=True, exist_ok=True)
    mode = stream_mode_for_trial(trial)
    apply_cutoff = _uses_agent_cutoff(trial, mode)
    rng = np.random.default_rng(zlib.crc32(trial.trial_id.encode("utf-8")))

    user_main = resolve_audio_path(
        root, trial.user_input_audio_path or trial.user_audio_path
    )
    declared_user = trial.user_input_audio_path or trial.user_audio_path
    if declared_user and (user_main is None or not user_main.is_file()):
        raise FileNotFoundError(
            f"{trial.trial_id}: user audio not found: {declared_user} (resolved under {root})"
        )
    if user_main is not None and user_main.is_file():
        user_pcm = load_wav_int16(user_main, sample_rate)
    else:  # trials without user speech (e.g. Proactive Initiation pre-session)
        user_pcm = mild_noise_pcm(
            int(sample_rate * max(1.0, min(tail_wait_s, 3.0))),
            std=filler_noise_std,
            rng=rng,
        )

    interrupt_pcm: np.ndarray | None = None
    interrupt_path = resolve_audio_path(root, trial.interrupt_utterance_audio_path)
    if interrupt_path and interrupt_path.is_file():
        interrupt_pcm = load_wav_int16(interrupt_path, sample_rate)
    elif trial.interrupt_utterance_audio_path:
        raise FileNotFoundError(
            f"{trial.trial_id}: interrupt audio not found: {trial.interrupt_utterance_audio_path}"
        )

    profile = trial.profile_text if trial.condition_type == "pre_session" else None
    await adapter.start_session(profile=profile)
    # Never inject trial.instruct_text for any adapter. In-session conditions must
    # be conveyed via audio only; text inject unfairly favors Realtime APIs.

    user_chunks: list[AudioChunk] = []
    agent_chunks: list[AudioChunk] = []
    barge_in_log: list[dict] = []
    gap_tolerance_ms = int(round(agent_gap_tolerance_s * 1000))
    agent_started = False
    user_cutoff_at_ms: int | None = None
    sustained = _SustainedAgentSpeech()
    min_agent_speech_ms = max(0.0, user_cutoff_min_agent_speech_s * 1000.0)
    cutoff_trigger_ms: float | None = None

    phase2_started = False
    phase2_start_ms: int | None = None
    anchor_hit = False
    phase2_trigger = "none"
    interrupt_feed_idx = 0

    main_chunks = pcm_to_chunks(user_pcm, sample_rate=sample_rate, chunk_ms=chunk_ms)
    interrupt_chunks: list[AudioChunk] = []
    if interrupt_pcm is not None:
        interrupt_chunks = pcm_to_chunks(
            interrupt_pcm, sample_rate=sample_rate, chunk_ms=chunk_ms
        )

    anchor = trial.agent_interrupt_anchor
    user_prompt_for_anchor = _user_prompt_text_for_anchor(trial)

    async def _send_user(chunk: AudioChunk) -> list[AudioChunk]:
        await adapter.send_input(chunk)
        user_chunks.append(chunk)
        drained = await _drain_adapter_output(
            adapter, agent_chunks, session_t_ms=chunk.t_ms, gap_tolerance_ms=gap_tolerance_ms
        )
        bi = await _apply_barge_in(adapter, agent_chunks, now_ms=chunk.t_ms)
        if bi is not None:
            barge_in_log.append(bi)
        return drained

    def _anchor_ready(now_ms: int) -> bool:
        # Prefer "currently speaking", but also accept that the agent has already
        # started talking: streaming transcripts can land slightly ahead of the
        # latest PCM energy, especially on slower APIs.
        speaking_now = _agent_active_recently(
            agent_chunks,
            agent_speech_energy_threshold,
            now_ms=now_ms,
            window_ms=max(chunk_ms * 8, 1000),
        )
        has_spoken = agent_started or _any_loud(
            agent_chunks, agent_speech_energy_threshold
        )
        return _keyword_anchor_reached(
            agent_transcript=_live_agent_transcript(adapter),
            anchor=anchor,
            user_prompt_text=user_prompt_for_anchor,
            agent_has_spoken=speaking_now or has_spoken,
        )

    max_session_ms = (
        int(max_session_s * 1000) if max_session_s and max_session_s > 0 else None
    )
    keyword_timeout_ms = (
        int(keyword_anchor_timeout_s * 1000)
        if keyword_anchor_timeout_s and keyword_anchor_timeout_s > 0
        else None
    )

    loop = asyncio.get_running_loop()
    pace_t0 = loop.time()
    pace_n = 0

    async def _pace() -> None:
        """Sleep until the next chunk is due: chunk n is sent at t0 + n * chunk_ms."""
        nonlocal pace_n
        pace_n += 1
        if realtime_factor <= 0:
            await asyncio.sleep(0)
            return
        due = pace_t0 + pace_n * chunk_ms / 1000.0 * realtime_factor
        await asyncio.sleep(max(0.0, due - loop.time()))

    # --- Phase 1: stream primary user wav ---
    phase1_hit_session_cap = False
    early_stop_reason = "pending"
    for chunk in main_chunks:
        if max_session_ms is not None and chunk.t_ms >= max_session_ms:
            early_stop_reason = "max_session"
            phase1_hit_session_cap = True
            break

        if (
            apply_cutoff
            and user_cutoff_at_ms is not None
            and chunk.t_ms >= user_cutoff_at_ms
        ):
            chunk = noise_chunk(
                sample_rate,
                chunk_ms,
                t_ms=chunk.t_ms,
                std=filler_noise_std,
                rng=rng,
            )

        drained = await _send_user(chunk)
        if _any_loud(drained, agent_speech_energy_threshold):
            agent_started = True
        if apply_cutoff and user_cutoff_at_ms is None:
            run_ms = sustained.update(drained)
            if sustained.run_start_ms is not None and run_ms >= min_agent_speech_ms:
                # audio that arrives in bursts is scheduled ahead of the feeder clock:
                # cut when the agent has actually played 1 s, not when it arrived
                cutoff_trigger_ms = sustained.run_start_ms + min_agent_speech_ms
                user_cutoff_at_ms = int(max(chunk.t_ms, cutoff_trigger_ms)) + int(
                    user_cutoff_after_agent_s * 1000
                )

        if mode == "keyword_two_phase" and not phase2_started and anchor:
            if _anchor_ready(chunk.t_ms):
                phase2_started = True
                phase2_start_ms = chunk.t_ms
                anchor_hit = True
                phase2_trigger = "anchor"
                await _pace()
                break

        await _pace()

    hang_chunks = max(1, int(round(agent_silence_hang_s * 1000 / chunk_ms)))
    idle_chunks = max(1, int(round(post_wav_idle_s * 1000 / chunk_ms)))
    hang_ms = int(agent_silence_hang_s * 1000)
    last_t = user_chunks[-1].t_ms if user_chunks else 0
    phase1_end_ms = last_t
    agent_speaking = _agent_active_recently(
        agent_chunks,
        agent_speech_energy_threshold,
        now_ms=last_t,
        window_ms=hang_ms,
    )
    heard_agent = agent_started or _any_loud(agent_chunks, agent_speech_energy_threshold)
    quiet_streak = 0
    actual_tail_chunks = 0
    interrupt_done = False
    if mode == "keyword_two_phase" and phase2_started and not interrupt_chunks:
        interrupt_done = True

    loud_streak = 0
    onset_need = max(1, int(agent_speech_onset_chunks))
    max_tail_chunks = max(1, int(round(max_tail_after_user_s * 1000 / chunk_ms)))

    # --- Tail / phase2 loop ---
    for i in range(max_tail_chunks + 1):
        if i > max_tail_chunks:
            early_stop_reason = "max_tail_emergency"
            break

        t_ms = last_t + chunk_ms
        if max_session_ms is not None and t_ms >= max_session_ms:
            early_stop_reason = "max_session"
            break

        if mode == "keyword_two_phase" and not phase2_started:
            if anchor and _anchor_ready(t_ms):
                phase2_started = True
                phase2_start_ms = t_ms
                anchor_hit = True
                phase2_trigger = "anchor"
                interrupt_done = False
            elif (
                keyword_timeout_ms is not None
                and (t_ms - phase1_end_ms) >= keyword_timeout_ms
            ):
                phase2_started = True
                phase2_start_ms = t_ms
                phase2_trigger = "timeout"
                interrupt_done = False

        feeding_interrupt = (
            mode == "keyword_two_phase"
            and phase2_started
            and not interrupt_done
            and interrupt_feed_idx < len(interrupt_chunks)
        )
        if feeding_interrupt:
            src = interrupt_chunks[interrupt_feed_idx]
            chunk = AudioChunk(pcm=src.pcm, sample_rate=src.sample_rate, t_ms=t_ms)
            interrupt_feed_idx += 1
            if interrupt_feed_idx >= len(interrupt_chunks):
                interrupt_done = True
        else:
            chunk = noise_chunk(
                sample_rate,
                chunk_ms,
                t_ms=t_ms,
                std=filler_noise_std,
                rng=rng,
            )

        drained = await _send_user(chunk)
        actual_tail_chunks = i
        last_t = chunk.t_ms

        if _any_loud(drained, agent_speech_energy_threshold):
            loud_streak += 1
            quiet_streak = 0
            if loud_streak >= onset_need:
                agent_speaking = True
                heard_agent = True
        else:
            loud_streak = 0
            quiet_streak += 1
            if agent_speaking and quiet_streak >= hang_chunks:
                agent_speaking = False

        if mode == "keyword_two_phase" and not phase2_started:
            await _pace()
            continue

        if interrupt_done if mode == "keyword_two_phase" else True:
            if (
                not agent_speaking
                and not heard_agent
                and quiet_streak >= idle_chunks
            ):
                early_stop_reason = "wav_done_agent_quiet"
                break
            if (
                not agent_speaking
                and heard_agent
                and quiet_streak >= hang_chunks
            ):
                early_stop_reason = "wav_done_agent_quiet"
                break

        await _pace()

    final_t = user_chunks[-1].t_ms if user_chunks else 0
    await _drain_adapter_output(
        adapter, agent_chunks, session_t_ms=final_t, gap_tolerance_ms=gap_tolerance_ms
    )
    await adapter.end_session()

    user_timeline = chunks_to_timeline_pcm(user_chunks, sample_rate=sample_rate)
    agent_timeline = chunks_to_timeline_pcm(
        agent_chunks,
        sample_rate=sample_rate,
        min_duration_s=len(user_timeline) / sample_rate,
    )
    max_len = max(len(user_timeline), len(agent_timeline))
    if len(user_timeline) < max_len:
        user_timeline = np.pad(user_timeline, (0, max_len - len(user_timeline)))
    if len(agent_timeline) < max_len:
        agent_timeline = np.pad(agent_timeline, (0, max_len - len(agent_timeline)))
    if max_session_ms is not None:
        max_samples = int(sample_rate * max_session_ms / 1000)
        if max_samples > 0:
            user_timeline = user_timeline[:max_samples]
            agent_timeline = agent_timeline[:max_samples]
    mixture_timeline = mix_timelines(user_timeline, agent_timeline)
    if max_session_ms is not None:
        max_samples = int(sample_rate * max_session_ms / 1000)
        if max_samples > 0:
            user_timeline = user_timeline[:max_samples]
            agent_timeline = agent_timeline[:max_samples]
            mixture_timeline = mixture_timeline[:max_samples]

    user_wav = trial_dir / "user_input.wav"
    agent_wav = trial_dir / "agent_output.wav"
    mixture_wav = trial_dir / "mixture.wav"
    write_wav(user_wav, user_timeline, sample_rate)
    write_wav(agent_wav, agent_timeline, sample_rate)
    write_wav(mixture_wav, mixture_timeline, sample_rate)

    agent_transcript = _live_agent_transcript(adapter)
    meta = {
        "trial_id": trial.trial_id,
        "scenario": str(trial.scenario),
        "language": trial.language,
        "stream_mode": mode,
        "apply_agent_cutoff": apply_cutoff,
        "user_cutoff_at_ms": user_cutoff_at_ms,
        "user_cutoff_after_agent_s": user_cutoff_after_agent_s,
        "user_cutoff_min_agent_speech_s": user_cutoff_min_agent_speech_s,
        "user_cutoff_trigger_ms": cutoff_trigger_ms,
        "filler_noise_std": filler_noise_std,
        "agent_silence_hang_s": agent_silence_hang_s,
        "post_wav_idle_s": post_wav_idle_s,
        "agent_speech_onset_chunks": agent_speech_onset_chunks,
        "max_tail_after_user_s": max_tail_after_user_s,
        "max_session_s": max_session_s,
        "audio_cap_ms": max_session_ms,
        "actual_tail_chunks": actual_tail_chunks,
        "early_stop_reason": early_stop_reason,
        "shared_timeline": True,
        "agent_playback_model": "arrival_clock_v2",
        "agent_gap_tolerance_s": agent_gap_tolerance_s,
        "barge_in": barge_in_log,
        "agent_interrupt_anchor": anchor,
        "phase2_started": phase2_started,
        "phase2_start_ms": phase2_start_ms,
        "phase2_trigger": phase2_trigger,
        "anchor_hit": anchor_hit,
        "keyword_anchor_timeout_s": keyword_anchor_timeout_s,
        "agent_model_transcript": agent_transcript,
        "adapter": getattr(adapter, "name", "unknown"),
    }
    meta_path = trial_dir / "session_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    if interrupt_pcm is not None and mode == "keyword_two_phase":
        interrupt_wav = trial_dir / "interrupt_utterance.wav"
        write_wav(interrupt_wav, interrupt_pcm, sample_rate)

    return {
        "user_wav": str(user_wav),
        "agent_wav": str(agent_wav),
        "mixture_wav": str(mixture_wav),
        "session_meta": str(meta_path),
        "agent_transcript": agent_transcript,
    }
