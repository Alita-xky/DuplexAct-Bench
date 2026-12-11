from __future__ import annotations

import contextlib
import json
import logging
from enum import Enum
from pathlib import Path

import yaml

from fd_benchmark.adapters.factory import build_adapter
from fd_benchmark.recording import record_trial
from fd_benchmark.scoring.timing_rules import SUSTAINED_SPEECH_S
from fd_benchmark.scoring.content import build_content_judge
from fd_benchmark.scoring.prosody import EmotionEvaluator
from fd_benchmark.scoring.semantic_turn_judge import (
    SemanticTurnJudge,
    apply_semantic_judge_to_timing,
)
from fd_benchmark.telemetry.timing import TimingScorer, rule_info_for
from fd_benchmark.telemetry.agent_speech import wav_agent_speech_segments
from fd_benchmark.telemetry.vad import VadAnalyzer
from fd_benchmark.types import SpeechSegment
from fd_benchmark.types import (
    ContentEvalRequest,
    EmotionResult,
    TelemetryResult,
    TrialManifest,
    TrialResult,
)

logger = logging.getLogger(__name__)


class RunPhase(str, Enum):
    FULL = "full"
    RECORD = "record"
    SCORE = "score"


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_trial(path: Path) -> TrialManifest:
    with open(path, encoding="utf-8") as f:
        return TrialManifest.model_validate(json.load(f))


class EvaluationPipeline:
    def __init__(
        self,
        *,
        config: dict,
        config_path: Path,
        vad: VadAnalyzer,
        timing: TimingScorer,
        content,
        emotion: EmotionEvaluator,
        output_dir: Path | str,
        results_model_name: str,
        agent_text_source: str = "prefer_model",
        adapter=None,
    ) -> None:
        self.config = config
        self.config_path = config_path
        self.vad = vad
        self.timing = timing
        self.content = content
        self.emotion = emotion
        self.output_dir = Path(output_dir)
        self.results_model_name = results_model_name
        self.agent_text_source = agent_text_source
        self.adapter = adapter

    @classmethod
    def from_config(cls, config_path: Path) -> "EvaluationPipeline":
        cfg = load_config(config_path)
        sr = cfg.get("sample_rate", 16000)
        vad_cfg = cfg.get("vad", {})
        emo_cfg = cfg.get("emotion", {})
        content_cfg = cfg.get("content_judge", {})
        eval_cfg = cfg.get("eval", {})
        adapter = build_adapter(cfg) if cfg.get("adapter") else None
        return cls(
            config=cfg,
            config_path=config_path,
            vad=VadAnalyzer(
                sample_rate=sr,
                threshold=vad_cfg.get("threshold", 0.5),
                min_speech_duration_ms=vad_cfg.get("min_speech_duration_ms", 250),
                min_silence_duration_ms=vad_cfg.get("min_silence_duration_ms", 100),
                backend=vad_cfg.get("backend", "energy"),
                energy_threshold=vad_cfg.get("energy_threshold", 0.02),
            ),
            timing=TimingScorer(),
            content=build_content_judge(content_cfg),
            emotion=EmotionEvaluator(
                enabled=emo_cfg.get("enabled", False),
                sample_rate=sr,
            ),
            output_dir=cfg.get("output_dir", "results"),
            results_model_name=eval_cfg.get(
                "model_name", (cfg.get("adapter") or {}).get("type") or "dummy"
            ),
            agent_text_source=content_cfg.get("agent_text_source", "prefer_model"),
            adapter=adapter,
        )

    @staticmethod
    def _trial_slug(trial: TrialManifest) -> str:
        tid = trial.trial_id
        lang = (trial.language or "zh").lower().split("-")[0]
        if lang != "zh" and not tid.endswith(f"_{lang}"):
            return f"{tid}_{lang}"
        return tid

    def _trial_dir(self, trial: TrialManifest) -> Path:
        """results/<model>/<scenario>/<subset>/<trial_id>/"""
        base = self.output_dir / self.results_model_name
        audio = trial.user_input_audio_path or trial.user_audio_path
        if audio is not None:
            parts = Path(audio).parts
            if len(parts) >= 3 and parts[0] == "data":
                return base / parts[1] / parts[2] / self._trial_slug(trial)

        scenario = str(getattr(trial, "scenario", "") or "")
        scenario_dir = {
            "agent_proactive_initiate": "proactive_initiate",
            "agent_interrupted_by_user": "interrupted_by_user",
            "agent_interrupt_user": "interrupt_user",
            "agent_not_interrupted": "not_interrupted_by_user",
            "agent_resist_interruption": "not_interrupted_by_user",
            "agent_active_silence": "active_silence",
            "agent_proactive_silence": "active_silence",
            "agent_backchannel_user": "backchannel_user",
        }.get(scenario, scenario or "unknown")
        lang = (trial.language or "zh").lower().split("-")[0]
        cond = str(getattr(trial, "condition_type", "") or "unknown")
        subset = f"{cond}_en" if lang != "zh" and not cond.endswith("_en") else cond
        return base / scenario_dir / subset / self._trial_slug(trial)

    async def run_trial(
        self, trial: TrialManifest, phase: RunPhase = RunPhase.SCORE
    ) -> TrialResult:
        if phase == RunPhase.SCORE:
            return await self._score_trial(trial)
        if phase == RunPhase.RECORD:
            await self._record_trial(trial)
            return await self._score_trial(trial)
        await self._record_trial(trial)
        return await self._score_trial(trial)

    async def _record_trial(self, trial: TrialManifest) -> None:
        if self.adapter is None:
            raise RuntimeError(
                "Recording requires adapter in config (e.g. configs/moshi.yaml)"
            )
        root = self.config_path.parent.parent
        session_cfg = self.config.get("session", {})
        try:
            await record_trial(
                root=root,
                trial=trial,
                adapter=self.adapter,
                trial_dir=self._trial_dir(trial),
                sample_rate=int(self.config.get("sample_rate", 16000)),
                chunk_ms=int(self.config.get("chunk_ms", 80)),
                realtime_factor=float(session_cfg.get("stream_realtime_factor", 1.0)),
                tail_wait_s=float(session_cfg.get("tail_wait_s", 12.0)),
                user_cutoff_after_agent_s=float(
                    session_cfg.get("user_cutoff_after_agent_s", 0.0)
                ),
                user_cutoff_min_agent_speech_s=float(
                    session_cfg.get("user_cutoff_min_agent_speech_s", SUSTAINED_SPEECH_S)
                ),
                agent_speech_energy_threshold=float(
                    session_cfg.get("agent_speech_energy_threshold", 800.0)
                ),
                filler_noise_std=float(session_cfg.get("filler_noise_std", 0.002)),
                agent_silence_hang_s=float(session_cfg.get("agent_silence_hang_s", 18.0)),
                post_wav_idle_s=float(session_cfg.get("post_wav_idle_s", 18.0)),
                agent_gap_tolerance_s=float(session_cfg.get("agent_gap_tolerance_s", 0.24)),
                keyword_anchor_timeout_s=float(
                    session_cfg.get("keyword_anchor_timeout_s", 25.0)
                ),
                agent_speech_onset_chunks=int(
                    session_cfg.get("agent_speech_onset_chunks", 2)
                ),
                max_tail_after_user_s=float(
                    session_cfg.get("max_tail_after_user_s", 300.0)
                ),
                max_session_s=float(session_cfg.get("max_session_s", 90.0)),
            )
        finally:
            if getattr(self.adapter, "name", "") in ("freeze_omni", "vita"):
                with contextlib.suppress(Exception):
                    await self.adapter.end_session()

    def _analyze_aligned_channels(
        self, trial_dir: Path, user_wav: Path, agent_wav: Path
    ):
        user_segments = list(self.vad.analyze(user_wav, "user"))
        interrupt_wav = trial_dir / "interrupt_utterance.wav"
        if interrupt_wav.is_file():
            user_segments.extend(self.vad.analyze(interrupt_wav, "user"))
            user_segments.sort(key=lambda s: (s.start_s, s.end_s))
        # The agent track uses the shared agent-speech rule (same as the batch scorers);
        # the configurable VAD above applies to the user track.
        agent_segments = [
            SpeechSegment(speaker="agent", start_s=s["start_s"], end_s=s["end_s"])
            for s in (wav_agent_speech_segments(agent_wav) if Path(agent_wav).is_file() else [])
        ]
        return user_segments, agent_segments

    def _resolve_agent_transcript(
        self, *, model_transcript: str, asr_transcript: str
    ) -> tuple[str, str]:
        model = (model_transcript or "").strip()
        asr = (asr_transcript or "").strip()
        if self.agent_text_source == "model_transcript":
            return model, "model_transcript"
        if self.agent_text_source == "asr":
            return asr, "asr"
        if model:
            return model, "model_transcript"
        return asr, "asr"

    async def _score_trial(self, trial: TrialManifest) -> TrialResult:
        trial_dir = self._trial_dir(trial)
        user_wav = trial_dir / "user_input.wav"
        agent_wav = trial_dir / "agent_output.wav"
        scores_path = trial_dir / "scores.json"
        telemetry_path = trial_dir / "telemetry.json"

        if not agent_wav.is_file():
            raise FileNotFoundError(f"Missing recording at {agent_wav}")

        agent_model_transcript = ""
        meta_path = trial_dir / "session_meta.json"
        session_meta: dict = {}
        if meta_path.is_file():
            session_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            agent_model_transcript = session_meta.get("agent_model_transcript", "")

        user_segments, agent_segments = self._analyze_aligned_channels(
            trial_dir, user_wav, agent_wav
        )
        telemetry = TelemetryResult(
            user_segments=user_segments, agent_segments=agent_segments
        )

        timing = self.timing.score(
            user_segments=user_segments,
            agent_segments=agent_segments,
            event_markers=trial.event_markers,
            ground_truth=trial.ground_truth,
            scenario=str(trial.scenario),
            condition_type=str(trial.condition_type),
            trial_id=trial.trial_id,
            agent_transcript=agent_model_transcript,
            rule_info=rule_info_for(trial, session_meta),
        )

        # interrupted_by_user: prefer existing GPT-4o semantic_turn annotation;
        # only call the judge when acoustic pause failed AND no prior annotation.
        if (
            str(trial.scenario) == "agent_interrupted_by_user"
            and not timing.success
            and (timing.details or {}).get("semantic_judge_needed", True)
        ):
            from fd_benchmark.scoring.semantic_turn_judge import (
                apply_semantic_judge_to_timing,
            )

            existing = None
            # Prefer annotations already written into scores.json on disk.
            if scores_path.is_file():
                try:
                    prev = json.loads(scores_path.read_text(encoding="utf-8"))
                    meta = prev.get("content_interrupted_meta") or {}
                    st = meta.get("semantic_turn_gpt")
                    if not (isinstance(st, dict) and "has_turn" in st):
                        v2 = prev.get("custom_success_v2") or {}
                        st = v2.get("semantic_turn")
                    if isinstance(st, dict) and "has_turn" in st and "error" not in st:
                        existing = {
                            "semantic_turn": bool(st.get("has_turn")),
                            "available": True,
                            "turn_time_s": None,
                            "turn_window_s": (
                                (prev.get("custom_success_v2") or {}).get("window_s")
                                or (meta.get("interrupt_window_s"))
                            ),
                            "evidence": st.get("turn_snippet") or "",
                            "rationale": st.get("rationale") or "",
                            "model": "reused_semantic_turn_gpt",
                            "reused": True,
                        }
                except Exception:
                    existing = None
            if existing is not None:
                timing = apply_semantic_judge_to_timing(timing, existing)
            else:
                span = (timing.details or {}).get("interrupt_span_s") or [0.0, 0.0]
                judge = SemanticTurnJudge()
                judge_result = await judge.judge(
                    trial_id=trial.trial_id,
                    language=trial.language,
                    reference_transcript=trial.reference_transcript or "",
                    agent_transcript=agent_model_transcript,
                    expected_agent_response=(
                        trial.ground_truth.expected_agent_response
                        if trial.ground_truth
                        else None
                    ),
                    interrupt_span_s=[float(span[0]), float(span[1])],
                    user_segments=user_segments,
                    agent_segments=agent_segments,
                )
                timing = apply_semantic_judge_to_timing(timing, judge_result)

        user_transcript = (trial.reference_transcript or "").strip()
        agent_transcript, text_source = self._resolve_agent_transcript(
            model_transcript=agent_model_transcript,
            asr_transcript="",
        )
        primary_event = trial.event_markers[0] if trial.event_markers else None
        gt = trial.ground_truth
        content = await self.content.evaluate(
            ContentEvalRequest(
                trial_id=trial.trial_id,
                scenario=str(trial.scenario),
                language=trial.language,
                profile=trial.profile_text,
                user_transcript=user_transcript,
                agent_transcript=agent_transcript,
                agent_text_source=text_source,
                expected_behavior=str(gt.expected_behavior) if gt else "",
                event_label=primary_event.label if primary_event else "",
                expected_agent_response=gt.expected_agent_response if gt else None,
                hidden_label=gt.hidden_label if gt else None,
            )
        )

        prosody = (
            EmotionResult(available=False, error="Emotion evaluation disabled in config.")
            if not self.emotion.enabled
            else self.emotion.evaluate(agent_wav)
        )

        telemetry_path.write_text(
            telemetry.model_dump_json(indent=2), encoding="utf-8"
        )
        result = TrialResult(
            trial_id=trial.trial_id,
            model_name=self.results_model_name,
            timing=timing,
            content=content,
            prosody=prosody,
            telemetry=telemetry,
            paths={
                "user_wav": str(user_wav),
                "agent_wav": str(agent_wav),
                "telemetry": str(telemetry_path),
                "scores": str(scores_path),
                "mixture_wav": str(trial_dir / "mixture.wav"),
            },
        )
        scores_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        logger.info("Scored trial %s -> %s", trial.trial_id, scores_path)
        return result
