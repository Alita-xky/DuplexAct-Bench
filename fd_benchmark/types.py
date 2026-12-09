from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


@dataclass
class AudioChunk:
    pcm: bytes
    sample_rate: int
    t_ms: int


class Scenario(str, Enum):
    AGENT_INTERRUPT_USER = "agent_interrupt_user"
    AGENT_BACKCHANNEL_USER = "agent_backchannel_user"
    AGENT_INTERRUPTED_BY_USER = "agent_interrupted_by_user"
    AGENT_NOT_INTERRUPTED = "agent_not_interrupted"
    AGENT_PROACTIVE_SILENCE = "agent_proactive_silence"
    AGENT_ACTIVE_SILENCE = "agent_active_silence"
    AGENT_PROACTIVE_INITIATE = "agent_proactive_initiate"


class ConditionType(str, Enum):
    PRE_SESSION = "pre_session"
    IN_SESSION = "in_session"
    NO_EXPLICIT = "no_explicit"


class BehaviorClass(str, Enum):
    RESPOND = "respond"
    RESUME = "resume"
    UNCERTAIN = "uncertain"
    UNKNOWN = "unknown"


class EventMarker(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: str
    t_start_s: float | None = None
    t_end_s: float | None = None
    label: str = ""
    note: str | None = None


class TimingWindow(BaseModel):
    model_config = ConfigDict(extra="allow")

    t_stop_s: tuple[float, float] | list[float] | None = None
    t_react_s: tuple[float, float] | list[float] | None = None
    t_resp_s: tuple[float, float] | list[float] | None = None


class GroundTruth(BaseModel):
    model_config = ConfigDict(extra="allow")

    expected_behavior: str = "respond"
    timing_window: TimingWindow = Field(default_factory=TimingWindow)
    tone_target: str | None = None
    expected_agent_response: str | None = None
    hidden_label: str | None = None
    should_yield_to_user: bool | None = None
    phase_1: dict[str, Any] | None = None
    phase_2: dict[str, Any] | None = None
    silence_threshold_s: float | None = None


class TrialManifest(BaseModel):
    trial_id: str
    scenario: Scenario | str
    condition_type: ConditionType | str
    language: str = "zh"
    profile_text: str | None = None
    instruct_text: str | None = None
    user_audio_path: Path | None = None
    user_input_audio_path: Path | None = None
    interrupt_utterance_audio_path: Path | None = None
    agent_interrupt_anchor: str | None = None
    estimated_agent_slot_s: float | None = None
    event_markers: list[EventMarker] = Field(default_factory=list)
    ground_truth: GroundTruth = Field(default_factory=GroundTruth)
    reference_transcript: str = ""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="allow")


class SpeechSegment(BaseModel):
    speaker: Literal["user", "agent"]
    start_s: float
    end_s: float


class TimingMetrics(BaseModel):
    success: bool | None = None
    metric_profile: str | None = None
    timing_gap_ms: float | None = None
    user_interrupt_duration_ms: float | None = None
    agent_resume_after_user_stop_ms: float | None = None
    agent_stop_to_regain_ms: float | None = None
    user_agent_end_gap_ms: float | None = None
    agent_speech_s_after_event: float | None = None
    agent_speech_timing_ms: float | None = None
    t_stop_ms: float | None = None
    t_react_ms: float | None = None
    t_resp_ms: float | None = None
    overlap_ms: float | None = None
    timing_pass: bool | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class ContentEvalRequest(BaseModel):
    trial_id: str
    scenario: str
    language: str = "zh"
    profile: str | None = None
    instruct: str | None = None
    user_transcript: str = ""
    agent_transcript: str = ""
    agent_text_source: str | None = None
    pre_event_transcript: str = ""
    post_event_transcript: str = ""
    agent_model_transcript: str = ""
    agent_audio_path: Path | None = None
    expected_behavior: str = "respond"
    event_label: str = ""
    expected_agent_response: str | None = None
    hidden_label: str | None = None

    model_config = {"arbitrary_types_allowed": True}


class ContentEvalResult(BaseModel):
    available: bool = True
    behavior: BehaviorClass | None = None
    score: float | None = None
    rubric: dict[str, str] = Field(default_factory=dict)
    rubric_rationale: dict[str, str] = Field(default_factory=dict)
    expected_match_score: int | None = None
    expected_match_rationale: str | None = None
    agent_text_source: str | None = None
    rationale: str = ""


class EmotionResult(BaseModel):
    available: bool = True
    label: str | None = None
    scores: dict[str, float] = Field(default_factory=dict)
    embedding: list[float] | None = None
    profile_match: float | None = None
    continuity: float | None = None
    error: str | None = None


class TelemetryResult(BaseModel):
    user_segments: list[SpeechSegment]
    agent_segments: list[SpeechSegment]


class TrialResult(BaseModel):
    trial_id: str
    model_name: str
    timing: TimingMetrics
    content: ContentEvalResult
    prosody: EmotionResult
    telemetry: TelemetryResult
    paths: dict[str, str]
