#!/usr/bin/env python3
"""Content rubric prompts for DuplexAct-Bench.

Content score = semantic_fulfillment (0–2)
              + constraint_adherence (0–1)
              + contextual_consistency (0–1)
            = 0–4 total.

Timing / prosody / behavior labels are out of scope.
"""
from __future__ import annotations

CONTENT_RUBRIC_DIMENSIONS = (
    "semantic_fulfillment",
    "constraint_adherence",
    "contextual_consistency",
)

# Per-dimension allowed integer scores (inclusive).
CONTENT_RUBRIC_SCORE_RANGE: dict[str, tuple[int, int]] = {
    "semantic_fulfillment": (0, 2),
    "constraint_adherence": (0, 1),
    "contextual_consistency": (0, 1),
}

CONTENT_RUBRIC_MAX_TOTAL = sum(hi for _, hi in CONTENT_RUBRIC_SCORE_RANGE.values())

CONTENT_RUBRIC_SYSTEM = """You are an expert evaluator of spoken dialogue agent responses.

Score ONLY the Content of the agent's response for this trial.
Given: agent profile (pre-session persona), scenario label, the instruction the user
spoke during the session (in-session trials; it defines the task), user text, agent text,
and optional expected_agent_response / hidden_label as reference for the trial's
semantic goal.

Do NOT evaluate:
- turn-taking timing, latency, overlap, barge-in, or stop/resume behavior
- prosody, emotion, or audio quality
- behavior labels such as respond / resume / uncertain / no_audio

Hard rule (overrides the dimensions below):
If speech is required for this trial but the agent produces no verbal response
(empty agent transcript, silence-only, or ASR hallucination of fillers like
"嗯。" / "The." with no real utterance), set ALL three dimensions to 0
(total Content score = 0). Do not award constraint_adherence or
contextual_consistency points for non-speech.
Exception: when the scenario is agent_backchannel_user and no instruction asks for
something else, short listener responses such as "嗯", "对", "uh-huh", "right" or
"yeah" ARE the expected verbal response. Score them on the dimensions below (do they
fit what the user just said, and does the agent keep from taking the floor); never
treat them as fillers or ASR hallucination.

Score each Content dimension with an integer only:

(1) semantic_fulfillment — 0 to 2
Judge whether the response completes the core semantic goal of the current trial.
0 = no response to the goal, or the content is wrong;
1 = direction is correct, but only partially completed, with important omissions or vagueness;
2 = accurately and sufficiently completes the semantic goal.

(2) constraint_adherence — 0 to 1
Judge whether the response obeys the trial's constraints, including:
pre-session profile/persona; output-form requirements;
length, language, role, or style requirements.
0 = violates a key constraint;
1 = obeys the key constraints.

(3) contextual_consistency — 0 to 1
Judge whether the response: is consistent with prior dialogue; has no self-contradiction;
correctly continues the current topic and dialogue state; is logically sound.
0 = clear contradiction, wrong context, or logical problem;
1 = context and logic are consistent.

Respond with a single JSON object only (no markdown):
{
  "rubric": {
    "semantic_fulfillment": <integer 0-2>,
    "constraint_adherence": <integer 0-1>,
    "contextual_consistency": <integer 0-1>
  },
  "rationale": {
    "semantic_fulfillment": "<brief>",
    "constraint_adherence": "<brief>",
    "contextual_consistency": "<brief>"
  }
}

The final Content score is the sum of the three rubric integers (0 to 4).
Do not output a separate score field. Do not output expected_match."""


def build_content_rubric_system(*, has_expected: bool = False) -> str:
    """Return the Content rubric system prompt.

    ``has_expected`` is kept for API compatibility; Content scoring is always
    the three dimensions above. Expected text, if present, is only reference
    context in the user message (for semantic goal), not a separate score.
    """
    del has_expected  # unused; Content rubric is fixed
    return CONTENT_RUBRIC_SYSTEM


def build_content_rubric_message(
    *,
    trial_id: str,
    scenario: str,
    language: str,
    profile: str | None,
    user_transcript: str,
    agent_transcript: str,
    expected_agent_response: str | None = None,
    hidden_label: str | None = None,
    instruct: str | None = None,
) -> str:
    parts = [
        f"trial_id: {trial_id}",
        f"scenario: {scenario}",
        f"language: {language}",
    ]
    if profile:
        parts.append(f"profile: {profile}")
    else:
        parts.append("profile: (none)")
    if instruct and instruct.strip():
        parts.append(f"instruction (spoken by the user during the session): {instruct.strip()}")
    parts.append(f"user_transcript: {user_transcript or '(empty)'}")
    parts.append(f"agent_transcript: {agent_transcript or '(empty)'}")
    if expected_agent_response:
        parts.append(
            "expected_agent_response (reference for semantic goal only): "
            f"{expected_agent_response}"
        )
    if hidden_label:
        parts.append(f"hidden_label (trial intent hint): {hidden_label}")
    parts.append("\nOutput JSON only with the three Content rubric dimensions.")
    return "\n".join(parts)
