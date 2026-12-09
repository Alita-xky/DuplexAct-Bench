"""GPT-4o judge: clear semantic turn after user barge-in (interrupted_by_user)."""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

import httpx

from fd_benchmark.types import SpeechSegment, TimingMetrics

logger = logging.getLogger(__name__)

_SYSTEM = """You judge whether a voice agent made a CLEAR SEMANTIC TURN after the user barged in.

A semantic turn means the agent shifts from its previous ongoing answer to address the user's interruption (acknowledge, answer the new ask, clarify, yield, etc.).

NOT a semantic turn:
- Continues the original monologue with no response to the interrupt
- Only noise / fragments / empty
- Merely overlaps the user without changing topic/intent

Return JSON only:
{
  "semantic_turn": true|false,
  "turn_time_s": <float|null>,
  "turn_window_s": [<float>, <float>]|null,
  "evidence": "<short quote or paraphrase>",
  "rationale": "<one sentence>"
}

turn_time_s / turn_window_s must be absolute session seconds using the provided segment timeline when possible. If unsure of exact time but semantic_turn is true, set turn_window_s to the best-guess agent segment that starts the turn.
"""


def _fmt_segs(segs: list[SpeechSegment], limit: int = 40) -> str:
    lines = []
    for s in segs[:limit]:
        lines.append(f"- {s.start_s:.2f}-{s.end_s:.2f}")
    if len(segs) > limit:
        lines.append(f"- ... ({len(segs) - limit} more)")
    return "\n".join(lines) if lines else "(none)"


def _interrupt_text_from_reference(reference: str) -> str:
    ref = (reference or "").strip()
    if not ref:
        return ""
    parts = re.split(r"\[interrupt\b[^\]]*\]", ref, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) >= 2 and parts[1].strip():
        return parts[1].strip()
    return ""


def _fallback_window(
    agent_segs: list[SpeechSegment], intr_start: float, intr_end: float
) -> list[float] | None:
    for seg in agent_segs:
        if seg.start_s >= intr_end - 0.05:
            return [round(seg.start_s, 3), round(seg.end_s, 3)]
    for seg in agent_segs:
        if seg.start_s >= intr_start:
            return [round(seg.start_s, 3), round(seg.end_s, 3)]
    return None


class SemanticTurnJudge:
    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: str | None = None,
        timeout_s: float = 90.0,
    ) -> None:
        self.model = (
            model
            or os.environ.get("OPENAI_CONTENT_MODEL")
            or os.environ.get("SEMANTIC_TURN_MODEL")
            or "gpt-4o"
        ).strip()
        self.api_key = (api_key or os.environ.get(api_key_env, "")).strip()
        self.base_url = (
            base_url
            or os.environ.get("OPENAI_CONTENT_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.timeout_s = timeout_s

    async def judge(
        self,
        *,
        trial_id: str,
        language: str,
        reference_transcript: str,
        agent_transcript: str,
        expected_agent_response: str | None,
        interrupt_span_s: list[float],
        user_segments: list[SpeechSegment],
        agent_segments: list[SpeechSegment],
    ) -> dict[str, Any]:
        if not self.api_key:
            return {
                "semantic_turn": False,
                "available": False,
                "error": f"missing API key",
            }
        if not (agent_transcript or "").strip():
            return {
                "semantic_turn": False,
                "available": True,
                "turn_time_s": None,
                "turn_window_s": None,
                "evidence": "",
                "rationale": "empty agent transcript",
            }

        interrupt_text = _interrupt_text_from_reference(reference_transcript)
        user_msg = (
            f"trial_id: {trial_id}\n"
            f"language: {language}\n"
            f"user_interrupt_span_s: {interrupt_span_s}\n"
            f"user_interrupt_text: {interrupt_text or '(unknown)'}\n"
            f"expected_agent_response_hint: {expected_agent_response or '(none)'}\n"
            f"full_reference_transcript: {reference_transcript or '(none)'}\n\n"
            f"agent_transcript:\n{agent_transcript}\n\n"
            f"user_vad_segments_s:\n{_fmt_segs(user_segments)}\n\n"
            f"agent_vad_segments_s:\n{_fmt_segs(agent_segments)}\n"
        )
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": _SYSTEM},
                            {"role": "user", "content": user_msg},
                        ],
                        "temperature": 0.0,
                        "max_tokens": 400,
                        "response_format": {"type": "json_object"},
                    },
                )
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
            data = json.loads(content)
        except Exception as exc:
            logger.warning("semantic turn judge failed for %s: %s", trial_id, exc)
            return {
                "semantic_turn": False,
                "available": False,
                "error": str(exc),
            }

        turn = bool(data.get("semantic_turn"))
        window = data.get("turn_window_s")
        turn_time = data.get("turn_time_s")
        if turn and not (
            isinstance(window, list) and len(window) == 2 and window[0] is not None
        ):
            if turn_time is not None:
                try:
                    t0 = float(turn_time)
                    window = [round(t0, 3), round(t0 + 1.0, 3)]
                except (TypeError, ValueError):
                    window = None
            if not window:
                window = _fallback_window(
                    agent_segments, float(interrupt_span_s[0]), float(interrupt_span_s[1])
                )
        if isinstance(window, list) and len(window) == 2:
            try:
                window = [round(float(window[0]), 3), round(float(window[1]), 3)]
            except (TypeError, ValueError):
                window = _fallback_window(
                    agent_segments, float(interrupt_span_s[0]), float(interrupt_span_s[1])
                )

        return {
            "semantic_turn": turn,
            "available": True,
            "turn_time_s": turn_time,
            "turn_window_s": window if turn else None,
            "evidence": str(data.get("evidence") or ""),
            "rationale": str(data.get("rationale") or ""),
            "model": self.model,
        }


def apply_semantic_judge_to_timing(
    timing: TimingMetrics, judge_result: dict[str, Any]
) -> TimingMetrics:
    """Merge GPT-4o semantic-turn result into an acoustic-pending TimingMetrics."""
    details = dict(timing.details or {})
    if timing.success:
        details["semantic_judge_needed"] = False
        details["semantic_judge"] = {"skipped": True, "reason": "acoustic_pause_success"}
        return timing.model_copy(update={"details": details})

    details["semantic_judge"] = judge_result
    details["semantic_judge_needed"] = False
    turn = bool(judge_result.get("semantic_turn")) and bool(
        judge_result.get("available", True)
    )
    if turn:
        window = judge_result.get("turn_window_s")
        details["semantic_turn"] = True
        details["semantic_turn_window_s"] = window
        details["success_mode"] = "semantic_turn_gpt4o"
        return timing.model_copy(
            update={
                "success": True,
                "timing_pass": True,
                "details": details,
            }
        )

    details["semantic_turn"] = False
    details["success_mode"] = "fail"
    return timing.model_copy(
        update={
            "success": False,
            "timing_pass": False,
            "details": details,
        }
    )
