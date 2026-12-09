from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from pathlib import Path

import httpx

from fd_benchmark.services.prompts import (
    CONTENT_RUBRIC_DIMENSIONS,
    CONTENT_RUBRIC_SCORE_RANGE,
    build_content_rubric_message,
    build_content_rubric_system,
)
from fd_benchmark.types import ContentEvalRequest, ContentEvalResult

logger = logging.getLogger(__name__)

VLLM_BASE = os.environ.get("JUDGE_VLLM_URL", "http://127.0.0.1:8001/v1")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "Qwen/Qwen3.5-9B")
JUDGE_BACKEND = os.environ.get("JUDGE_BACKEND", "vllm").lower()
DEFAULT_JUDGE_MODEL_PATH = os.path.join(os.environ.get("EVAL_MODELS_DIR", ".cache/models"), "eval/Qwen/Qwen3___5-9B")

_EMPTY_AGENT_RUBRIC = {dim: "0" for dim in CONTENT_RUBRIC_DIMENSIONS}


def _parse_dimension_score(value, *, lo: int, hi: int) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    try:
        score = int(value)
    except (TypeError, ValueError):
        text = str(value).strip().lower()
        if text in {"yes", "y", "true", "pass"}:
            score = hi
        elif text in {"no", "n", "false", "fail"}:
            score = lo
        else:
            return None
    if lo <= score <= hi:
        return score
    return None


def _rubric_total_score(rubric: dict[str, str]) -> int:
    total = 0
    for dim in CONTENT_RUBRIC_DIMENSIONS:
        try:
            total += int(rubric[dim])
        except (KeyError, TypeError, ValueError):
            continue
    return total


def resolve_judge_model_path() -> str:
    explicit = os.environ.get("JUDGE_MODEL_PATH", "").strip()
    if explicit and Path(explicit).exists():
        return explicit
    default = Path(DEFAULT_JUDGE_MODEL_PATH)
    if default.exists():
        return str(default)
    parent = Path(os.environ.get("EVAL_MODELS_DIR", ".cache/models")) / "eval" / "Qwen"
    if parent.is_dir():
        for child in sorted(parent.iterdir()):
            if child.is_dir() and (child / "config.json").exists():
                return str(child)
    return explicit or str(default)


def build_content_judge(
    backend: str | None = None,
    *,
    base_url: str | None = None,
    model: str | None = None,
    model_path: str | None = None,
    timeout_s: float = 120.0,
):
    chosen = (backend or JUDGE_BACKEND).lower()
    if chosen == "transformers":
        return ContentJudgeTransformers(model_path=model_path)
    return ContentJudgeLLM(base_url=base_url, model=model, timeout_s=timeout_s)


def normalize_content_request(request: ContentEvalRequest) -> ContentEvalRequest:
    """Map legacy transcript fields into user_transcript / agent_transcript."""
    user = request.user_transcript.strip()
    agent = request.agent_transcript.strip()
    if not user:
        user = request.pre_event_transcript.strip()
    if not agent:
        agent = (
            request.agent_model_transcript.strip()
            or request.post_event_transcript.strip()
        )
    return request.model_copy(
        update={"user_transcript": user, "agent_transcript": agent}
    )


def empty_agent_result(source: str | None = None) -> ContentEvalResult:
    rubric = dict(_EMPTY_AGENT_RUBRIC)
    return ContentEvalResult(
        available=True,
        behavior=None,
        score=0.0,
        rubric=rubric,
        rubric_rationale={
            dim: "Agent transcript is empty." for dim in CONTENT_RUBRIC_DIMENSIONS
        },
        agent_text_source=source,
        rationale="Agent transcript is empty; all dimensions=0; score=0.",
    )


class ContentJudgeLLM:
    """Call vLLM OpenAI-compatible API for content rubric scoring."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        self.base_url = (base_url or VLLM_BASE).rstrip("/")
        self.model = model or JUDGE_MODEL
        self.timeout_s = timeout_s

    async def evaluate(self, request: ContentEvalRequest) -> ContentEvalResult:
        req = normalize_content_request(request)
        if not req.agent_transcript.strip():
            return empty_agent_result(req.agent_text_source)

        user_msg = build_content_rubric_message(
            trial_id=req.trial_id,
            scenario=req.scenario,
            language=req.language,
            profile=req.profile,
            instruct=req.instruct,
            user_transcript=req.user_transcript,
            agent_transcript=req.agent_transcript,
            expected_agent_response=req.expected_agent_response,
            hidden_label=req.hidden_label,
        )
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    json={
                        "model": self.model,
                        "messages": [
                            {
                                "role": "system",
                                "content": build_content_rubric_system(),
                            },
                            {"role": "user", "content": user_msg},
                        ],
                        "temperature": 0.1,
                        "max_tokens": 768,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            return ContentEvalResult(
                available=False,
                rationale=f"Judge LLM error: {exc}",
            )

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            return ContentEvalResult(
                available=False,
                rationale=f"Invalid judge response: {exc}",
            )

        return _content_result_from_rubric_text(
            content,
            agent_text_source=req.agent_text_source,
            user_transcript=req.user_transcript,
            expect_expected_match=False,
        )


class ContentJudgeTransformers:
    """Local Qwen judge via transformers (no vLLM)."""

    def __init__(self, model_path: str | None = None) -> None:
        self.model_path = model_path or resolve_judge_model_path()
        self._model = None
        self._tokenizer = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        path = Path(self.model_path)
        if not path.exists():
            raise FileNotFoundError(f"Judge model not found: {path}")

        logger.info("Loading judge model from %s", path)
        self._tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        ).to("cuda")
        self._model.eval()

    def _generate(self, request: ContentEvalRequest) -> str:
        import torch

        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None

        user_msg = build_content_rubric_message(
            trial_id=request.trial_id,
            scenario=request.scenario,
            language=request.language,
            profile=request.profile,
            instruct=request.instruct,
            user_transcript=request.user_transcript,
            agent_transcript=request.agent_transcript,
            expected_agent_response=request.expected_agent_response,
            hidden_label=request.hidden_label,
        )
        messages = [
            {
                "role": "system",
                "content": build_content_rubric_system(),
            },
            {"role": "user", "content": user_msg},
        ]
        prompt = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        with torch.inference_mode():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=768,
                temperature=0.1,
                do_sample=False,
            )
        new_tokens = output_ids[0, inputs["input_ids"].shape[1] :]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True)

    async def evaluate(self, request: ContentEvalRequest) -> ContentEvalResult:
        req = normalize_content_request(request)
        if not req.agent_transcript.strip():
            return empty_agent_result(req.agent_text_source)
        try:
            content = await asyncio.to_thread(self._generate, req)
        except Exception as exc:
            return ContentEvalResult(
                available=False,
                rationale=f"Transformers judge error: {exc}",
            )
        return _content_result_from_rubric_text(
            content,
            agent_text_source=req.agent_text_source,
            user_transcript=req.user_transcript,
            expect_expected_match=False,
        )


def _parse_expected_match_score(value) -> int | None:
    if value is None:
        return None
    try:
        score = int(value)
    except (TypeError, ValueError):
        return None
    if 1 <= score <= 5:
        return score
    return None


def _content_result_from_rubric_text(
    content: str,
    *,
    agent_text_source: str | None = None,
    user_transcript: str = "",
    expect_expected_match: bool = False,
) -> ContentEvalResult:
    parsed = _parse_rubric_json(content)
    if parsed is None:
        return ContentEvalResult(
            available=False,
            rationale=f"Could not parse rubric JSON: {content[:500]}",
        )

    rubric_raw = parsed.get("rubric", {})
    rationale_raw = parsed.get("rationale", {})

    rubric: dict[str, str] = {}
    for dim in CONTENT_RUBRIC_DIMENSIONS:
        lo, hi = CONTENT_RUBRIC_SCORE_RANGE[dim]
        val = rubric_raw.get(dim) if isinstance(rubric_raw, dict) else None
        score = _parse_dimension_score(val, lo=lo, hi=hi)
        if score is None:
            return ContentEvalResult(
                available=False,
                rationale=(
                    f"Invalid rubric value for {dim}: {val!r} "
                    f"(expected integer {lo}-{hi})"
                ),
            )
        rubric[dim] = str(score)

    rubric_rationale: dict[str, str] = {}
    if isinstance(rationale_raw, dict):
        for dim in CONTENT_RUBRIC_DIMENSIONS:
            rubric_rationale[dim] = str(rationale_raw.get(dim, ""))
    elif isinstance(rationale_raw, str) and rationale_raw.strip():
        rubric_rationale = {CONTENT_RUBRIC_DIMENSIONS[0]: rationale_raw.strip()}

    expected_match_score = _parse_expected_match_score(parsed.get("expected_match"))
    expected_match_rationale = str(parsed.get("expected_match_rationale", "")).strip()
    if expect_expected_match and expected_match_score is None:
        return ContentEvalResult(
            available=False,
            rationale=(
                "Invalid or missing expected_match score (expected integer 1-5): "
                f"{parsed.get('expected_match')!r}"
            ),
        )

    total = _rubric_total_score(rubric)
    summary_parts = [f"{dim}={rubric[dim]}" for dim in CONTENT_RUBRIC_DIMENSIONS]
    summary = f"score={total}; " + "; ".join(summary_parts)
    if expected_match_score is not None:
        summary += f"; expected_match={expected_match_score}"
    if not user_transcript.strip():
        summary = f"[no user transcript] {summary}"

    return ContentEvalResult(
        available=True,
        behavior=None,
        score=float(total),
        rubric=rubric,
        rubric_rationale=rubric_rationale,
        expected_match_score=expected_match_score,
        expected_match_rationale=expected_match_rationale or None,
        agent_text_source=agent_text_source,
        rationale=summary,
    )


def _parse_rubric_json(text: str) -> dict | None:
    text = text.strip()
    if not text:
        return None
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None
