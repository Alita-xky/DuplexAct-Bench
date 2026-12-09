from __future__ import annotations

from typing import Protocol, runtime_checkable

from fd_benchmark.types import ContentEvalRequest, ContentEvalResult


@runtime_checkable
class ContentJudge(Protocol):
    async def evaluate(self, request: ContentEvalRequest) -> ContentEvalResult: ...


class NullContentJudge:
    async def evaluate(self, request: ContentEvalRequest) -> ContentEvalResult:
        return ContentEvalResult(
            available=False,
            rationale="Content judge not configured.",
        )


def build_content_judge(config: dict) -> ContentJudge:
    judge_type = config.get("type", "null")
    if judge_type == "openai":
        from fd_benchmark.scoring.openai_judge import OpenAIContentJudge

        ocfg = config.get("openai", {})
        return OpenAIContentJudge(
            model=ocfg.get("model", "gpt-5.4"),
            api_key=ocfg.get("api_key"),
            api_key_env=ocfg.get("api_key_env", "OPENAI_API_KEY"),
            base_url=ocfg.get("base_url", "https://api.openai.com/v1"),
            timeout_s=ocfg.get("timeout_s", 120.0),
            temperature=ocfg.get("temperature", 0.1),
            max_tokens=ocfg.get("max_tokens", 768),
        )
    return NullContentJudge()
