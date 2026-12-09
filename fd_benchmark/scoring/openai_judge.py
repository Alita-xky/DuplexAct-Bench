from __future__ import annotations

import os

import httpx

from fd_benchmark.services.judge import (
    _content_result_from_rubric_text,
    build_content_rubric_message,
    build_content_rubric_system,
    empty_agent_result,
    normalize_content_request,
)
from fd_benchmark.types import ContentEvalRequest, ContentEvalResult


class OpenAIContentJudge:
    def __init__(
        self,
        *,
        model: str = "gpt-5.4",
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        base_url: str = "https://api.openai.com/v1",
        timeout_s: float = 120.0,
        temperature: float = 0.1,
        max_tokens: int = 768,
    ) -> None:
        self.model = model
        self.api_key = (api_key or os.environ.get(api_key_env, "")).strip()
        self.api_key_env = api_key_env
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.max_tokens = max_tokens

    async def evaluate(self, request: ContentEvalRequest) -> ContentEvalResult:
        req = normalize_content_request(request)
        if not req.agent_transcript.strip():
            return empty_agent_result(req.agent_text_source)
        if not self.api_key:
            return ContentEvalResult(
                available=False,
                rationale=f"Missing OpenAI API key ({self.api_key_env})",
            )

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
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={
                        "model": self.model,
                        "messages": [
                            {
                                "role": "system",
                                "content": build_content_rubric_system(),
                            },
                            {"role": "user", "content": user_msg},
                        ],
                        "temperature": self.temperature,
                        "max_tokens": self.max_tokens,
                        "response_format": {"type": "json_object"},
                    },
                )
                resp.raise_for_status()
                data = resp.json()
            content = data["choices"][0]["message"]["content"]
        except Exception as exc:
            return ContentEvalResult(
                available=False,
                rationale=f"OpenAI content judge error: {exc}",
            )

        return _content_result_from_rubric_text(
            content,
            agent_text_source=req.agent_text_source,
            user_transcript=req.user_transcript,
            expect_expected_match=False,
        )
