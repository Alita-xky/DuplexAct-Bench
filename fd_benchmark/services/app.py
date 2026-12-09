from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI
from pydantic import BaseModel, Field

from fd_benchmark.services.asr import AsrEngine
from fd_benchmark.services.judge import (
    JUDGE_BACKEND,
    JUDGE_MODEL,
    VLLM_BASE,
    build_content_judge,
    normalize_content_request,
)
from fd_benchmark.types import ContentEvalRequest, ContentEvalResult

logger = logging.getLogger(__name__)

_asr: AsrEngine | None = None
_judge = None


class AsrRequest(BaseModel):
    audio_path: str
    language: str = "zh"


class AsrResponse(BaseModel):
    text: str
    language: str


class HealthResponse(BaseModel):
    status: str
    judge_backend: str
    judge_ok: bool
    vllm_ok: bool
    vllm_url: str
    judge_model: str
    asr_zh_model: str
    asr_en_model: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _asr, _judge
    _asr = AsrEngine()
    _judge = build_content_judge()
    if JUDGE_BACKEND == "transformers":
        logger.info("eval_server ready (transformers judge model=%s)", JUDGE_MODEL)
    else:
        logger.info("eval_server ready (vllm=%s model=%s)", VLLM_BASE, JUDGE_MODEL)
    yield


app = FastAPI(title="fd-benchmark eval server", lifespan=lifespan)


async def _vllm_healthy() -> bool:
    url = VLLM_BASE.rstrip("/") + "/models"
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(url)
            return resp.status_code == 200
    except Exception:
        return False


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    from fd_benchmark.services.asr import SENSEVOICE_MODEL, WHISPER_MODEL

    vllm_ok = await _vllm_healthy()
    if JUDGE_BACKEND == "transformers":
        judge_ok = _judge is not None
        status = "ok" if judge_ok else "degraded"
    else:
        judge_ok = vllm_ok
        status = "ok" if vllm_ok else "degraded"
    return HealthResponse(
        status=status,
        judge_backend=JUDGE_BACKEND,
        judge_ok=judge_ok,
        vllm_ok=vllm_ok,
        vllm_url=VLLM_BASE,
        judge_model=JUDGE_MODEL,
        asr_zh_model=SENSEVOICE_MODEL,
        asr_en_model=WHISPER_MODEL,
    )


@app.post("/asr", response_model=AsrResponse)
async def asr_endpoint(body: AsrRequest) -> AsrResponse:
    assert _asr is not None
    text = _asr.transcribe(Path(body.audio_path), body.language)
    return AsrResponse(text=text, language=body.language)


@app.post("/evaluate", response_model=ContentEvalResult)
async def evaluate_endpoint(body: ContentEvalRequest) -> ContentEvalResult:
    assert _asr is not None and _judge is not None

    req = normalize_content_request(body)
    if not req.user_transcript.strip() and req.agent_audio_path is None:
        logger.warning("evaluate: empty user_transcript for trial %s", req.trial_id)

    if not req.agent_transcript.strip() and req.agent_audio_path:
        try:
            asr_text = _asr.transcribe(Path(req.agent_audio_path), req.language)
            req = req.model_copy(
                update={
                    "agent_transcript": asr_text,
                    "agent_text_source": req.agent_text_source or "asr",
                }
            )
        except Exception as exc:
            logger.warning("ASR failed for %s: %s", req.agent_audio_path, exc)

    if JUDGE_BACKEND != "transformers" and not await _vllm_healthy():
        return ContentEvalResult(
            available=False,
            rationale="vLLM judge not reachable; start a vLLM server at JUDGE_VLLM_URL",
        )

    return await _judge.evaluate(req)


def main() -> None:
    import uvicorn

    host = os.environ.get("EVAL_SERVER_HOST", "0.0.0.0")
    port = int(os.environ.get("EVAL_SERVER_PORT", "8000"))
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(
        "fd_benchmark.services.app:app",
        host=host,
        port=port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
