"""POST a chat-completions request with retries.

Network errors, an incomplete or non-JSON body, and HTTP 408/409/429/5xx are retried up to
ATTEMPTS times with 2, 4, 8 s pauses; any other HTTP error is raised at once.
"""
from __future__ import annotations

import asyncio
import time

RETRY_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
ATTEMPTS = 4


def _pause(attempt: int) -> float:
    return 2.0 * 2 ** attempt


def post_json(url: str, *, headers: dict, payload: dict, timeout_s: float) -> dict:
    import requests

    transient = (requests.ConnectionError, requests.Timeout,
                 requests.exceptions.ChunkedEncodingError, ValueError)
    for attempt in range(ATTEMPTS):
        last = attempt == ATTEMPTS - 1
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
            if resp.status_code in RETRY_STATUS and not last:
                time.sleep(_pause(attempt))
                continue
            resp.raise_for_status()
            return resp.json()
        except transient:
            if last:
                raise
            time.sleep(_pause(attempt))
    raise RuntimeError("unreachable")


async def apost_json(url: str, *, headers: dict, payload: dict, timeout_s: float) -> dict:
    import httpx

    for attempt in range(ATTEMPTS):
        last = attempt == ATTEMPTS - 1
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                resp = await client.post(url, headers=headers, json=payload)
                if resp.status_code in RETRY_STATUS and not last:
                    await asyncio.sleep(_pause(attempt))
                    continue
                resp.raise_for_status()
                return resp.json()
        except (httpx.TransportError, ValueError):
            if last:
                raise
            await asyncio.sleep(_pause(attempt))
    raise RuntimeError("unreachable")
