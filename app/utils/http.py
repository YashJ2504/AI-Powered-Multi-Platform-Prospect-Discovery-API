"""HTTP helper with bounded retries for rate limits and transient errors."""

from __future__ import annotations

import asyncio
import logging

import httpx

log = logging.getLogger(__name__)

RETRY_STATUSES = {429, 500, 502, 503, 504}


async def request_with_retry(
    client: httpx.AsyncClient, method: str, url: str, *, max_attempts: int = 3, **kwargs
) -> httpx.Response:
    """Retry on 429/5xx and network errors with exponential backoff, honouring Retry-After."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            resp = await client.request(method, url, **kwargs)
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            last_exc = exc
            if attempt == max_attempts:
                raise
            await asyncio.sleep(0.5 * 2 ** (attempt - 1))
            continue
        if resp.status_code not in RETRY_STATUSES or attempt == max_attempts:
            return resp
        retry_after = resp.headers.get("retry-after")
        delay = float(retry_after) if retry_after and retry_after.isdigit() else 0.75 * 2 ** (attempt - 1)
        log.warning("retrying %s %s after HTTP %s (attempt %d)", method, url.split("?")[0], resp.status_code, attempt)
        await asyncio.sleep(min(delay, 5.0))
    raise last_exc or RuntimeError("unreachable")
