"""Serper.dev Google Search API client (authorized search source), cached and rate-limited."""

from __future__ import annotations

import asyncio
import logging

import httpx

from app.cache import search_cache
from app.utils.http import request_with_retry

log = logging.getLogger(__name__)

SERPER_URL = "https://google.serper.dev/search"


class SearchProviderError(RuntimeError):
    pass


class SerperClient:
    def __init__(self, api_key: str, client: httpx.AsyncClient, concurrency: int = 5) -> None:
        self.api_key = api_key
        self.client = client
        self.sem = asyncio.Semaphore(concurrency)

    async def search(self, query: str, *, gl: str | None = None, num: int = 10) -> list[dict]:
        key = ("serper", query, gl, num)
        if key in search_cache:
            return search_cache[key]
        payload: dict = {"q": query, "num": num}
        if gl:
            payload["gl"] = gl
        async with self.sem:
            resp = await request_with_retry(
                self.client, "POST", SERPER_URL, json=payload, timeout=15, max_attempts=4,
                headers={"X-API-KEY": self.api_key, "Content-Type": "application/json"},
            )
        if resp.status_code in (401, 403):
            raise SearchProviderError("Serper rejected the API key (401/403)")
        if resp.status_code == 429:
            raise SearchProviderError("Serper rate limit / credits exhausted (429)")
        if resp.status_code >= 400:
            raise SearchProviderError(f"Serper HTTP {resp.status_code}")
        results = resp.json().get("organic", []) or []
        search_cache[key] = results
        log.debug("serper %r -> %d results", query, len(results))
        return results
