"""Process-local TTL caches (avoid repeated LLM / search API calls)."""

from __future__ import annotations

from typing import Any

from cachetools import TTLCache

from app.config import get_settings

_ttl = get_settings().cache_ttl_seconds

intent_cache: TTLCache[str, Any] = TTLCache(maxsize=1000, ttl=_ttl)
search_cache: TTLCache[Any, Any] = TTLCache(maxsize=5000, ttl=_ttl)
page_cache: TTLCache[str, Any] = TTLCache(maxsize=2000, ttl=_ttl)
response_cache: TTLCache[str, Any] = TTLCache(maxsize=500, ttl=_ttl)


def normalize_query_key(query: str) -> str:
    return " ".join(query.lower().split())


def clear_all() -> None:
    for c in (intent_cache, search_cache, page_cache, response_cache):
        c.clear()
