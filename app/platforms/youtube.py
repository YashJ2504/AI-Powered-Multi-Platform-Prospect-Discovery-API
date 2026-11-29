"""YouTube: official YouTube Data API v3 (channel search + channel details).
Falls back to indexed search results when no YOUTUBE_API_KEY is set."""

from __future__ import annotations

import logging

from app.cache import search_cache
from app.platforms.base import DiscoveryContext, PlatformAdapter, PlatformNotConfiguredError, SearchEngineAdapter
from app.schemas import Candidate, QueryIntent
from app.services.profile_extractor import add_contacts_from_text, add_linked_profiles, candidate_id
from app.services.search_service import site_queries, youtube_query
from app.utils.http import request_with_retry
from app.utils.validators import extract_urls

API = "https://www.googleapis.com/youtube/v3"
log = logging.getLogger(__name__)


class _YouTubeSearchFallback(SearchEngineAdapter):
    name = "YouTube"
    accepted_platforms = {"YouTube"}

    def build_queries(self, intent: QueryIntent) -> list[str]:
        return site_queries("site:youtube.com/@", intent)  # channel pages only, not videos


class _QuotaError(RuntimeError):
    pass


class YouTubeAdapter(PlatformAdapter):
    name = "YouTube"

    @staticmethod
    async def _api_channels(ctx: DiscoveryContext, key: str, q: str, region: str | None) -> list[dict]:
        # Key goes in a header (not the URL) so it can never leak into logs or error messages.
        headers = {"X-Goog-Api-Key": key}
        params = {"part": "snippet", "type": "channel", "q": q, "maxResults": 15}
        if region:
            params["regionCode"] = region
        r = await request_with_retry(ctx.http, "GET", f"{API}/search", params=params, headers=headers, timeout=15)
        if r.status_code in (403, 429):
            raise _QuotaError(f"YouTube API HTTP {r.status_code}")
        if r.status_code >= 400:
            raise RuntimeError(f"YouTube search HTTP {r.status_code}")
        ids = [it["id"]["channelId"] for it in r.json().get("items", []) if it.get("id", {}).get("channelId")]
        if not ids:
            return []
        r2 = await request_with_retry(ctx.http, "GET", f"{API}/channels",
                                      params={"part": "snippet", "id": ",".join(ids)}, headers=headers, timeout=15)
        if r2.status_code in (403, 429):
            raise _QuotaError(f"YouTube API HTTP {r2.status_code}")
        if r2.status_code >= 400:
            raise RuntimeError(f"YouTube channels HTTP {r2.status_code}")
        return r2.json().get("items", [])

    async def discover(self, intent: QueryIntent, ctx: DiscoveryContext) -> list[Candidate]:
        key = ctx.settings.youtube_api_key
        if not key:
            if ctx.serper is None:
                raise PlatformNotConfiguredError("Neither YOUTUBE_API_KEY nor SERPER_API_KEY is configured")
            return await _YouTubeSearchFallback().discover(intent, ctx)

        q = youtube_query(intent)
        region = (intent.location.country_code or "").upper() or None
        cache_key = ("youtube", q, region)
        if cache_key in search_cache:
            channels = search_cache[cache_key]
        else:
            try:
                channels = await self._api_channels(ctx, key, q, region)
            except _QuotaError:
                if ctx.serper is None:
                    raise
                log.warning("YouTube API quota/permission error; falling back to indexed search")
                return await _YouTubeSearchFallback().discover(intent, ctx)
            search_cache[cache_key] = channels

        out: list[Candidate] = []
        for ch in channels:
            sn = ch.get("snippet", {})
            custom = (sn.get("customUrl") or "").lstrip("@")
            url = f"https://www.youtube.com/@{custom.lower()}" if custom else f"https://www.youtube.com/channel/{ch['id']}"
            desc = (sn.get("description") or "").strip()
            title = sn.get("title") or ""
            cand = Candidate(
                id=candidate_id(url), platform="YouTube", url=url, kind="channel",
                handle=custom.lower() or ch["id"], title=title, snippet=desc[:600], name_hint=title or None,
                location_text=None,  # API country is only an ISO code; location is judged from evidence
                sources={f"YouTube Data API: search q={q!r}"},
            )
            add_contacts_from_text(cand, desc, intent.location.country_code)
            add_linked_profiles(cand, extract_urls(desc))  # links the channel owner publishes
            out.append(cand)
        return out
