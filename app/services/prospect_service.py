"""Orchestrates the discovery pipeline:
intent -> multi-platform discovery -> extraction/validation -> relevance -> enrichment -> dedup -> response."""

from __future__ import annotations

import asyncio
import logging
import re
import time

import httpx

from app.cache import normalize_query_key, response_cache
from app.config import Settings
from app.platforms.base import DiscoveryContext, PlatformAdapter, PlatformNotConfiguredError
from app.platforms.registry import PLATFORMS
from app.platforms.serper_client import SerperClient
from app.schemas import Candidate, PlatformResult, Prospect, ProspectResponse, QueryIntent, SocialLink
from app.services.deduplication_service import consolidate
from app.services.llm_service import LLMService, LLMUnavailableError, LLMUsage, current_usage
from app.services.profile_extractor import WebsiteEnricher, merge_same_url
from app.services.query_service import QueryService, format_location
from app.services.relevance_service import RelevanceService

log = logging.getLogger(__name__)

PLATFORM_ORDER = ["LinkedIn", "Google", "X", "YouTube", "Instagram", "Facebook", "Threads", "Email", "Phone", "WhatsApp"]


def _safe_error(exc: Exception) -> str:
    """Error text without URLs/query strings, so credentials can never leak into logs."""
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code} from {exc.request.url.host}"
    msg = re.sub(r"https?://\S+", "<url>", str(exc))
    msg = re.sub(r"(?i)(key|token|secret)=\S+", r"\1=REDACTED", msg)
    return f"{type(exc).__name__}: {msg[:200]}"


class InvalidQueryError(ValueError):
    pass


class DiscoveryUnavailableError(RuntimeError):
    pass


class ProspectService:
    def __init__(self, settings: Settings, http: httpx.AsyncClient, llm: LLMService | None = None,
                 platforms: list[PlatformAdapter] | None = None) -> None:
        self.settings = settings
        self.http = http
        self.llm = llm or LLMService()
        self.query_service = QueryService(self.llm)
        self.relevance = RelevanceService(self.llm, settings)
        self.platforms = platforms if platforms is not None else PLATFORMS
        serper = SerperClient(settings.serper_api_key, http) if settings.serper_api_key else None
        self.ctx = DiscoveryContext(http=http, settings=settings, serper=serper)
        self.enricher = WebsiteEnricher(http, settings.website_fetch_timeout_seconds)

    async def discover(self, query: str, run_info: dict | None = None) -> ProspectResponse:
        """Run the pipeline. If run_info is given it is filled with per-run metrics (no shared state)."""
        key = normalize_query_key(query)
        if key in response_cache:
            log.info("response cache hit for %r", query)
            cached: ProspectResponse = response_cache[key]
            return cached.model_copy(update={"query": query})

        usage = LLMUsage()
        current_usage.set(usage)
        t0 = time.perf_counter()
        timings: dict[str, int] = {}

        def lap(name: str, since: float) -> float:
            now = time.perf_counter()
            timings[name] = int((now - since) * 1000)
            return now

        # 1. Query understanding
        try:
            intent = await self.query_service.understand(query)
        except LLMUnavailableError as exc:
            log.error("query understanding failed: %s", exc)
            raise DiscoveryUnavailableError("Query understanding service is temporarily unavailable") from exc
        if not intent.is_valid_prospect_query:
            raise InvalidQueryError(intent.rejection_reason or "Not a prospect discovery query")
        t = lap("understand", t0)
        log.info("intent: %s", intent.model_dump_json())

        # 2. Multi-platform discovery (independent, concurrent, isolated failures)
        results = await asyncio.gather(*(self._run_platform(p, intent) for p in self.platforms))
        t = lap("discover", t)
        for r in results:
            log.info("platform=%s status=%s candidates=%d ms=%d%s", r.platform, r.status, len(r.candidates),
                     r.elapsed_ms, f" error={r.error}" if r.error else "")
        if all(r.status in ("failed", "not_configured", "timeout") for r in results):
            raise DiscoveryUnavailableError("All discovery platforms are unavailable")

        # 3. Merge identical URLs, cheap pre-filter
        candidates = merge_same_url([c for r in results for c in r.candidates])
        prefiltered = self.relevance.prefilter(candidates, intent)
        log.info("candidates=%d after_prefilter=%d", len(candidates), len(prefiltered))

        # 4. LLM relevance (batched) + anti-hallucination checks
        try:
            relevant, relevance_degraded = await self.relevance.evaluate_with_status(prefiltered, intent)
        except LLMUnavailableError as exc:
            log.error("relevance evaluation failed: %s", exc)
            raise DiscoveryUnavailableError("Relevance service is temporarily unavailable") from exc
        t = lap("relevance", t)
        log.info("relevant=%d", len(relevant))

        # 5. Enrich owned websites with published contacts + linked profiles
        if self.settings.enable_website_contact_crawl:
            sites = [c for c in relevant if c.kind == "website"][: self.settings.max_websites_to_crawl]
            await asyncio.gather(*(self.enricher.enrich(c, intent.location.country_code) for c in sites))
            t = lap("enrich", t)

        # 6. Consolidate duplicates and build the response
        groups = consolidate(relevant)
        prospects = self._build_prospects(groups, intent)
        lap("consolidate", t)

        response = ProspectResponse(success=True, query=query, total_prospects=len(prospects), prospects=prospects)
        total_ms = int((time.perf_counter() - t0) * 1000)
        log.info(
            "done query=%r prospects=%d total_ms=%d stages=%s llm_calls=%d llm_in=%d llm_out=%d",
            query, len(prospects), total_ms, timings, len(usage.calls), usage.input_tokens, usage.output_tokens,
        )
        if run_info is not None:
            run_info.update({"intent": intent, "platforms": results, "timings": timings, "usage": usage,
                             "total_ms": total_ms, "candidates": len(candidates),
                             "prefiltered": len(prefiltered), "relevant": len(relevant)})
        # Only cache complete runs: a rate-limited/timed-out platform or a failed relevance batch must
        # not be served to every caller for the next hour.
        degraded = relevance_degraded or any(r.status in ("failed", "timeout") for r in results)
        if degraded:
            log.info("not caching degraded response for %r", query)
        else:
            response_cache[key] = response
        return response

    async def _run_platform(self, adapter: PlatformAdapter, intent: QueryIntent) -> PlatformResult:
        started = time.perf_counter()
        try:
            cands = await asyncio.wait_for(adapter.discover(intent, self.ctx), self.settings.platform_timeout_seconds)
            result = PlatformResult(adapter.name, "ok", cands)
        except PlatformNotConfiguredError as exc:
            result = PlatformResult(adapter.name, "not_configured", error=str(exc))
        except asyncio.TimeoutError:
            result = PlatformResult(adapter.name, "timeout", error="platform timed out")
        except Exception as exc:  # noqa: BLE001 - one platform must never break the others
            result = PlatformResult(adapter.name, "failed", error=_safe_error(exc))
            log.warning("platform %s failed: %s", adapter.name, result.error)
        result.elapsed_ms = int((time.perf_counter() - started) * 1000)
        return result

    def _build_prospects(self, groups: list[list[Candidate]], intent: QueryIntent) -> list[Prospect]:
        scored: list[tuple[int, int, Prospect]] = []
        query_location = format_location(intent)
        for group in groups:
            group.sort(key=lambda c: (c.judgement.score if c.judgement else 0, c.platform == "LinkedIn"), reverse=True)
            # Prefer a person's name, then complete (non-truncated) names, then non-website titles.
            named = [c for c in group if c.name]
            named.sort(key=lambda c: (
                not (c.judgement and c.judgement.entity_type == "individual"),
                c.name.rstrip().endswith(("...", "…")),
                c.name.startswith("@"),
                c.kind == "website",
            ))
            name = re.sub(r"\s*(\.\.\.|…)\s*$", "", named[0].name) if named else None
            if not name:
                continue
            location = next((c.location_text for c in group if c.location_text), None)
            if not location and any(c.judgement and c.judgement.location_match for c in group):
                location = query_location

            links: dict[str, str] = {}  # link -> platform (dedupe by link)
            for c in group:
                links.setdefault(c.url, c.platform)
                for ref in c.linked_profiles.values():
                    links.setdefault(ref.url, ref.platform)
                for e in sorted(c.emails):
                    links.setdefault(f"mailto:{e}", "Email")
                for p in sorted(c.phones):
                    links.setdefault(f"tel:{p}", "Phone")
                for w in sorted(c.whatsapp):
                    links.setdefault(w, "WhatsApp")
            social = sorted(
                (SocialLink(platform=p, link=l) for l, p in links.items()),
                key=lambda s: PLATFORM_ORDER.index(s.platform) if s.platform in PLATFORM_ORDER else 99,
            )
            score = max(c.judgement.score for c in group if c.judgement)
            log.debug("prospect %s score=%s sources=%s", name, score, sorted({s for c in group for s in c.sources}))
            scored.append((score, len(social), Prospect(name=name, location=location, social_link=social)))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [p for _, _, p in scored[: self.settings.max_prospects]]
