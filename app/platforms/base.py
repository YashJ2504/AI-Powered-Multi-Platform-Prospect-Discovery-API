"""Platform adapter interface. Each platform is an independent module registered in registry.py."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass

import httpx

from app.config import Settings
from app.platforms.serper_client import SerperClient
from app.schemas import Candidate, QueryIntent
from app.services.profile_extractor import candidate_from_search_result


class PlatformNotConfiguredError(RuntimeError):
    pass


@dataclass
class DiscoveryContext:
    http: httpx.AsyncClient
    settings: Settings
    serper: SerperClient | None


class PlatformAdapter(ABC):
    #: Display name, also used as the "platform" value in responses.
    name: str

    @abstractmethod
    async def discover(self, intent: QueryIntent, ctx: DiscoveryContext) -> list[Candidate]:
        """Return candidates found on this platform. Raise on failure; never fabricate."""


class SearchEngineAdapter(PlatformAdapter):
    """Discovers profiles through site-restricted web search (for platforms without a public
    people-search API). Only URLs matching the platform's profile pattern are kept."""

    #: Which classified platforms to keep from results (None = any valid profile/website).
    accepted_platforms: set[str] | None = None

    @abstractmethod
    def build_queries(self, intent: QueryIntent) -> list[str]: ...

    async def discover(self, intent: QueryIntent, ctx: DiscoveryContext) -> list[Candidate]:
        if ctx.serper is None:
            raise PlatformNotConfiguredError("SERPER_API_KEY is not configured")
        queries = self.build_queries(intent)
        gl = intent.location.country_code
        results = await asyncio.gather(
            *(ctx.serper.search(q, gl=gl, num=ctx.settings.results_per_query) for q in queries)
        )
        out: list[Candidate] = []
        for q, items in zip(queries, results):
            for item in items:
                cand = candidate_from_search_result(item, f"{self.name}: {q}", gl)
                if cand and (self.accepted_platforms is None or cand.platform in self.accepted_platforms):
                    out.append(cand)
        return out
