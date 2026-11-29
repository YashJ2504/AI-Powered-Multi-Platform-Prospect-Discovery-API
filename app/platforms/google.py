"""Google (via Serper): discovers prospects' own websites and any indexed profile pages."""

from app.platforms.base import SearchEngineAdapter
from app.schemas import QueryIntent
from app.services.search_service import website_queries


class GoogleAdapter(SearchEngineAdapter):
    name = "Google"
    accepted_platforms = {"Google"}  # owned websites only; directories/news are filtered out

    def build_queries(self, intent: QueryIntent) -> list[str]:
        return website_queries(intent)
