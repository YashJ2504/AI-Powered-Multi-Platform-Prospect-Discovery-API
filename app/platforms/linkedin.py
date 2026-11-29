"""LinkedIn: no public people-search API, so public profiles are found via indexed search results.
LinkedIn pages are never fetched directly."""

from app.platforms.base import SearchEngineAdapter
from app.schemas import QueryIntent
from app.services.search_service import linkedin_queries


class LinkedInAdapter(SearchEngineAdapter):
    name = "LinkedIn"
    accepted_platforms = {"LinkedIn"}

    def build_queries(self, intent: QueryIntent) -> list[str]:
        return linkedin_queries(intent)
