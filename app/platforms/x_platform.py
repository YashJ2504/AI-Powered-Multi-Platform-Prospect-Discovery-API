"""X (Twitter): the free API tier has no user search, so public profiles come from indexed results."""

from app.platforms.base import SearchEngineAdapter
from app.schemas import QueryIntent
from app.services.search_service import site_queries


class XAdapter(SearchEngineAdapter):
    name = "X"
    accepted_platforms = {"X"}

    def build_queries(self, intent: QueryIntent) -> list[str]:
        return site_queries("(site:x.com OR site:twitter.com)", intent)
