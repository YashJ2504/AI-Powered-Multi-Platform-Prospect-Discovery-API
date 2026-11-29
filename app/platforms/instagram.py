"""Instagram: public profiles via indexed search results (no public search API; pages not fetched)."""

from app.platforms.base import SearchEngineAdapter
from app.schemas import QueryIntent
from app.services.search_service import site_queries


class InstagramAdapter(SearchEngineAdapter):
    name = "Instagram"
    accepted_platforms = {"Instagram"}

    def build_queries(self, intent: QueryIntent) -> list[str]:
        return site_queries("site:instagram.com", intent)
