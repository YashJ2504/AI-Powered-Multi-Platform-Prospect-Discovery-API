"""Facebook: public profiles and pages via indexed search results (Graph API has no people search)."""

from app.platforms.base import SearchEngineAdapter
from app.schemas import QueryIntent
from app.services.search_service import site_queries


class FacebookAdapter(SearchEngineAdapter):
    name = "Facebook"
    accepted_platforms = {"Facebook"}

    def build_queries(self, intent: QueryIntent) -> list[str]:
        return site_queries("site:facebook.com", intent)
