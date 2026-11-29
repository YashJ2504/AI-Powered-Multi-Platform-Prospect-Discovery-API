"""Threads: public profiles via indexed search results (Threads API has no profile search)."""

from app.platforms.base import SearchEngineAdapter
from app.schemas import QueryIntent
from app.services.search_service import site_queries


class ThreadsAdapter(SearchEngineAdapter):
    name = "Threads"
    accepted_platforms = {"Threads"}

    def build_queries(self, intent: QueryIntent) -> list[str]:
        return site_queries("(site:threads.net OR site:threads.com)", intent)
