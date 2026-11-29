"""Email: finds pages/bios where an email address is publicly published next to a profile.
Only results that actually contain a valid email are kept."""

from app.platforms.base import DiscoveryContext, SearchEngineAdapter
from app.schemas import Candidate, QueryIntent
from app.services.search_service import email_queries


class EmailAdapter(SearchEngineAdapter):
    name = "Email"
    accepted_platforms = None  # the email may sit on any profile or website

    def build_queries(self, intent: QueryIntent) -> list[str]:
        return email_queries(intent)

    async def discover(self, intent: QueryIntent, ctx: DiscoveryContext) -> list[Candidate]:
        return [c for c in await super().discover(intent, ctx) if c.emails]
