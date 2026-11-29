"""WhatsApp: finds publicly published click-to-chat links (wa.me / api.whatsapp.com).
A WhatsApp link is never constructed from a phone number."""

from app.platforms.base import DiscoveryContext, SearchEngineAdapter
from app.schemas import Candidate, QueryIntent
from app.services.search_service import whatsapp_queries


class WhatsAppAdapter(SearchEngineAdapter):
    name = "WhatsApp"
    accepted_platforms = None

    def build_queries(self, intent: QueryIntent) -> list[str]:
        return whatsapp_queries(intent)

    async def discover(self, intent: QueryIntent, ctx: DiscoveryContext) -> list[Candidate]:
        return [c for c in await super().discover(intent, ctx) if c.whatsapp]
