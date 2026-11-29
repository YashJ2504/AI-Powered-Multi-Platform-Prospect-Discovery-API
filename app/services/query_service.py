"""Natural-language query understanding (one cached LLM call)."""

from __future__ import annotations

import logging

import phonenumbers

from app.cache import intent_cache, normalize_query_key
from app.schemas import QueryIntent
from app.services.llm_service import LLMService

log = logging.getLogger(__name__)

# Common non-ISO codes models emit -> ISO 3166-1 alpha-2.
_COUNTRY_ALIASES = {"uk": "gb", "en": "gb", "usa": "us", "uae": "ae"}

SYSTEM_PROMPT = """You convert a prospect-discovery search query into structured search parameters.
Rules:
- is_valid_prospect_query=false (with rejection_reason) if the text is not a request to find people or
  businesses, is gibberish, or targets sensitive traits (health, religion, ethnicity, sexual orientation,
  political views, minors). Otherwise true and rejection_reason=null.
- interest: the core interest, industry or profession ("Football", "Digital marketing", "Restaurants").
- audience: the audience phrase as the user means it ("Football lovers", "Restaurant owners").
- target_type: "individual" for fans/enthusiasts/hobbyists/people; "business" when the audience is defined
  by owning or running a business (owners, founders, agencies, companies).
- location: fill only what is stated or unambiguously implied (e.g. Washington DC -> state
  "District of Columbia"; Ahmedabad -> "Gujarat"; Dubai -> emirate "Dubai"). country_code is ISO-2 lowercase.
- location_aliases: 1-3 spellings people put in profiles, most common first
  (e.g. "Washington DC", "Washington, D.C.", "DC").
- keywords: 3-6 short search terms for the interest/industry, most specific first, including local
  context where it clearly helps (e.g. Football in Washington DC: "football", "NFL", "Commanders", "soccer").
- role_terms: for business audiences, 2-4 role words ("owner", "founder", "CEO"); else [].
Do not invent people, URLs or contact details."""


class QueryService:
    def __init__(self, llm: LLMService) -> None:
        self.llm = llm

    async def understand(self, query: str) -> QueryIntent:
        key = normalize_query_key(query)
        if key in intent_cache:
            log.info("intent cache hit")
            return intent_cache[key]
        intent = await self.llm.parse(
            stage="query_understanding", system=SYSTEM_PROMPT, user=f"Query: {query}", schema=QueryIntent,
            max_output_tokens=2000,
        )
        intent = self._clean(intent)
        intent_cache[key] = intent
        return intent

    @staticmethod
    def _clean(intent: QueryIntent) -> QueryIntent:
        loc = intent.location
        if loc.country_code:
            code = _COUNTRY_ALIASES.get(loc.country_code.strip().lower(), loc.country_code.strip().lower())
            loc.country_code = code if code.upper() in phonenumbers.SUPPORTED_REGIONS else None
        place_words = {p.lower() for p in [*intent.location_aliases, loc.city, loc.state, loc.country] if p}
        intent.keywords = _dedupe(
            [k.strip() for k in intent.keywords if k and k.strip() and k.strip().lower() not in place_words]
        )[:6]
        if intent.interest and intent.interest.lower() not in {k.lower() for k in intent.keywords}:
            intent.keywords.insert(0, intent.interest)
        intent.keywords = intent.keywords[:6]
        aliases = [a.strip() for a in intent.location_aliases if a and a.strip()]
        if loc.city and loc.city not in aliases:
            aliases.insert(0, loc.city)
        intent.location_aliases = _dedupe(aliases)[:3]
        intent.role_terms = _dedupe([r.strip() for r in intent.role_terms if r and r.strip()])[:4]
        return intent


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for i in items:
        if i.lower() not in seen:
            seen.add(i.lower())
            out.append(i)
    return out


def format_location(intent: QueryIntent) -> str | None:
    loc = intent.location
    parts = [p for p in (loc.city or loc.state, loc.country) if p]
    return ", ".join(parts) or None
