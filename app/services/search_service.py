"""Search-query generation from the parsed intent (deterministic templates, no hardcoded queries)."""

from __future__ import annotations

from app.schemas import QueryIntent

SOCIAL_EXCLUSIONS = (
    "-site:linkedin.com -site:facebook.com -site:instagram.com -site:x.com -site:twitter.com "
    "-site:youtube.com -site:threads.net -site:threads.com -site:wikipedia.org -site:yelp.com "
    "-site:tripadvisor.com -site:tiktok.com -site:reddit.com"
)


def _quote(term: str) -> str:
    term = term.replace('"', "").strip()
    return f'"{term}"'


def or_group(terms: list[str], limit: int) -> str:
    terms = [t for t in terms if t][:limit]
    if not terms:
        return ""
    if len(terms) == 1:
        return _quote(terms[0])
    return "(" + " OR ".join(_quote(t) for t in terms) + ")"


def location_expr(intent: QueryIntent, limit: int = 2) -> str:
    aliases = intent.location_aliases or [p for p in (intent.location.city, intent.location.state,
                                                         intent.location.country) if p]
    return or_group(aliases, limit)


def keyword_expr(intent: QueryIntent, limit: int = 4) -> str:
    kws = intent.keywords or ([intent.interest] if intent.interest else [intent.audience])
    return or_group(kws, limit)


def role_expr(intent: QueryIntent) -> str:
    return or_group(intent.role_terms, 3) if intent.target_type == "business" else ""


def _join(*parts: str) -> str:
    return " ".join(p for p in parts if p).strip()


def site_queries(site: str, intent: QueryIntent) -> list[str]:
    """Queries for a site-restricted profile search (LinkedIn, Instagram, X, ...)."""
    loc, kw = location_expr(intent), keyword_expr(intent)
    queries = [_join(site, loc, kw)]
    if intent.target_type == "business" and intent.role_terms:
        queries.append(_join(site, loc, role_expr(intent), keyword_expr(intent, 3)))
    return queries


def linkedin_queries(intent: QueryIntent) -> list[str]:
    loc, kw = location_expr(intent), keyword_expr(intent)
    if intent.target_type == "business":
        return [
            _join("site:linkedin.com/in", loc, role_expr(intent), keyword_expr(intent, 3)),
            _join("site:linkedin.com/company", loc, kw),
        ]
    return [_join("site:linkedin.com/in", loc, kw)]


def website_queries(intent: QueryIntent) -> list[str]:
    loc, kw = location_expr(intent), keyword_expr(intent, 3)
    if intent.target_type == "business":
        return [_join(kw, loc, '("about us" OR "contact us")', SOCIAL_EXCLUSIONS)]
    return [_join(kw, loc, '("about me" OR "my blog" OR "fan")', SOCIAL_EXCLUSIONS)]


def email_queries(intent: QueryIntent) -> list[str]:
    loc, kw = location_expr(intent), keyword_expr(intent, 3)
    email_terms = '("@gmail.com" OR "@yahoo.com" OR "@outlook.com" OR "@hotmail.com")'
    return [
        _join("site:instagram.com", loc, kw, email_terms),
        _join(kw, loc, '("email" OR "e-mail")', '("contact" OR "reach")', SOCIAL_EXCLUSIONS),
    ]


def whatsapp_queries(intent: QueryIntent) -> list[str]:
    loc, kw = location_expr(intent), keyword_expr(intent, 3)
    return [
        _join("site:instagram.com", loc, kw, '("wa.me" OR "whatsapp")'),
        _join(kw, loc, '"wa.me"'),
    ]


def youtube_query(intent: QueryIntent) -> str:
    """Plain query for the YouTube Data API (no operators)."""
    kw = intent.keywords[0] if intent.keywords else (intent.interest or intent.audience)
    place = intent.location_aliases[0] if intent.location_aliases else (intent.location.city or intent.location.country or "")
    extra = intent.role_terms[0] if intent.target_type == "business" and intent.role_terms else ""
    return " ".join(p for p in (kw, extra, place) if p)
