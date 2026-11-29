"""Prospect relevance: deterministic pre-filter, one batched LLM classification, anti-hallucination checks."""

from __future__ import annotations

import asyncio
import json
import logging
import re

from rapidfuzz import fuzz

from app.config import Settings
from app.schemas import Candidate, CandidateJudgement, QueryIntent, RelevanceBatch
from app.services.llm_service import LLMService, LLMUnavailableError
from app.utils.normalizers import normalize_name, registered_domain

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You judge whether public search results are relevant prospects for a query.
Use ONLY the given title/snippet text. Never use outside knowledge about a person.
For each item return:
- entity_type: "individual" (a specific person's own profile), "business" (a specific business/brand's own
  profile or website), or "irrelevant" (news/article/listicle/directory/job post/event/group/generic page,
  a famous public institution such as a pro sports team or league, or not enough information).
- name: the person's or business's name copied EXACTLY as written in the title/snippet; null if none.
- interest_match: text shows a real connection to the interest/industry (not just a keyword in a URL).
- location_match: text places them in the target location (city/metro; country alone is weak).
- audience_match: they plausibly belong to the target audience (e.g. a fan, a founder, an owner).
- score 0-100: 80+ strong evidence for interest AND location; 50-79 good evidence for interest/audience
  with location likely; <50 weak, guesswork or name-only.
- evidence: a short quote (max 15 words) copied EXACTLY from the item text that supports the decision.
Items titled "Post by @handle: ..." are public posts; judge the AUTHOR account (individual if it looks
like a person's own account, business if a brand/company page) using the post text as evidence.
Never mark someone relevant from their name alone. Return one judgement per item id."""


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\"'“”‘’…]", "", text or "")).strip().lower()


_INVISIBLE = re.compile(r"[​-‏‪-‮⁦-⁩﻿]")


def clean_name(name: str) -> str:
    return " ".join(_INVISIBLE.sub("", name).split()).strip(" -|•·,")


def website_matches_name(url: str, name: str) -> bool:
    """An owned website's domain should resemble the business/person name (rejects listing sites)."""
    label = registered_domain(url).split(".")[0].replace("-", "")
    if "/" in url.split("://", 1)[-1]:  # link-hub page like linktr.ee/<handle>
        label = url.rstrip("/").rsplit("/", 1)[-1].lower()
    words = normalize_name(name).split()
    compact = "".join(words)
    initials = "".join(w[0] for w in words)
    distinctive = [w for w in words if len(w) >= 3 and w not in _GENERIC_NAME_WORDS]
    core = label
    for g in sorted(_GENERIC_NAME_WORDS, key=len, reverse=True):
        core = core.replace(g, "")
    return bool(compact) and (
        fuzz.partial_ratio(label, compact) >= 75
        or (len(initials) >= 2 and label.startswith(initials))
        or any(w in label for w in distinctive)
        or (len(core) >= 3 and core in compact)
    )


_GENERIC_NAME_WORDS = {
    "the", "and", "restaurant", "restaurants", "cafe", "kitchen", "bar", "grill", "dubai", "london", "new", "york",
    "agency", "digital", "marketing", "media", "group", "company", "llc", "ltd", "inc", "studio", "studios",
    "solutions", "services", "global", "international", "official", "club", "team", "india", "usa", "uae", "uk",
}


def _contains(haystack: str, needle: str | None, threshold: int = 90) -> bool:
    if not needle:
        return False
    h, n = _norm(haystack), _norm(needle).strip(". ")
    if not n:
        return False
    return n in h or fuzz.partial_ratio(n, h) >= threshold


class RelevanceService:
    def __init__(self, llm: LLMService, settings: Settings) -> None:
        self.llm = llm
        self.settings = settings

    @staticmethod
    def prefilter(cands: list[Candidate], intent: QueryIntent) -> list[Candidate]:
        """Cheap deterministic filter: keep items whose text mentions the location or the interest."""
        loc = intent.location
        loc_terms = {t.lower() for t in [*intent.location_aliases, loc.city, loc.state] if t}
        topic_terms = {t.lower() for t in [*intent.keywords, intent.interest, *intent.role_terms] if t}
        kept = []
        for c in cands:
            if not (c.name_hint or c.title):
                continue
            text = c.text.lower()
            if any(t in text for t in loc_terms) or any(t in text for t in topic_terms):
                kept.append(c)
        return kept

    async def evaluate(self, cands: list[Candidate], intent: QueryIntent) -> list[Candidate]:
        return (await self.evaluate_with_status(cands, intent))[0]

    async def evaluate_with_status(
        self, cands: list[Candidate], intent: QueryIntent
    ) -> tuple[list[Candidate], bool]:
        """Return (accepted, degraded). Raises LLMUnavailableError if EVERY batch failed."""
        if not cands:
            return [], False
        size = self.settings.relevance_batch_size
        batches = [cands[i:i + size] for i in range(0, len(cands), size)]
        results = await asyncio.gather(*(self._judge(b, intent) for b in batches), return_exceptions=True)
        failures = [r for r in results if isinstance(r, Exception)]
        if failures and len(failures) == len(batches):
            raise LLMUnavailableError(f"all {len(batches)} relevance batches failed: {failures[0]}")
        accepted: list[Candidate] = []
        for batch, res in zip(batches, results):
            if isinstance(res, Exception):
                log.warning("relevance batch failed: %s", res)
                continue
            by_id = {j.id: j for j in res.judgements}
            for c in batch:
                j = by_id.get(c.id)
                if j and self._accept(c, j, intent):
                    accepted.append(c)
        return accepted, bool(failures)

    async def _judge(self, batch: list[Candidate], intent: QueryIntent) -> RelevanceBatch:
        target = {
            "audience": intent.audience,
            "interest": intent.interest,
            "target_type": intent.target_type,
            "location": intent.location.model_dump(exclude={"country_code"}),
        }
        items = [
            {"id": c.id, "platform": c.platform, "title": c.title[:160], "text": c.snippet[:320],
             **({"profile_location": c.location_text} if c.location_text else {})}
            for c in batch
        ]
        user = f"Target: {json.dumps(target, ensure_ascii=False)}\nItems:\n" + "\n".join(
            json.dumps(i, ensure_ascii=False) for i in items
        )
        return await self.llm.parse(
            stage="relevance", system=SYSTEM_PROMPT, user=user, schema=RelevanceBatch,
            max_output_tokens=200 + 120 * len(batch),
        )

    def _accept(self, c: Candidate, j: CandidateJudgement, intent: QueryIntent) -> bool:
        if j.entity_type == "irrelevant":
            return False
        if intent.target_type == "individual" and j.entity_type != "individual":
            return False
        if not (j.interest_match or j.audience_match):
            return False
        if j.score < self.settings.relevance_min_score:
            return False
        source_text = f"{c.title} {c.snippet} {c.location_text or ''}"
        # Anti-hallucination: the evidence must really be in the source text.
        if not _contains(source_text, j.evidence):
            log.info("dropped %s: evidence not found in source", c.url)
            return False
        # Name must belong to the account and come from the source text. Snippets often mention OTHER
        # people, so for profiles the title-derived name wins; for posts only "Name (@handle)" counts.
        llm_name_ok = bool(j.name) and _contains(source_text, j.name, threshold=95)
        if c.kind != "website" and c.name_hint:
            c.name = c.name_hint
        elif llm_name_ok and not c.from_post:
            c.name = j.name.strip()
        elif c.handle and c.kind in ("profile", "channel") and not c.handle.isdigit():
            c.name = f"@{c.handle}"  # public handle from the profile URL; no real name was published
        else:
            log.info("dropped %s: no verifiable name", c.url)
            return False
        c.name = clean_name(c.name)
        if c.kind == "website" and not website_matches_name(c.url, c.name):
            log.info("dropped %s: domain does not match %r (likely a directory/listing)", c.url, c.name)
            return False
        c.judgement = j
        return True
