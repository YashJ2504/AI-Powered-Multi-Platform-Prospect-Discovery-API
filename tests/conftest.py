"""Shared test fixtures. No test touches the network or real API keys."""

from __future__ import annotations

import pytest

from app import cache
from app.config import Settings
from app.schemas import Candidate, CandidateJudgement, Location, QueryIntent, RelevanceBatch


@pytest.fixture(autouse=True)
def _clear_caches():
    cache.clear_all()
    from app import main

    main._hits.clear()
    yield
    cache.clear_all()


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, openai_api_key="test", serper_api_key="test", youtube_api_key="",
                    enable_website_contact_crawl=False)


def make_intent(**overrides) -> QueryIntent:
    data = dict(
        is_valid_prospect_query=True, rejection_reason=None, interest="Football", audience="Football lovers",
        target_type="individual",
        location=Location(city="Washington DC", state="District of Columbia", country="USA", country_code="us"),
        location_aliases=["Washington DC", "Washington, D.C."], keywords=["football", "NFL"], role_terms=[],
    )
    data.update(overrides)
    return QueryIntent(**data)


def make_candidate(cid: str, platform: str, url: str, **kw) -> Candidate:
    defaults = dict(kind="profile", handle=None, title="", snippet="")
    defaults.update(kw)
    return Candidate(id=cid, platform=platform, url=url, **defaults)


class FakeLLM:
    """Returns canned structured outputs; records calls."""

    configured = True

    def __init__(self, intent: QueryIntent, judgements: list[CandidateJudgement] | None = None):
        self.intent = intent
        self.judgements = judgements or []
        self.calls: list[str] = []

    async def parse(self, *, stage, system, user, schema, max_output_tokens=4000):
        self.calls.append(stage)
        if schema is QueryIntent:
            return self.intent
        if schema is RelevanceBatch:
            return RelevanceBatch(judgements=[j for j in self.judgements if f'"{j.id}"' in user])
        raise AssertionError(f"unexpected schema {schema}")


def judgement(cid: str, name: str | None, evidence: str, score: int = 85, entity: str = "individual",
              interest: bool = True, location: bool = True) -> CandidateJudgement:
    return CandidateJudgement(id=cid, entity_type=entity, name=name, interest_match=interest,
                              location_match=location, audience_match=interest, score=score, evidence=evidence)


PUBLIC_IP = "93.184.216.34"


@pytest.fixture
def fake_dns(monkeypatch):
    """host -> IPs map; unknown hosts resolve to a public address."""
    table: dict[str, set[str]] = {}

    async def resolve(host, port):
        return table.get(host, {PUBLIC_IP})

    from app.utils import net_safety

    monkeypatch.setattr(net_safety, "resolve_host", resolve)
    return table
