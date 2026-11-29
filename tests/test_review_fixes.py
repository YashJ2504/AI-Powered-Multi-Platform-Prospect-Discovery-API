"""Regression tests for code-review findings."""

import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from app import cache
from app.platforms.base import PlatformAdapter
from app.schemas import ProspectResponse
from app.services.deduplication_service import consolidate
from app.services.llm_service import LLMUnavailableError
from app.services.prospect_service import ProspectService
from app.services.relevance_service import RelevanceService
from app.utils.net_safety import _is_public_ip, _peer_ip
from app.utils.normalizers import author_profile
from app.utils.validators import extract_phones, normalize_phone
from tests.conftest import FakeLLM, judgement, make_candidate, make_intent


def test_instagram_display_name_is_never_used_as_handle():
    assert author_profile("https://www.instagram.com/p/Ab1/", "Nobu on Instagram: Dinner tonight", "") is None


def test_shared_host_pages_are_different_people():
    a = make_candidate("a", "Google", "https://linktr.ee/janefan", kind="website", handle="janefan")
    b = make_candidate("b", "Google", "https://linktr.ee/mikefan", kind="website", handle="mikefan")
    c = make_candidate("c", "Google", "https://alice.wordpress.com", kind="website", handle="alice.wordpress.com")
    d = make_candidate("d", "Google", "https://bob.wordpress.com", kind="website", handle="bob.wordpress.com")
    e = make_candidate("e", "Google", "https://www.acme.ae", kind="website", handle="acme.ae")
    f = make_candidate("f", "Google", "https://acme.ae", kind="website", handle="acme.ae")
    for x, n in zip((a, b, c, d, e, f), ("Jane", "Mike", "Alice", "Bob", "Acme", "Acme")):
        x.name = n
    groups = consolidate([a, b, c, d, e, f])
    assert len(groups) == 5  # only www.acme.ae + acme.ae merge


def test_phone_without_region_is_not_guessed():
    assert normalize_phone("4155550199", None) is None            # would become +41 (Switzerland)
    assert normalize_phone("0044 20 7946 0958", None) == "+442079460958"
    assert extract_phones("call 020 7946 0958", None) == set()      # national format, no country
    assert extract_phones("call +44 20 7946 0958", None) == {"+442079460958"}


class _FailingLLM(FakeLLM):
    async def parse(self, *, stage, system, user, schema, max_output_tokens=4000):
        if stage == "relevance":
            raise LLMUnavailableError("OpenAI 500: request id req_123, key sk-proj-****abcd")
        return await super().parse(stage=stage, system=system, user=user, schema=schema)


class _OneResult(PlatformAdapter):
    name = "LinkedIn"

    def __init__(self, fail=False):
        self.fail = fail

    async def discover(self, intent, ctx):
        if self.fail:
            raise httpx.ConnectError("down")
        return [make_candidate("c1", "LinkedIn", "https://www.linkedin.com/in/jane", handle="jane",
                               title="Jane Doe - NFL fan | LinkedIn", snippet="NFL fan in Washington DC",
                               name_hint="Jane Doe")]


@pytest.mark.asyncio
async def test_relevance_total_failure_raises(settings):
    rel = RelevanceService(_FailingLLM(make_intent()), settings)
    c = make_candidate("c1", "X", "https://x.com/a", handle="a", title="A", snippet="NFL fan DC", name_hint="A")
    with pytest.raises(LLMUnavailableError):
        await rel.evaluate([c], make_intent())


def test_api_relevance_outage_is_503_with_generic_message(settings):
    from app.main import app

    with TestClient(app) as client:
        client.app.state.prospect_service = ProspectService(settings, httpx.AsyncClient(),
                                                            llm=_FailingLLM(make_intent()), platforms=[_OneResult()])
        r = client.post("/prospect-discovery", json={"query": "Football lovers in Washington DC in USA"})
    assert r.status_code == 503
    assert "sk-" not in r.text and "req_" not in r.text


@pytest.mark.asyncio
async def test_degraded_response_is_not_cached(settings):
    llm = FakeLLM(make_intent(), [judgement("c1", "Jane Doe", "NFL fan in Washington DC")])
    svc = ProspectService(settings, httpx.AsyncClient(), llm=llm, platforms=[_OneResult(), _Failing()])
    await svc.discover("Football lovers in Washington DC in USA")
    assert not cache.response_cache
    svc_ok = ProspectService(settings, httpx.AsyncClient(), llm=llm, platforms=[_OneResult()])
    await svc_ok.discover("Football lovers in Washington DC in USA")
    assert len(cache.response_cache) == 1


class _Failing(_OneResult):
    name = "Facebook"

    def __init__(self):
        super().__init__(fail=True)


def test_request_deadline_returns_504(monkeypatch):
    from app import main

    class Slow:
        async def discover(self, query):
            await asyncio.sleep(5)
            return ProspectResponse(query=query, total_prospects=0, prospects=[])

    monkeypatch.setattr(main.settings, "request_timeout_seconds", 0.1)
    with TestClient(main.app) as client:
        client.app.state.prospect_service = Slow()
        r = client.post("/prospect-discovery", json={"query": "Football lovers in Washington DC"})
    assert r.status_code == 504 and r.json()["success"] is False


def test_peer_ip_check_blocks_rebinding():
    class Stream:
        def __init__(self, ip):
            self.ip = ip

        def get_extra_info(self, key):
            return (self.ip, 443) if key == "server_addr" else None

    resp = httpx.Response(200, extensions={"network_stream": Stream("169.254.169.254")})
    assert _peer_ip(resp) == "169.254.169.254" and not _is_public_ip(_peer_ip(resp))
    assert _peer_ip(httpx.Response(200)) is None


# ------------------------------------------------------------------ round 2


def test_linkedin_role_is_not_taken_as_location():
    from app.services.profile_extractor import _linkedin_location

    assert _linkedin_location("Founder · Acme Ltd") is None
    assert _linkedin_location("London · Founder · Acme") == "London"
    assert _linkedin_location("Washington DC-Baltimore Area · VP") == "Washington DC-Baltimore Area"
    assert _linkedin_location("New York, New York, United States · Owner") == "New York, New York, United States"
    assert _linkedin_location("500+ connections · Acme") is None


def _html(body):
    return httpx.Response(200, text=f"<html><body>{body}</body></html>", headers={"content-type": "text/html"})


@pytest.mark.asyncio
async def test_offsite_redirect_contacts_not_attributed(fake_dns):
    import respx

    from app.services.profile_extractor import WebsiteEnricher

    cand = make_candidate("w", "Google", "https://acmebistro.ae", kind="website", handle="acmebistro.ae")
    with respx.mock:
        respx.get("https://acmebistro.ae/robots.txt").mock(return_value=httpx.Response(404))
        respx.get("https://acmebistro.ae", path="/").mock(
            return_value=httpx.Response(301, headers={"location": "https://parking-co.com/lander"}))
        respx.get("https://parking-co.com/robots.txt").mock(return_value=httpx.Response(404))
        respx.get("https://parking-co.com/lander").mock(
            return_value=_html('<a href="mailto:sales@parking-co.com">buy this domain</a>'))
        async with httpx.AsyncClient() as http:
            await WebsiteEnricher(http, timeout=5).enrich(cand, "ae")
    assert cand.emails == set()


@pytest.mark.asyncio
async def test_ambiguity_checked_across_both_pages_and_mailto_decoded(fake_dns):
    import respx

    from app.services.profile_extractor import WebsiteEnricher

    home = '<a href="https://www.instagram.com/acmebistro">IG</a><a href="/contact">Contact</a>' \
           '<a href="https://x.com/acmebistro">X</a>'
    contact = '<a href="https://www.instagram.com/pixelstudio">site by</a>' \
              '<a href="mailto:hello%40acmebistro.ae,events@acmebistro.ae">mail</a>'
    cand = make_candidate("w", "Google", "https://acmebistro.ae", kind="website", handle="acmebistro.ae")
    with respx.mock:
        respx.get("https://acmebistro.ae/robots.txt").mock(return_value=httpx.Response(404))
        respx.get("https://acmebistro.ae", path="/").mock(return_value=_html(home))
        respx.get("https://acmebistro.ae/contact").mock(return_value=_html(contact))
        async with httpx.AsyncClient() as http:
            await WebsiteEnricher(http, timeout=5).enrich(cand, "ae")
    platforms = sorted(r.platform for r in cand.linked_profiles.values())
    assert platforms == ["X"]  # two different Instagram accounts across pages -> neither attached
    assert cand.emails == {"hello@acmebistro.ae", "events@acmebistro.ae"}


@pytest.mark.asyncio
async def test_robots_403_disallows(fake_dns):
    import respx

    from app.services.profile_extractor import WebsiteEnricher

    cand = make_candidate("w", "Google", "https://private.example", kind="website", handle="private.example")
    with respx.mock:
        respx.get("https://private.example/robots.txt").mock(return_value=httpx.Response(403))
        home = respx.get("https://private.example", path="/").mock(return_value=_html('<a href="mailto:a@private.example">m</a>'))
        async with httpx.AsyncClient() as http:
            await WebsiteEnricher(http, timeout=5).enrich(cand, "us")
    assert not home.called and cand.emails == set()


@pytest.mark.asyncio
async def test_real_trailing_period_kept_but_ellipsis_removed(settings):
    li = make_candidate("c1", "LinkedIn", "https://www.linkedin.com/company/acme", kind="company", handle="acme",
                        title="Acme Inc. | LinkedIn", snippet="NFL fan club in Washington DC", name_hint="Acme Inc.")
    th = make_candidate("c2", "Threads", "https://www.threads.com/@dcfans", handle="dcfans",
                        title="DC Football Fans Club and Weekly Watch Parties ...", snippet="NFL fans Washington DC",
                        name_hint="DC Football Fans Club and Weekly Watch Parties ...")

    class Adapter(PlatformAdapter):
        name = "LinkedIn"

        async def discover(self, intent, ctx):
            return [li, th]

    intent = make_intent(target_type="business")
    llm = FakeLLM(intent, [judgement("c1", "Acme Inc.", "NFL fan club in Washington DC", entity="business"),
                           judgement("c2", None, "NFL fans Washington DC", entity="business")])
    svc = ProspectService(settings, httpx.AsyncClient(), llm=llm, platforms=[Adapter()])
    names = {p.name for p in (await svc.discover("Football clubs in Washington DC")).prospects}
    assert names == {"Acme Inc.", "DC Football Fans Club and Weekly Watch Parties"}


def test_country_code_aliases():
    from app.services.query_service import QueryService

    for raw, expected in (("uk", "gb"), ("UK", "gb"), ("us", "us"), ("xx", None)):
        intent = make_intent()
        intent.location.country_code = raw
        assert QueryService._clean(intent).location.country_code == expected


@pytest.mark.asyncio
async def test_unsupported_reasoning_effort_retries_same_model(monkeypatch):
    import openai

    from app.services.llm_service import LLMService

    calls = []

    class Responses:
        async def parse(self, **kw):
            calls.append((kw["model"], "reasoning" in kw))
            if "reasoning" in kw:
                req = httpx.Request("POST", "https://api.openai.com/v1/responses")
                raise openai.BadRequestError("Unsupported value: 'reasoning.effort' does not support 'none'",
                                             response=httpx.Response(400, request=req), body=None)

            class R:
                output_parsed = make_intent()
                usage = None
            return R()

    class Client:
        responses = Responses()

    svc = LLMService(client=Client())
    monkeypatch.setattr(svc.settings, "openai_model", "gpt-5-mini")
    monkeypatch.setattr(svc.settings, "openai_reasoning_effort", "none")
    from app.schemas import QueryIntent

    await svc.parse(stage="t", system="s", user="u", schema=QueryIntent)
    assert calls == [("gpt-5-mini", True), ("gpt-5-mini", False)]
