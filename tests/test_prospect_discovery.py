"""Pipeline + API tests with fake LLM and fake platforms (no network)."""

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.platforms.base import PlatformAdapter
from app.platforms.serper_client import SerperClient
from app.services.profile_extractor import candidate_from_search_result
from app.services.prospect_service import ProspectService
from app.services.relevance_service import RelevanceService
from tests.conftest import FakeLLM, judgement, make_candidate, make_intent

LINKEDIN_ITEM = {
    "title": "Jane Doe - Season ticket holder, Washington Commanders | LinkedIn",
    "link": "https://www.linkedin.com/in/jane-doe-dc",
    "subtitle": "Washington, District of Columbia, United States · Analyst · Acme",
    "snippet": "Lifelong NFL fan in Washington DC. Contact: jane.doe.dc@gmail.com",
}
X_ITEM = {
    "title": "Jane Doe (@janedoedc) / X",
    "link": "https://x.com/janedoedc",
    "snippet": "Washington DC | Commanders football all day. jane.doe.dc@gmail.com",
}
NEWS_ITEM = {"title": "Commanders win again", "link": "https://www.washingtonpost.com/sports/x", "snippet": "..."}


class FakeSearchAdapter(PlatformAdapter):
    def __init__(self, name, items, fail=False):
        self.name, self.items, self.fail = name, items, fail

    async def discover(self, intent, ctx):
        if self.fail:
            raise httpx.ConnectError("boom")
        return [c for i in self.items if (c := candidate_from_search_result(i, self.name, "us"))]


def _service(settings, llm, platforms):
    return ProspectService(settings, httpx.AsyncClient(), llm=llm, platforms=platforms)


def test_candidate_extraction_from_search_result():
    c = candidate_from_search_result(LINKEDIN_ITEM, "q", "us")
    assert c.platform == "LinkedIn" and c.name_hint == "Jane Doe"
    assert c.location_text == "Washington, District of Columbia, United States"
    assert c.emails == {"jane.doe.dc@gmail.com"}
    assert candidate_from_search_result(NEWS_ITEM, "q", "us") is None


@pytest.mark.asyncio
async def test_pipeline_consolidates_and_isolates_platform_failure(settings):
    li = candidate_from_search_result(LINKEDIN_ITEM, "q", "us")
    x = candidate_from_search_result(X_ITEM, "q", "us")
    llm = FakeLLM(make_intent(), [
        judgement(li.id, "Jane Doe", "Lifelong NFL fan in Washington DC"),
        judgement(x.id, "Jane Doe", "Commanders football all day"),
    ])
    svc = _service(settings, llm, [
        FakeSearchAdapter("LinkedIn", [LINKEDIN_ITEM]),
        FakeSearchAdapter("X", [X_ITEM, NEWS_ITEM]),
        FakeSearchAdapter("Facebook", [], fail=True),
    ])
    run: dict = {}
    resp = await svc.discover("Football lovers in Washington DC in USA", run_info=run)
    assert resp.success and resp.total_prospects == 1
    p = resp.prospects[0]
    assert p.name == "Jane Doe"
    assert p.location == "Washington, District of Columbia, United States"
    links = {(s.platform, s.link) for s in p.social_link}
    assert links == {
        ("LinkedIn", "https://www.linkedin.com/in/jane-doe-dc"),
        ("X", "https://x.com/janedoedc"),
        ("Email", "mailto:jane.doe.dc@gmail.com"),
    }
    assert llm.calls == ["query_understanding", "relevance"]
    statuses = {r.platform: r.status for r in run["platforms"]}
    assert statuses["Facebook"] == "failed"


@pytest.mark.asyncio
async def test_relevance_drops_hallucinated_evidence_and_names(settings):
    intent = make_intent()
    c1 = make_candidate("c1", "X", "https://x.com/a", handle="a", title="Alex (@a) / X", snippet="DC sports talk")
    c2 = make_candidate("c2", "X", "https://x.com/b", handle="b", title="Bo (@b) / X", snippet="I love NFL games in DC",
                        name_hint="Bo")
    c3 = make_candidate("c3", "X", "https://x.com/c", handle="c", title="Cy (@c) / X", snippet="NFL fan, Washington DC")
    llm = FakeLLM(intent, [
        judgement("c1", "Alex", "season ticket holder for the Commanders"),  # evidence not in text
        judgement("c2", "Robert Brown", "I love NFL games in DC"),          # invented name -> falls back
        judgement("c3", "Cy", "NFL fan, Washington DC", score=30),          # below threshold
    ])
    rel = RelevanceService(llm, settings)
    accepted = await rel.evaluate([c1, c2, c3], intent)
    assert [c.id for c in accepted] == ["c2"]
    assert accepted[0].name == "Bo"  # name taken from the source title, not the LLM's invention


@pytest.mark.asyncio
async def test_individual_query_drops_businesses(settings):
    intent = make_intent()
    c = make_candidate("c1", "Instagram", "https://www.instagram.com/dcteam", handle="dcteam",
                       title="DC Team (@dcteam)", snippet="Official Washington DC football club")
    llm = FakeLLM(intent, [judgement("c1", "DC Team", "Official Washington DC football club", entity="business")])
    assert await RelevanceService(llm, settings).evaluate([c], intent) == []


# ---------------------------------------------------------------- API layer


@pytest.fixture
def client(settings):
    with TestClient(app) as c:
        yield c


def test_api_rejects_empty_query(client):
    r = client.post("/prospect-discovery", json={"query": "  "})
    assert r.status_code == 422
    body = r.json()
    assert body["success"] is False and body["prospects"] == [] and body["total_prospects"] == 0


def test_api_rejects_missing_body(client):
    assert client.post("/prospect-discovery", json={}).status_code == 422


def test_api_invalid_intent_returns_400(client, settings):
    llm = FakeLLM(make_intent(is_valid_prospect_query=False, rejection_reason="Not a prospect query"))
    client.app.state.prospect_service = _service(settings, llm, [FakeSearchAdapter("LinkedIn", [])])
    r = client.post("/prospect-discovery", json={"query": "what is the weather"})
    assert r.status_code == 400 and r.json()["error"] == "Not a prospect query"


def test_api_success_schema(client, settings):
    li = candidate_from_search_result(LINKEDIN_ITEM, "q", "us")
    llm = FakeLLM(make_intent(), [judgement(li.id, "Jane Doe", "Lifelong NFL fan in Washington DC")])
    client.app.state.prospect_service = _service(settings, llm, [FakeSearchAdapter("LinkedIn", [LINKEDIN_ITEM])])
    r = client.post("/prospect-discovery", json={"query": "Football lovers in Washington DC in USA"})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"success", "query", "total_prospects", "prospects"}
    assert body["total_prospects"] == len(body["prospects"]) == 1
    for p in body["prospects"]:
        assert p["name"] and isinstance(p["social_link"], list)
        assert all(set(s) == {"platform", "link"} for s in p["social_link"])


def test_api_all_platforms_down_returns_503(client, settings):
    llm = FakeLLM(make_intent())
    client.app.state.prospect_service = _service(settings, llm, [FakeSearchAdapter("LinkedIn", [], fail=True)])
    r = client.post("/prospect-discovery", json={"query": "Football lovers in Washington DC in USA"})
    assert r.status_code == 503 and r.json()["success"] is False


@pytest.mark.asyncio
async def test_serper_client_bad_key_raises():
    import respx

    from app.platforms.serper_client import SERPER_URL, SearchProviderError

    with respx.mock:
        respx.post(SERPER_URL).mock(return_value=httpx.Response(403, json={"message": "bad key"}))
        async with httpx.AsyncClient() as http:
            with pytest.raises(SearchProviderError):
                await SerperClient("bad", http).search("site:linkedin.com/in test")


def test_website_must_match_name():
    from app.services.relevance_service import clean_name, website_matches_name

    assert website_matches_name("https://www.acmebistro.ae", "Acme Bistro")
    assert website_matches_name("https://www.nyma.agency", "New York Marketing Agency")  # initials
    assert not website_matches_name("https://tbilistings.com", "Muse Marketing Agency")
    assert website_matches_name("https://thekishrestaurant.com", "KISHPERSIAN RESTAURANT")
    assert website_matches_name("https://thekishrestaurant.com", "Kish Persian Restaurant")
    assert not website_matches_name("https://www.hyatt.com", "IKKA Restaurant")
    assert clean_name("Aisha Shakoor‏") == "Aisha Shakoor"


@pytest.mark.asyncio
async def test_post_author_never_takes_a_name_mentioned_in_the_post(settings):
    item = {"title": "Big win today!", "link": "https://www.threads.com/@dr.nabil/post/Abc",
            "snippet": "Congrats to Marvin Lee on the Dubai restaurant opening"}
    c = candidate_from_search_result(item, "q", "ae")
    assert c.from_post and c.url == "https://www.threads.com/@dr.nabil" and c.name_hint is None
    intent = make_intent(target_type="business", location=make_intent().location.model_copy(update={"city": "Dubai"}))
    llm = FakeLLM(intent, [judgement(c.id, "Marvin Lee", "Dubai restaurant opening")])
    accepted = await RelevanceService(llm, settings).evaluate([c], intent)
    assert accepted[0].name == "@dr.nabil"


@pytest.mark.asyncio
async def test_website_enrichment_extracts_contacts_and_drops_ambiguous_ones(fake_dns):
    import respx

    from app.services.profile_extractor import WebsiteEnricher

    home = """<html><body><a href="mailto:hello@acmebistro.ae">Email</a>
      <a href="https://wa.me/971501234567">WhatsApp</a>
      <a href="https://www.instagram.com/acmebistro/">IG</a><a href="/contact-us">Contact</a></body></html>"""
    contact = "<html><body>" + "".join(f'<a href="tel:+97144{n:06d}">x</a>' for n in range(260760, 260765)) + "</body></html>"
    cand = make_candidate("w", "Google", "https://acmebistro.ae", kind="website", handle="acmebistro.ae")
    with respx.mock:
        respx.get("https://acmebistro.ae/robots.txt").mock(return_value=httpx.Response(404))
        respx.get("https://acmebistro.ae", path="/").mock(return_value=httpx.Response(200, text=home, headers={"content-type": "text/html"}))
        respx.get("https://acmebistro.ae/contact-us").mock(return_value=httpx.Response(200, text=contact, headers={"content-type": "text/html"}))
        async with httpx.AsyncClient() as http:
            await WebsiteEnricher(http, timeout=5).enrich(cand, "ae")
    assert cand.emails == {"hello@acmebistro.ae"}
    assert cand.whatsapp == {"https://wa.me/971501234567"}
    assert "https://www.instagram.com/acmebistro" in cand.linked_profiles
    assert cand.phones == set()  # 5 numbers on one page -> ambiguous -> not attached
