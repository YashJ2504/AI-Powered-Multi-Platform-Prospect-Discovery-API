from app.schemas import ProfileRef
from app.services.deduplication_service import consolidate
from tests.conftest import make_candidate


def _named(c, name):
    c.name = name
    return c


def test_cross_link_merges_website_and_instagram():
    site = _named(make_candidate("a", "Google", "https://acmebistro.ae", kind="website", handle="acmebistro.ae"), "Acme Bistro")
    ig = _named(make_candidate("b", "Instagram", "https://www.instagram.com/acmebistro", handle="acmebistro"), "Acme Bistro Dubai")
    site.linked_profiles[ig.url] = ProfileRef("Instagram", ig.url, "acmebistro")
    groups = consolidate([site, ig])
    assert len(groups) == 1


def test_shared_email_merges():
    a = _named(make_candidate("a", "X", "https://x.com/jdoe", handle="jdoe", emails={"jd@gmail.com"}), "J Doe")
    b = _named(make_candidate("b", "Instagram", "https://www.instagram.com/doe.j", handle="doe.j", emails={"jd@gmail.com"}), "Jane")
    assert len(consolidate([a, b])) == 1


def test_same_handle_and_name_across_platforms_merges():
    a = _named(make_candidate("a", "X", "https://x.com/janedoedc", handle="janedoedc"), "Jane Doe")
    b = _named(make_candidate("b", "Threads", "https://www.threads.com/@janedoedc", handle="janedoedc"), "Jane Doe")
    assert len(consolidate([a, b])) == 1


def test_same_name_same_city_without_shared_signal_stays_separate():
    a = _named(make_candidate("a", "LinkedIn", "https://www.linkedin.com/in/john-smith-1", handle="john-smith-1",
                              location_text="Washington DC"), "John Smith")
    b = _named(make_candidate("b", "Instagram", "https://www.instagram.com/jsmith_dc_sports", handle="jsmith_dc_sports",
                              location_text="Washington DC"), "John Smith")
    assert len(consolidate([a, b])) == 2


def test_two_profiles_on_same_platform_never_merge_on_name():
    a = _named(make_candidate("a", "LinkedIn", "https://www.linkedin.com/in/john-smith-1", handle="john-smith-1"), "John Smith")
    b = _named(make_candidate("b", "LinkedIn", "https://www.linkedin.com/in/john-smith-2", handle="john-smith-2"), "John Smith")
    assert len(consolidate([a, b])) == 2
