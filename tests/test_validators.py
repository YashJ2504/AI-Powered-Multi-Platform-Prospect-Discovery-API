import pytest

from app.utils.normalizers import author_profile, canonicalize_url, classify_url, name_from_title
from app.utils.validators import (
    extract_emails,
    extract_phones,
    extract_whatsapp,
    is_valid_email,
    normalize_phone,
    normalize_whatsapp,
)


@pytest.mark.parametrize("email,ok", [
    ("jane.doe@gmail.com", True),
    ("info@acme-restaurant.ae", True),
    ("logo@2x.png", False),
    ("someone@example.com", False),
    ("noreply@acme.com", False),
    ("not-an-email", False),
])
def test_is_valid_email(email, ok):
    assert is_valid_email(email) is ok


def test_extract_emails_from_bio():
    text = "DC sports fan 🏈 | Business: Jane.Doe@Gmail.com | img@3x.png"
    assert extract_emails(text) == {"jane.doe@gmail.com"}


def test_phone_validation_by_region():
    assert normalize_phone("(202) 456-1111", "us") == "+12024561111"
    assert normalize_phone("+1 202-456-1111", None) == "+12024561111"
    assert normalize_phone("+1 000-000-0000", None) is None
    assert normalize_phone("050 123 4567", "ae") == "+971501234567"
    assert normalize_phone("12345", "us") is None


def test_extract_phones_ignores_dates_and_ids():
    assert extract_phones("Founded 2019-2024, order #1234567", "us") == set()
    assert extract_phones("Call us: +91 98250 12345", "in") == {"+919825012345"}


def test_whatsapp_links():
    assert normalize_whatsapp("https://wa.me/971501234567") == "https://wa.me/971501234567"
    assert normalize_whatsapp("https://api.whatsapp.com/send?phone=919825012345&text=hi") == "https://wa.me/919825012345"
    assert normalize_whatsapp("https://wa.me/123") is None
    assert normalize_whatsapp("https://chat.whatsapp.com/AbCdEf") is None  # group invite, not a contact
    assert extract_whatsapp("DM or wa.me/971501234567 for bookings") == {"https://wa.me/971501234567"}


def test_canonicalize_strips_tracking():
    assert canonicalize_url("HTTP://WWW.Instagram.com/jane/?igshid=abc#x") == "https://www.instagram.com/jane"


@pytest.mark.parametrize("url,platform,expected", [
    ("https://uk.linkedin.com/in/Jane-Doe-123", "LinkedIn", "https://www.linkedin.com/in/jane-doe-123"),
    ("https://www.linkedin.com/company/acme/", "LinkedIn", "https://www.linkedin.com/company/acme"),
    ("https://twitter.com/JaneDoe", "X", "https://x.com/janedoe"),
    ("https://www.threads.net/@jane.doe", "Threads", "https://www.threads.com/@jane.doe"),
    ("https://m.facebook.com/profile.php?id=100012345", "Facebook", "https://www.facebook.com/profile.php?id=100012345"),
    ("https://www.youtube.com/@DCFootball", "YouTube", "https://www.youtube.com/@dcfootball"),
    ("https://www.acmebistro.ae/about-us", "Google", "https://www.acmebistro.ae"),
    ("https://linktr.ee/janedoe", "Google", "https://linktr.ee/janedoe"),
])
def test_classify_profile_urls(url, platform, expected):
    ref = classify_url(url)
    assert ref is not None and ref.platform == platform and ref.url == expected


@pytest.mark.parametrize("url", [
    "https://www.instagram.com/p/AbC123/",
    "https://x.com/search?q=football",
    "https://www.facebook.com/groups/dcfootball",
    "https://www.linkedin.com/posts/jane_activity-123",
    "https://www.yelp.com/biz/acme-dubai",
    "https://en.wikipedia.org/wiki/Washington_Commanders",
    "https://www.youtube.com/watch?v=abc",
])
def test_classify_rejects_non_profiles(url):
    assert classify_url(url) is None


def test_author_profile_from_posts():
    assert author_profile("https://x.com/janedoe/status/123").url == "https://x.com/janedoe"
    assert author_profile("https://www.instagram.com/janedoe/reel/Ab1/").url == "https://www.instagram.com/janedoe"
    ref = author_profile("https://www.instagram.com/p/Ab1/", "Jane (@jane.dc) • Instagram", "")
    assert ref.url == "https://www.instagram.com/jane.dc"
    ref = author_profile("https://www.instagram.com/p/Ab1/", "Game day!", "1,204 likes, 33 comments - dcfan22 on October 5, 2025: ...")
    assert ref.url == "https://www.instagram.com/dcfan22"
    assert author_profile("https://www.instagram.com/p/Ab1/", "Game day!", "no author here") is None


def test_name_from_title():
    assert name_from_title("Jane Doe - Founder - Acme | LinkedIn", "LinkedIn") == "Jane Doe"
    assert name_from_title("Jane Doe (@janedoe) • Instagram photos and videos", "Instagram") == "Jane Doe"
    assert name_from_title("Jane Doe (@janedoe) / X", "X") == "Jane Doe"
