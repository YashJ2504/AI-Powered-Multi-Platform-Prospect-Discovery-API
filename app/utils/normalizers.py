"""URL canonicalisation, platform URL classification and name normalisation."""

from __future__ import annotations

import re
import unicodedata
from urllib.parse import parse_qs, urlsplit, urlunsplit

from app.schemas import ProfileRef

# Hosts that are social/aggregator sites: a URL on these hosts is only useful if it
# matches a known profile pattern; otherwise it is dropped (never treated as a website).
SOCIAL_HOSTS = {
    "linkedin.com", "instagram.com", "facebook.com", "fb.com", "x.com", "twitter.com",
    "threads.net", "threads.com", "youtube.com", "youtu.be", "wa.me", "whatsapp.com",
    "tiktok.com", "pinterest.com", "reddit.com", "snapchat.com", "t.me", "telegram.me",
}

# Domains that are directories, marketplaces, news or reference sites. Their pages are
# about many people, so they never become a prospect's own website.
NON_PROSPECT_DOMAINS = {
    "wikipedia.org", "wikimedia.org", "yelp.com", "tripadvisor.com", "tripadvisor.in", "zomato.com",
    "talabat.com", "deliveroo.ae", "deliveroo.co.uk", "ubereats.com", "doordash.com", "grubhub.com",
    "opentable.com", "justdial.com", "sulekha.com", "indiamart.com", "clutch.co", "goodfirms.co",
    "designrush.com", "upcity.com", "sortlist.com", "expertise.com", "crunchbase.com", "glassdoor.com",
    "indeed.com", "ziprecruiter.com", "upwork.com", "fiverr.com", "angel.co", "wellfound.com",
    "f6s.com", "tracxn.com", "pitchbook.com", "zoominfo.com", "rocketreach.co", "apollo.io",
    "signalhire.com", "contactout.com", "lusha.com", "meetup.com", "eventbrite.com", "eventbrite.co.uk",
    "quora.com", "medium.com", "substack.com", "github.com", "amazon.com", "ebay.com", "google.com",
    "apple.com", "bing.com", "duckduckgo.com", "yahoo.com", "msn.com", "espn.com", "espncricinfo.com",
    "nfl.com", "mlssoccer.com", "bbc.co.uk", "bbc.com", "cnn.com", "nytimes.com", "washingtonpost.com",
    "theguardian.com", "forbes.com", "businessinsider.com", "techcrunch.com", "timeout.com",
    "timesofindia.indiatimes.com", "indiatimes.com", "hindustantimes.com", "ndtv.com", "khaleejtimes.com",
    "gulfnews.com", "thenationalnews.com", "eater.com", "infatuation.com", "michelin.com",
    "guide.michelin.com", "foursquare.com", "mapquest.com", "yellowpages.com", "yell.com",
    "bbb.org", "manta.com", "chamberofcommerce.com", "patch.com", "wtop.com", "washingtonian.com",
    "dcist.com", "axios.com", "statista.com", "ycombinator.com", "producthunt.com", "seedtable.com",
    "startupblink.com", "beauhurst.com", "uktech.news", "sifted.eu", "tiktok.com", "wikihow.com",
    "fandom.com", "fifa.com", "uefa.com", "premierleague.com", "icc-cricket.com", "bcci.tv",
    "cricbuzz.com", "fotmob.com", "transfermarkt.com", "sofascore.com", "stackoverflow.com",
    "slideshare.net", "scribd.com", "issuu.com", "dribbble.com", "behance.net", "deviantart.com",
}

# Link-hub / personal-page hosts where the *path* identifies the person.
PATH_IDENTITY_HOSTS = {"linktr.ee", "about.me", "beacons.ai", "bio.link", "carrd.co", "lnk.bio"}

_TRACKING_PARAMS = re.compile(r"^(utm_|fbclid|gclid|igshid|igsh|ref|ref_src|si|trk|lipi|originalSubdomain)", re.I)

_RESERVED = {
    "instagram": {"p", "reel", "reels", "explore", "stories", "accounts", "tv", "about", "developer",
                  "legal", "direct", "web", "privacy", "terms", "directory", "popular", "topics"},
    "x": {"home", "search", "explore", "i", "hashtag", "intent", "share", "settings", "login", "signup",
          "messages", "notifications", "tos", "privacy", "compose", "account", "who_to_follow", "jobs"},
    "facebook": {"groups", "events", "watch", "marketplace", "gaming", "help", "login", "share", "sharer",
                 "sharer.php", "story.php", "photo.php", "photo", "photos", "permalink.php", "hashtag",
                 "public", "dialog", "plugins", "policies", "privacy", "reel", "reels", "stories", "search",
                 "media", "business", "ads", "settings", "notes", "home.php", "l.php", "video.php", "videos",
                 "posts", "places", "pg", "fundraisers", "messages", "friends", "bookmarks", "recover"},
}


def _host(netloc: str) -> str:
    host = netloc.lower().split("@")[-1].split(":")[0]
    for prefix in ("www.", "m.", "mobile.", "web.", "mbasic.", "touch."):
        if host.startswith(prefix):
            host = host[len(prefix):]
    return host


def registered_domain(url: str) -> str:
    """Best-effort registrable domain (e.g. 'shop.acme.co.uk' -> 'acme.co.uk')."""
    host = _host(urlsplit(url if "//" in url else f"https://{url}").netloc)
    parts = host.split(".")
    if len(parts) >= 3 and len(parts[-1]) == 2 and parts[-2] in {"co", "com", "org", "net", "ac", "gov", "ltd", "plc"}:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _domain_matches(host: str, domains: set[str]) -> bool:
    return any(host == d or host.endswith("." + d) for d in domains)


def canonicalize_url(url: str) -> str:
    """https, lowercase host, no tracking params, no fragment, no trailing slash."""
    url = url.strip()
    if url.startswith("//"):
        url = "https:" + url
    if "://" not in url:
        url = "https://" + url
    parts = urlsplit(url)
    query = "&".join(
        p for p in parts.query.split("&") if p and not _TRACKING_PARAMS.match(p.split("=", 1)[0])
    )
    path = re.sub(r"/{2,}", "/", parts.path).rstrip("/")
    return urlunsplit(("https", parts.netloc.lower(), path, query, ""))


_IG_LIKES_AUTHOR = re.compile(
    r"\d[\d,.]*[KkMm]?\s+likes?,\s*\d[\d,.]*[KkMm]?\s+comments?\s*-\s*([A-Za-z0-9._]{1,30})\s+(?:on|-)\s", re.I
)
_PAREN_HANDLE = re.compile(r"\(@([A-Za-z0-9._]{1,30})\)")


def author_profile(url: str, title: str = "", snippet: str = "") -> ProfileRef | None:
    """For a public POST/REEL/VIDEO URL, return the author's profile when the author's handle is
    stated in the URL path or in the platform's own result title/snippet. Never guesses."""
    try:
        parts = urlsplit(canonicalize_url(url))
    except ValueError:
        return None
    host = _host(parts.netloc)
    segs = [s for s in parts.path.split("/") if s]
    if not segs:
        return None
    content_segs = {"p", "reel", "reels", "tv", "tagged", "status", "post", "posts", "videos", "photos",
                    "shorts", "streams", "featured", "playlists", "community", "about"}

    if host in {"instagram.com", "instagr.am"}:
        if len(segs) >= 2 and segs[1] in content_segs:
            return classify_url(f"https://www.instagram.com/{segs[0]}")
        if segs[0] in {"p", "reel", "tv"}:
            # Titles like "Nobu on Instagram: ..." show the DISPLAY name, not the handle: never used.
            for pattern, text in ((_PAREN_HANDLE, title), (_IG_LIKES_AUTHOR, snippet),
                                  (_IG_LIKES_AUTHOR, title)):
                if m := pattern.search(text or ""):
                    return classify_url(f"https://www.instagram.com/{m.group(1)}")
        return None
    if host in {"x.com", "twitter.com"} and len(segs) >= 3 and segs[1] == "status":
        return classify_url(f"https://x.com/{segs[0]}")
    if host in {"threads.net", "threads.com"} and len(segs) >= 2 and segs[0].startswith("@"):
        return classify_url(f"https://www.threads.com/{segs[0]}")
    if host in {"facebook.com", "fb.com"} and len(segs) >= 2 and segs[1] in content_segs:
        return classify_url(f"https://www.facebook.com/{segs[0]}")
    if host == "youtube.com" and len(segs) >= 2 and segs[0].startswith("@"):
        return classify_url(f"https://www.youtube.com/{segs[0]}")
    if (host == "linkedin.com" or host.endswith(".linkedin.com")) and len(segs) >= 3 and segs[0] in {"in", "company"}:
        return classify_url(f"https://www.linkedin.com/{segs[0]}/{segs[1]}")
    return None


def classify_url(url: str) -> ProfileRef | None:
    """Map a URL to a canonical public profile, an owned website, or None.

    Returns None for posts, search pages, groups, share links, directories, news, etc.
    (see author_profile() for mapping a post to its author's profile).
    """
    try:
        parts = urlsplit(canonicalize_url(url))
    except ValueError:
        return None
    host = _host(parts.netloc)
    path = parts.path or "/"
    segs = [s for s in path.split("/") if s]

    # LinkedIn (incl. country subdomains like uk.linkedin.com)
    if host == "linkedin.com" or host.endswith(".linkedin.com"):
        if len(segs) == 2 and segs[0] == "in":
            return ProfileRef("LinkedIn", f"https://www.linkedin.com/in/{segs[1].lower()}", segs[1].lower(), "profile")
        if len(segs) == 2 and segs[0] in {"company", "school"}:
            return ProfileRef("LinkedIn", f"https://www.linkedin.com/company/{segs[1].lower()}", segs[1].lower(), "company")
        return None

    if host in {"instagram.com", "instagr.am"}:
        if len(segs) == 1 and re.fullmatch(r"[A-Za-z0-9._]{1,30}", segs[0]) and segs[0].lower() not in _RESERVED["instagram"]:
            h = segs[0].lower()
            return ProfileRef("Instagram", f"https://www.instagram.com/{h}", h, "profile")
        return None

    if host in {"x.com", "twitter.com"}:
        if len(segs) == 1 and re.fullmatch(r"[A-Za-z0-9_]{1,15}", segs[0]) and segs[0].lower() not in _RESERVED["x"]:
            h = segs[0].lower()
            return ProfileRef("X", f"https://x.com/{h}", h, "profile")
        return None

    if host in {"threads.net", "threads.com"}:
        if len(segs) == 1 and re.fullmatch(r"@[A-Za-z0-9._]{1,30}", segs[0]):
            h = segs[0][1:].lower()
            return ProfileRef("Threads", f"https://www.threads.com/@{h}", h, "profile")
        return None

    if host in {"facebook.com", "fb.com"}:
        if segs == ["profile.php"]:
            pid = parse_qs(parts.query).get("id", [None])[0]
            if pid and pid.isdigit():
                return ProfileRef("Facebook", f"https://www.facebook.com/profile.php?id={pid}", pid, "profile")
            return None
        if len(segs) == 3 and segs[0] == "people" and segs[2].isdigit():
            return ProfileRef("Facebook", f"https://www.facebook.com/people/{segs[1]}/{segs[2]}", segs[2], "profile")
        if len(segs) == 1 and re.fullmatch(r"[A-Za-z0-9.\-]{3,80}", segs[0]) and segs[0].lower() not in _RESERVED["facebook"]:
            h = segs[0].lower()
            return ProfileRef("Facebook", f"https://www.facebook.com/{h}", h, "profile")
        return None

    if host in {"youtube.com", "youtu.be"} or host.endswith(".youtube.com"):
        if host == "tv.youtube.com":
            return None
        if len(segs) >= 1 and segs[0].startswith("@") and len(segs[0]) > 1 and (len(segs) == 1 or segs[1] in {
                "videos", "featured", "shorts", "streams", "about", "playlists", "community"}):
            h = segs[0][1:].lower()
            return ProfileRef("YouTube", f"https://www.youtube.com/@{h}", h, "channel")
        if len(segs) == 2 and segs[0] == "channel" and segs[1].startswith("UC"):
            return ProfileRef("YouTube", f"https://www.youtube.com/channel/{segs[1]}", segs[1], "channel")
        if len(segs) == 2 and segs[0] in {"c", "user"}:
            return ProfileRef("YouTube", f"https://www.youtube.com/{segs[0]}/{segs[1]}", segs[1].lower(), "channel")
        return None

    if host == "wa.me" or host.endswith("whatsapp.com"):
        return None  # WhatsApp links are contact details, handled by validators.normalize_whatsapp

    if _domain_matches(host, SOCIAL_HOSTS) or _domain_matches(host, NON_PROSPECT_DOMAINS):
        return None
    if "." not in host or host.endswith((".gov", ".edu", ".mil")):
        return None

    # Owned website (business or personal).
    if host in PATH_IDENTITY_HOSTS and segs:
        return ProfileRef("Google", f"https://{host}/{segs[0]}", segs[0].lower(), "website")
    return ProfileRef("Google", f"https://{parts.netloc.lower()}", host, "website")


_HONORIFICS = {"mr", "mrs", "ms", "miss", "dr", "prof", "sir", "eng", "ca", "adv"}


def normalize_name(name: str | None) -> str:
    """Lowercase, accent-free, punctuation-free, honorific-free name for comparison."""
    if not name:
        return ""
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    name = re.sub(r"\(.*?\)|@\S+", " ", name)
    tokens = re.findall(r"[a-z0-9]+", name.lower())
    return " ".join(t for t in tokens if t not in _HONORIFICS)


def normalize_handle(handle: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (handle or "").lower())


_TITLE_SUFFIXES = re.compile(
    r"\s*(\|\s*LinkedIn|[•·]\s*Instagram.*|[•·]\s*Threads.*|/\s*X\s*$|/\s*Twitter\s*$|on X:.*|"
    r"\|\s*Facebook|-\s*Facebook|-\s*YouTube|\|\s*YouTube)\s*$",
    re.I,
)


def name_from_title(title: str, platform: str) -> str | None:
    """Deterministic name guess from a search-result title (verified later)."""
    if not title:
        return None
    t = _TITLE_SUFFIXES.sub("", title).strip()
    t = re.sub(r"\s*\(@[^)]*\)", "", t).strip()  # "Jane Doe (@jane)" -> "Jane Doe"
    if platform == "LinkedIn":
        t = t.split(" - ")[0].split(" – ")[0]
    else:
        t = re.split(r"\s[-–|:]\s", t)[0]
    t = t.strip(" -|•·")
    if not t or len(t) > 80 or t.lower() in {"instagram", "facebook", "linkedin", "x", "youtube", "threads", "home"}:
        return None
    return t
