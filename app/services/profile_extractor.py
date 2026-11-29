"""Turn raw search/API results into validated candidates, and enrich owned websites.

Everything extracted here is copied from a public source; nothing is generated.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from collections import defaultdict
from urllib.parse import unquote, urljoin, urlsplit
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup
from cachetools import TTLCache

from app.cache import page_cache
from app.schemas import Candidate, ProfileRef
from app.utils.net_safety import UnsafeURLError, assert_public_url, safe_get
from app.utils.normalizers import author_profile, classify_url, name_from_title, registered_domain
from app.utils.validators import (
    extract_emails,
    extract_phones,
    extract_urls,
    extract_whatsapp,
    is_valid_email,
    normalize_phone,
    normalize_whatsapp,
)

log = logging.getLogger(__name__)

USER_AGENT = "Mozilla/5.0 (compatible; ProspectDiscoveryBot/1.0; public-contact-pages-only)"
MAX_PAGE_BYTES = 1_500_000
MAX_CONTACTS_PER_TYPE = 3


def _same_site(original: str, final: str) -> bool:
    return registered_domain(original) == registered_domain(final)


def candidate_id(url: str) -> str:
    return hashlib.sha1(url.encode()).hexdigest()[:10]


def candidate_from_search_result(item: dict, source: str, region: str | None) -> Candidate | None:
    """Build a candidate from one search-engine organic result (title/link/snippet)."""
    link = item.get("link") or ""
    title = (item.get("title") or "").strip()
    snippet = (item.get("snippet") or "").strip()
    ref = classify_url(link)
    from_post = False
    if ref is None:
        # A public post/reel by an identifiable author: the candidate is the author's profile and
        # the post text is the evidence of interest/location.
        ref = author_profile(link, title, snippet)
        from_post = ref is not None
    if ref is None:
        return None
    subtitle = (item.get("subtitle") or "").strip()  # LinkedIn: "City, State, Country · Role · Company"
    location_text = None
    if ref.platform == "LinkedIn" and subtitle:
        location_text = _linkedin_location(subtitle)
    text = " ".join([title, subtitle, snippet])
    if from_post:
        # Post titles are captions, not names: only trust an explicit "Name (@handle)" title.
        m = re.match(r"^(.{2,60}?)\s*\(@" + re.escape(ref.handle or "") + r"\)", title, re.I)
        name_hint = m.group(1).strip() if m else None
        title = f"Post by @{ref.handle}: {title}"
    else:
        name_hint = name_from_title(title, ref.platform)
    cand = Candidate(
        id=candidate_id(ref.url), platform=ref.platform, url=ref.url, kind=ref.kind, handle=ref.handle,
        title=title, snippet=" · ".join(filter(None, [subtitle, snippet])),
        name_hint=name_hint, location_text=location_text, sources={source}, from_post=from_post,
    )
    add_contacts_from_text(cand, text, region)
    return cand


_LOCATION_SUFFIX = re.compile(r"\b(area|region|metropolitan|metro|county|province|emirate)\b", re.I)


def _linkedin_location(subtitle: str) -> str | None:
    """Google's LinkedIn subtitle is 'Location · Role · Company', but the location part is often
    missing ('Founder · Acme'). Only accept the first segment when it looks like a place."""
    segments = [s.strip() for s in subtitle.split(" · ") if s.strip()]
    if not segments:
        return None
    first = segments[0]
    if any(ch.isdigit() for ch in first) or len(first) > 80:
        return None
    if "," in first or _LOCATION_SUFFIX.search(first) or len(segments) >= 3:
        return first
    return None


def add_contacts_from_text(cand: Candidate, text: str, region: str | None) -> None:
    cand.emails |= extract_emails(text)
    cand.phones |= extract_phones(text, region)
    cand.whatsapp |= extract_whatsapp(text)


def add_linked_profiles(cand: Candidate, urls: set[str]) -> None:
    """Attach social profiles that the candidate's OWN page links to.

    If a page links to several different profiles on the same platform (e.g. a web agency's
    and the client's Instagram), that platform is ambiguous and skipped.
    """
    by_platform: dict[str, dict[str, ProfileRef]] = defaultdict(dict)
    for u in urls:
        ref = classify_url(u)
        if ref and ref.platform != "Google" and ref.url != cand.url:
            by_platform[ref.platform][ref.url] = ref
    for platform, refs in by_platform.items():
        if len(refs) == 1:
            ref = next(iter(refs.values()))
            cand.linked_profiles[ref.url] = ref


def merge_same_url(cands: list[Candidate]) -> list[Candidate]:
    """Collapse candidates that point at the same canonical URL (found by several queries)."""
    merged: dict[str, Candidate] = {}
    for c in cands:
        if c.url not in merged:
            merged[c.url] = c
            continue
        m = merged[c.url]
        if c.snippet and c.snippet not in m.snippet:
            m.snippet = f"{m.snippet} · {c.snippet}".strip(" ·")[:1200]
        m.location_text = m.location_text or c.location_text
        m.name_hint = m.name_hint or c.name_hint
        m.emails |= c.emails
        m.phones |= c.phones
        m.whatsapp |= c.whatsapp
        m.sources |= c.sources
        m.linked_profiles.update(c.linked_profiles)
        if m.from_post and not c.from_post:  # prefer the real profile result's title/name
            m.title, m.name_hint, m.from_post = c.title, c.name_hint or m.name_hint, False
    return list(merged.values())


# ---------------------------------------------------------------------------
# Owned-website enrichment (homepage + one contact page, robots.txt respected)
# ---------------------------------------------------------------------------


class WebsiteEnricher:
    def __init__(self, client: httpx.AsyncClient, timeout: float, concurrency: int = 5) -> None:
        self.client = client
        self.timeout = timeout
        self.sem = asyncio.Semaphore(concurrency)
        self._robots: TTLCache[str, RobotFileParser | None] = TTLCache(maxsize=2000, ttl=3600)

    async def enrich(self, cand: Candidate, region: str | None) -> None:
        try:
            await asyncio.wait_for(self._enrich(cand, region), timeout=self.timeout * 1.5)
        except Exception as exc:  # noqa: BLE001 - enrichment is best-effort
            log.info("website enrichment skipped for %s: %s", cand.url, type(exc).__name__)

    async def _enrich(self, cand: Candidate, region: str | None) -> None:
        before = {"emails": set(cand.emails), "phones": set(cand.phones), "whatsapp": set(cand.whatsapp)}
        got = await self._fetch(cand.url)
        if not got:
            return
        html, final_url = got
        if not _same_site(cand.url, final_url):
            # Redirected to someone else's site (parking page, directory, parent brand): what it
            # publishes is not this prospect's contact data.
            log.info("skipping %s: redirected off-site to %s", cand.url, urlsplit(final_url).netloc)
            return
        contact_url, links = self._parse_into(cand, html, final_url, region)
        if contact_url:
            got2 = await self._fetch(contact_url)
            if got2 and _same_site(cand.url, got2[1]):
                _, more_links = self._parse_into(cand, got2[0], got2[1], region)
                links |= more_links
        # One ambiguity check across BOTH pages: two different Instagram links anywhere -> none attached.
        add_linked_profiles(cand, links)
        # A site publishing many numbers/addresses (multi-outlet hotel, directory, group page) makes it
        # unclear which belong to this prospect: drop that contact type rather than mis-associate.
        for attr, old in before.items():
            new = getattr(cand, attr) - old
            if len(new) > MAX_CONTACTS_PER_TYPE:
                log.info("ambiguous %s on %s (%d found) - not attached", attr, cand.url, len(new))
                setattr(cand, attr, old)

    def _parse_into(
        self, cand: Candidate, html: str, base_url: str, region: str | None
    ) -> tuple[str | None, set[str]]:
        """Add contacts found on the page to cand; return (same-site contact page URL, outbound links)."""
        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style", "noscript", "template"]):
            tag.decompose()
        hrefs: set[str] = set()
        contact_url = None
        base_host = urlsplit(base_url).netloc.lower()
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            low = href.lower()
            if low.startswith("mailto:"):
                for addr in unquote(href[7:].split("?")[0]).split(","):
                    addr = addr.strip().lower()
                    if is_valid_email(addr):
                        cand.emails.add(addr)
            elif low.startswith("tel:"):
                if p := normalize_phone(href[4:], region):
                    cand.phones.add(p)
            elif "wa.me/" in low or "whatsapp.com/send" in low:
                if w := normalize_whatsapp(href):
                    cand.whatsapp.add(w)
            elif low.startswith(("http://", "https://", "/")):
                absolute = urljoin(base_url, href)
                hrefs.add(absolute)
                text = (a.get_text(" ", strip=True) or "").lower()
                if contact_url is None and urlsplit(absolute).netloc.lower() == base_host and (
                    "contact" in low or "contact" in text
                ):
                    contact_url = absolute
        visible = soup.get_text(" ", strip=True)[:200_000]
        cand.emails |= extract_emails(visible)
        cand.whatsapp |= extract_whatsapp(visible)
        if not cand.snippet:
            desc = soup.find("meta", attrs={"name": "description"})
            if desc and desc.get("content"):
                cand.snippet = desc["content"][:300]
        if contact_url and contact_url.rstrip("/") == base_url.rstrip("/"):
            contact_url = None
        return contact_url, hrefs | extract_urls(visible)

    async def _allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._robots:
            rp: RobotFileParser | None = RobotFileParser()
            got = await safe_get(self.client, f"{origin}/robots.txt", timeout=self.timeout,
                                 headers={"User-Agent": USER_AGENT}, max_bytes=200_000)
            if got and got[0].status_code == 200:
                rp.parse(got[1].splitlines())
            elif got and got[0].status_code in (401, 403):
                rp.disallow_all = True  # robots convention: access-restricted robots.txt = disallow all
            else:
                rp = None  # no robots.txt (or unreachable) -> allowed
            self._robots[origin] = rp
        rp = self._robots[origin]
        return rp is None or rp.can_fetch(USER_AGENT, url)

    async def _fetch(self, url: str) -> tuple[str, str] | None:
        """Return (html, final URL after redirects) or None."""
        if url in page_cache:
            return page_cache[url]
        async with self.sem:
            try:
                await assert_public_url(url)  # SSRF guard before robots.txt is even requested
            except UnsafeURLError as exc:
                log.info("blocked fetch of %s: %s", urlsplit(url).netloc, exc)
                return None
            if not await self._allowed(url):
                log.info("robots.txt disallows %s", url)
                return None
            got = await safe_get(self.client, url, timeout=self.timeout, max_bytes=MAX_PAGE_BYTES,
                                 headers={"User-Agent": USER_AGENT, "Accept": "text/html"})
        if not got:
            return None
        resp, html = got
        if resp.status_code != 200 or "html" not in resp.headers.get("content-type", ""):
            return None
        page_cache[url] = (html, str(resp.url))
        return page_cache[url]
