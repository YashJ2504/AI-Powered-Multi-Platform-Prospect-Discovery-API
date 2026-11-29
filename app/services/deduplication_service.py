"""Duplicate detection & cross-platform consolidation (entity resolution) via union-find.

Merging requires a STRONG identity signal. Similar names (even in the same city) never merge on
their own, so two different "John Smith"s stay two prospects.
"""

from __future__ import annotations

import logging
from itertools import combinations
from urllib.parse import urlsplit

from rapidfuzz import fuzz

from app.schemas import Candidate
from app.utils.normalizers import normalize_handle, normalize_name

log = logging.getLogger(__name__)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a: int, b: int) -> None:
        self.parent[self.find(a)] = self.find(b)


def _site_key(url: str) -> str:
    """Host (minus www.) + path. Never the registrable domain: linktr.ee/a and linktr.ee/b, or
    a.wordpress.com and b.wordpress.com, belong to different people."""
    parts = urlsplit(url)
    host = parts.netloc.lower().removeprefix("www.")
    return host + parts.path.rstrip("/").lower()


def merge_reason(a: Candidate, b: Candidate) -> str | None:
    """Return why two candidates are the same entity, or None."""
    # 1. One profile/website links to the other (published by the owner).
    if b.url in a.linked_profiles or a.url in b.linked_profiles:
        return "cross-link"
    # 2. Both link to the same external profile.
    if set(a.linked_profiles) & set(b.linked_profiles):
        return "shared linked profile"
    # 3. Same published contact detail.
    if a.emails & b.emails:
        return "shared email"
    if a.phones & b.phones or a.whatsapp & b.whatsapp:
        return "shared phone/WhatsApp"
    # 4. Same owned website (same host + path, not merely the same registrable domain).
    if a.kind == b.kind == "website" and _site_key(a.url) == _site_key(b.url):
        return "same website"

    if a.platform == b.platform:
        return None  # two different profiles on one platform are different accounts
    name_a, name_b = normalize_name(a.name), normalize_name(b.name)
    h_a, h_b = normalize_handle(a.handle), normalize_handle(b.handle)
    # 5. Identical handle across platforms + similar name.
    if len(h_a) >= 4 and h_a == h_b and fuzz.token_sort_ratio(name_a, name_b) >= 85:
        return "same handle + similar name"
    # 6. Same full name (2+ tokens) + near-identical handles.
    if name_a and name_a == name_b and len(name_a.split()) >= 2 and len(h_a) >= 4 and fuzz.ratio(h_a, h_b) >= 80:
        return "same name + similar handle"
    return None


def consolidate(cands: list[Candidate]) -> list[list[Candidate]]:
    uf = _UnionFind(len(cands))
    for i, j in combinations(range(len(cands)), 2):
        if reason := merge_reason(cands[i], cands[j]):
            log.info("merge %s <-> %s (%s)", cands[i].url, cands[j].url, reason)
            uf.union(i, j)
    groups: dict[int, list[Candidate]] = {}
    for i, c in enumerate(cands):
        groups.setdefault(uf.find(i), []).append(c)
    return list(groups.values())
