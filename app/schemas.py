"""Public API schemas (request/response) and internal pipeline models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Public API contract
# ---------------------------------------------------------------------------

PlatformName = Literal[
    "Google", "LinkedIn", "X", "YouTube", "Instagram", "WhatsApp", "Facebook", "Email", "Threads", "Phone"
]


class ProspectRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=300, examples=["Football lovers in Washington DC in USA"])

    @field_validator("query", mode="before")
    @classmethod
    def _strip(cls, v: object) -> object:
        return " ".join(v.split()) if isinstance(v, str) else v


class SocialLink(BaseModel):
    platform: PlatformName
    link: str = Field(..., min_length=5)


class Prospect(BaseModel):
    name: str = Field(..., min_length=1)
    location: str | None = None
    social_link: list[SocialLink] = Field(..., min_length=1)


class ProspectResponse(BaseModel):
    success: bool = True
    query: str
    total_prospects: int
    prospects: list[Prospect]

    @model_validator(mode="after")
    def _count_matches(self) -> "ProspectResponse":
        if self.total_prospects != len(self.prospects):
            raise ValueError("total_prospects must equal len(prospects)")
        return self


class ErrorResponse(BaseModel):
    success: bool = False
    query: str | None = None
    total_prospects: int = 0
    prospects: list[Prospect] = Field(default_factory=list)
    error: str


# ---------------------------------------------------------------------------
# LLM structured-output models (no defaults: OpenAI strict JSON schema)
# ---------------------------------------------------------------------------


class Location(BaseModel):
    city: str | None = Field(description="City, e.g. 'Washington DC'. null if not given")
    state: str | None = Field(description="State/province/region, inferred from the city when unambiguous")
    country: str | None = Field(description="Country as the user wrote it or its common short form, e.g. 'USA'")
    country_code: str | None = Field(description="ISO 3166-1 alpha-2 code, lowercase, e.g. 'us'")


class QueryIntent(BaseModel):
    is_valid_prospect_query: bool
    rejection_reason: str | None
    interest: str | None = Field(description="Core interest/industry/profession, e.g. 'Football'")
    audience: str = Field(description="Audience phrase, e.g. 'Football lovers'")
    target_type: Literal["individual", "business"]
    location: Location
    location_aliases: list[str] = Field(description="1-3 spellings of the place used in profiles")
    keywords: list[str] = Field(description="3-6 search keywords for the interest/industry")
    role_terms: list[str] = Field(description="Job/role words for business audiences, else empty")


class CandidateJudgement(BaseModel):
    id: str
    entity_type: Literal["individual", "business", "irrelevant"]
    name: str | None
    interest_match: bool
    location_match: bool
    audience_match: bool
    score: int
    evidence: str


class RelevanceBatch(BaseModel):
    judgements: list[CandidateJudgement]


# ---------------------------------------------------------------------------
# Internal pipeline models
# ---------------------------------------------------------------------------


@dataclass
class ProfileRef:
    """A canonical, validated public profile URL."""

    platform: str  # one of PlatformName (or "Google" for an owned website)
    url: str
    handle: str | None = None
    kind: Literal["profile", "company", "channel", "website"] = "profile"


@dataclass
class Candidate:
    id: str
    platform: str
    url: str
    kind: str
    handle: str | None
    title: str
    snippet: str
    name_hint: str | None = None
    location_text: str | None = None
    emails: set[str] = field(default_factory=set)
    phones: set[str] = field(default_factory=set)
    whatsapp: set[str] = field(default_factory=set)
    linked_profiles: dict[str, ProfileRef] = field(default_factory=dict)  # url -> ref (verified from own page)
    sources: set[str] = field(default_factory=set)  # search queries / API calls that found it
    from_post: bool = False  # discovered through one of the author's public posts
    # filled by relevance
    judgement: CandidateJudgement | None = None
    name: str | None = None

    @property
    def text(self) -> str:
        return " ".join(filter(None, [self.title, self.snippet, self.location_text]))


@dataclass
class PlatformResult:
    platform: str
    status: Literal["ok", "failed", "not_configured", "timeout"]
    candidates: list[Candidate] = field(default_factory=list)
    error: str | None = None
    elapsed_ms: int = 0
