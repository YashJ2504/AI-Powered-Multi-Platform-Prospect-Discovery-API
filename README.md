# AI Prospect Discovery API

A FastAPI service that turns a natural-language query such as **"Football lovers in Washington DC in USA"** into a list of **real, publicly discoverable prospects**. Each prospect comes with verified public profile links (LinkedIn, X, YouTube, Instagram, Facebook, Threads, own website) and publicly published contact details (email, phone, WhatsApp). Profiles that belong to the same person or business are merged into one record.

> **Core rule:** nothing in a response is generated. Every name, URL, email, phone number and WhatsApp link is copied from a public source: a search result, an official API response, or the prospect's own website. The LLM interprets and classifies; it never writes data into the output.

---

## Contents
1. [Quick start](#1-quick-start)
2. [API](#2-api)
3. [How it works](#3-how-it-works)
4. [Platform support matrix](#4-platform-support-matrix)
5. [Duplicate detection & consolidation](#5-duplicate-detection--consolidation)
6. [Contact validation](#6-contact-validation)
7. [Relevance & anti-hallucination](#7-relevance--anti-hallucination)
8. [Test-query results](#8-test-query-results)
9. [LLM research: cost, speed, accuracy](#9-llm-research-cost-speed-accuracy)
10. [Error handling, rate limits, caching](#10-error-handling-rate-limits-caching)
11. [Deployment](#11-deployment)
12. [Project structure & extending](#12-project-structure--extending)
13. [Known limitations](#13-known-limitations)

---

## 1. Quick start

### Keys

| Variable | Required | Where to get it |
|---|---|---|
| `OPENAI_API_KEY` | yes | platform.openai.com → API keys |
| `SERPER_API_KEY` | yes | [serper.dev](https://serper.dev) (Google Search API, free starter credits) |
| `YOUTUBE_API_KEY` | optional | Google Cloud console → enable *YouTube Data API v3* → API key. Without it (or when its quota runs out), YouTube falls back to search-based discovery. |

```bash
cp .env.example .env          # then fill in the keys; .env is git-ignored
```

### Run locally (Python 3.11+)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --port 4000
```

Open **http://localhost:4000/docs** for Swagger UI.

### Run with Docker

```bash
docker compose up --build
# or
docker build -t ai-prospect-discovery .
docker run --env-file .env -p 4000:4000 ai-prospect-discovery
```

### Tests

```bash
pytest -q                                  # 79 offline tests (no network; LLM/search/DNS are faked)
python -m scripts.run_test_queries         # live run of the 5 required queries -> samples/
python -m scripts.benchmark_llm            # live LLM benchmark -> samples/llm_benchmark.json
```

---

## 2. API

### `POST /prospect-discovery`

```bash
curl -X POST http://localhost:4000/prospect-discovery \
  -H "Content-Type: application/json" \
  -d '{"query": "Restaurant owners in Dubai UAE"}'
```

**200 response** (exactly the required shape: `location` is omitted when there is no evidence for it):

```json
{
  "success": true,
  "query": "Restaurant owners in Dubai UAE",
  "total_prospects": 1,
  "prospects": [
    {
      "name": "<name exactly as published>",
      "location": "Dubai, UAE",
      "social_link": [
        { "platform": "LinkedIn",  "link": "https://www.linkedin.com/in/<handle>" },
        { "platform": "Google",    "link": "https://<their-own-website>" },
        { "platform": "Instagram", "link": "https://www.instagram.com/<handle>" },
        { "platform": "Email",     "link": "mailto:<published address>" },
        { "platform": "Phone",     "link": "tel:+9715XXXXXXXX" },
        { "platform": "WhatsApp",  "link": "https://wa.me/9715XXXXXXXX" }
      ]
    }
  ]
}
```

Real responses for all five test queries are in [`samples/`](samples/).

**Platform values:** `Google` (the prospect's own website, found through Google), `LinkedIn`, `X`, `YouTube`, `Instagram`, `Facebook`, `Threads`, `Email` (`mailto:`), `WhatsApp` (`https://wa.me/<digits>`), and **`Phone`** (`tel:+E164`).
*Design decision:* the brief requires phone numbers inside `social_link` but defines no platform name for them. A plain phone number is labelled `Phone` rather than turned into a WhatsApp link, because a WhatsApp link the prospect never published would be fabricated contact data.

**Error responses** keep the same shape with `success: false`, an empty `prospects` list, and an `error` message:

| Status | When |
|---|---|
| 422 | Missing or invalid body, invalid JSON, query shorter than 3 or longer than 300 characters |
| 400 | The LLM judges the text is not a prospect query (e.g. *"what is the capital of France"*), or the query targets sensitive traits |
| 429 | Per-IP rate limit exceeded (protects the paid API keys on a public deployment) |
| 503 | The LLM is unavailable, or every discovery platform failed (the message is generic: internal error details are only logged) |
| 504 | The whole request exceeded `REQUEST_TIMEOUT_SECONDS` (default 90 s) |

A partial platform failure is **not** an error: the response contains whatever the other platforms found.

`GET /health` → `{"status":"ok"}` · `GET /docs` → Swagger UI.

---

## 3. How it works

```text
POST /prospect-discovery {"query": "..."}
        │
        ▼
[1] Query understanding ── 1 LLM call (OpenAI Structured Outputs → Pydantic QueryIntent), cached
        │   interest · audience · target_type · city/state/country/ISO code · location aliases · keywords · role terms
        ▼
[2] Search-query generation ── deterministic templates built from the intent (nothing hard-coded per query)
        ▼
[3] Multi-platform discovery ── 9 independent adapters run concurrently, each with its own timeout
        ├─ Google     owned websites (directories/news/marketplaces filtered out)
        ├─ LinkedIn   site:linkedin.com/in | /company
        ├─ X          site:x.com OR site:twitter.com
        ├─ YouTube    YouTube Data API v3 (channels) → fallback site:youtube.com/@
        ├─ Instagram  site:instagram.com
        ├─ Facebook   site:facebook.com
        ├─ Threads    site:threads.net OR site:threads.com
        ├─ Email      pages/bios where an address is published
        └─ WhatsApp   published wa.me / api.whatsapp.com links
        ▼
[4] Extraction & validation ── URL canonicalisation, profile-URL patterns, post→author mapping,
        │                       email/phone/WhatsApp validation (deterministic, no LLM)
        ▼
[5] Relevance ── deterministic pre-filter → ONE batched LLM call → evidence/name verified against source text
        ▼
[6] Website enrichment ── homepage + one contact page of accepted owned websites (robots.txt respected):
        │                  mailto:/tel:/wa.me links, visible emails, links to the owner's social profiles
        ▼
[7] Consolidation ── union-find over strong identity signals (cross-links, shared contacts, same handle + name)
        ▼
[8] Pydantic-validated JSON response (sorted by relevance, capped at MAX_PROSPECTS)
```

**Why search for most platforms?** LinkedIn, Instagram, Facebook and Threads have no public people-search API, and X's free API tier has no user search. The authorised way to find their *public* profiles is through what Google has indexed, so the [Serper](https://serper.dev) Google Search API is used with `site:` queries. **Social-network pages are never fetched or scraped directly**, and no login wall is bypassed. The only pages fetched are the prospects' own public websites, with `robots.txt` honoured.

**Posts → authors.** Google often indexes an account's *posts* rather than its profile page. If the author is identifiable from the platform's own URL (`x.com/<handle>/status/…`, `instagram.com/<handle>/reel/…`, `threads.com/@<handle>/post/…`) or its result title or snippet (`Name (@handle)`, `"1,204 likes - handle on …"`), the candidate becomes the **author's profile**, and the post text serves as evidence of interest and location. A name mentioned *inside* a post is never used as the author's name.

---

## 4. Platform support matrix

| Platform | Method | Status | Limitations |
|---|---|---|---|
| Google | Serper Google Search API | ✅ | Finds owned websites. Directories, news, marketplaces and review sites are excluded by a domain blocklist, and the domain must resemble the prospect's name. |
| LinkedIn | Serper `site:linkedin.com/in` / `/company` | ✅ | Indexed public profiles only. Profile pages are never fetched. The location comes from Google's result subtitle when present. |
| X | Serper `site:x.com OR site:twitter.com` | ✅ | The free X API tier has no user search. Post URLs are mapped to their author. |
| YouTube | **YouTube Data API v3** (official) → fallback Serper `site:youtube.com/@` | ✅ | `search.list` costs 100 quota units out of a 10,000/day default, about 100 requests a day. On a 403 quota error the adapter falls back to search automatically. |
| Instagram | Serper `site:instagram.com` | ✅ | No public search API. The author comes from the URL or title/snippet. Bios often carry published emails and wa.me links. |
| Facebook | Serper `site:facebook.com` | ✅ | The Graph API has no people search. Groups, events, posts and share links are rejected. |
| Threads | Serper `site:threads.net OR site:threads.com` | ✅ | The Threads API has no profile search. Both domains are canonicalised to `threads.com`. |
| WhatsApp | Search for published `wa.me` / `api.whatsapp.com/send` links + own-website crawl | ✅ (only when published) | A WhatsApp link is **never** built from a phone number. Group invite links are ignored. |
| Email | Search for published addresses in bios/pages + own-website crawl (`mailto:` and visible text) | ✅ (only when published) | Syntax-validated only. No SMTP probing and no pattern guessing (`first.last@…`). |
| Phone | From snippets and own websites (`tel:` links) | ✅ (only when published) | Validated with Google's `libphonenumber` for the query's country, then output in E.164 format. |

---

## 5. Duplicate detection & consolidation

`app/services/deduplication_service.py` runs union-find over the relevant candidates. Two candidates merge only on a **strong identity signal**:

1. **Cross-link:** one profile or website links to the other. For example, a restaurant's own website links to its Instagram, or a YouTube description links to the creator's X account.
2. **Shared linked profile:** both link to the same external profile.
3. **Shared published contact:** the same email, phone number or WhatsApp link.
4. **Same owned website domain.**
5. **Same handle on two platforms *and* similar name** (`token_sort_ratio ≥ 85`).
6. **Identical full name of at least two tokens *and* near-identical handles** (`ratio ≥ 80`).

**Never merged:** two different accounts on the same platform; and people who share a name and city with no other signal. Both cases have unit tests (`tests/test_deduplication.py`), including the "two John Smiths in DC" case. When a website links to *several* profiles on the same platform (e.g. its web agency's Instagram and its own), that platform is ambiguous and none of those links is attached.

Identical canonical URLs found by several queries are collapsed before relevance scoring, and their snippets are combined so the LLM sees all the evidence.

---

## 6. Contact validation

All in `app/utils/validators.py`, all deterministic:

* **Email:** regex extraction, then `email-validator` syntax check. Rejected: image-file artefacts (`logo@2x.png`), placeholder domains (`example.com`), tracking domains (`sentry`, `wixpress`) and role addresses (`noreply@`, `postmaster@`).
* **Phone:** `phonenumbers.PhoneNumberMatcher` with `Leniency.VALID` and the query's country as the default region. This rejects dates, order numbers and IDs. Output is E.164.
* **WhatsApp:** only published `wa.me/<digits>` or `api.whatsapp.com/send?phone=` links whose number is valid. Normalised to `https://wa.me/<digits>`.
* **Association:** a contact is attached only to the candidate whose own result snippet, bio or website it was published on.

---

## 7. Relevance & anti-hallucination

1. **Deterministic pre-filter.** The candidate's text must mention the location or the interest, industry or role.
2. **One batched LLM call** (up to 40 candidates per batch; batches run in parallel). For each candidate the model returns `entity_type` (individual / business / irrelevant), `interest_match`, `location_match`, `audience_match`, a 0–100 `score`, a verbatim `evidence` quote, and the name as written.
3. **Post-checks in code (the model's answer is not trusted blindly):**
   * the `evidence` quote must actually appear in the source text (fuzzy ≥ 90). Otherwise the candidate is dropped.
   * the name must come from the source: the result title for profiles, or `Name (@handle)` for posts. Otherwise the public `@handle` is used. A name the LLM invents is discarded.
   * `score ≥ 50`, plus an interest or audience match. A name alone never qualifies.
   * an *individual* query ("football lovers") drops brands and institutions such as official team pages. A *business* query ("restaurant owners") keeps both owners and businesses.
   * an owned website must have a domain resembling the prospect's name. This rejects listing and directory pages.
4. `location` in the output is the profile's own published location (e.g. LinkedIn's "Brooklyn, New York, United States") when available, else the query location, and only when the model found location evidence. Otherwise it is omitted.

---

## 8. Test-query results

All five required queries were run **live** with `python -m scripts.run_test_queries` on 2026-11-30, using the final configuration (gpt-5.4-mini, effort `none`). Every response and its full run log is in [`samples/`](samples/), and per-query metrics are in [`samples/summary.json`](samples/summary.json).

| # | Query | Prospects | Links | Multi-platform prospects | Candidates → pre-filter → relevant | Total time | LLM tokens (in/out) |
|---|---|---|---|---|---|---|---|
| 1 | Football lovers in Washington DC in USA | 12 | 13 | 1 | 46 → 46 → 12 | 20.2 s | 5,730 / 2,680 |
| 2 | Digital marketing agency owners in New York USA | 25 (cap) | 57 | 5 | 82 → 78 → 49 | 28.6 s | 7,776 / 4,305 |
| 3 | Startup founders in London UK | 25 (cap) | 37 | 9 | 48 → 47 → 29 | 26.9 s | 6,053 / 2,637 |
| 4 | Cricket lovers in Ahmedabad India | 2 | 2 | 0 | 12 → 12 → 2 | 14.5 s | 2,307 / 745 |
| 5 | Restaurant owners in Dubai UAE | 19 | 24 | 4 | 29 → 29 → 19 | 36.2 s | 3,889 / 1,733 |

Raw candidates found per platform (before relevance filtering):

| Query | Google | LinkedIn | X | YouTube | Instagram | WhatsApp | Facebook | Email | Threads |
|---|---|---|---|---|---|---|---|---|---|
| Football lovers | 7 | 9 | 9 | 4 | 1 | 0 | 8 | 3 | 8 |
| Digital marketing agency owners | 10 | 20 | 18 | 9 | 5 | 1 | 13 | 2 | 7 |
| Startup founders | 7 | 8 | 2 | 2 | 6 | 0 | 12 | 6 | 8 |
| Cricket lovers | 4 | 3 | 1 | 1 | 1 | 0 | 1 | 0 | 1 |
| Restaurant owners | 1 | 2 | 2 | 6 | 8 | 0 | 9 | 0 | 2 |

**Consolidation examples from these runs** (see the sample files for full links). One New York agency was returned as a single prospect with **LinkedIn, website, X, YouTube, Instagram, Facebook, Threads, email and phone**, merged because its own website links to each profile. Another merged LinkedIn, website, YouTube, Instagram, Facebook, email, phone and a published WhatsApp link. A London founders' network merged LinkedIn, website, YouTube, Instagram and Facebook. Individual creators were merged with the email address published in their Instagram bio.

**Observations**
* Business and professional audiences (queries 2, 3, 5) produce the richest records, because businesses publish their websites, cross-link their accounts and list contact details.
* Hobbyist audiences (queries 1, 4) mostly produce single-platform individuals. "Cricket lovers in Ahmedabad" is the thinnest: few indexed public profiles state both the interest and the city. The service returns what it can verify rather than padding the list.
* Search results change between runs, so prospect counts vary by roughly ±30% from run to run.
* Failure isolation in practice: during development, Serper rate limits (HTTP 429) and the YouTube API quota (HTTP 403) each knocked out single platforms, and the request still succeeded with the remaining ones (visible in the logs).

**Screenshots:** [`docs/screenshots/swagger-request.jpg`](docs/screenshots/swagger-request.jpg) · [`docs/screenshots/swagger-response.jpg`](docs/screenshots/swagger-response.jpg) (live Swagger call, HTTP 200).

---

## 9. LLM research: cost, speed, accuracy

The pipeline makes **two LLM calls per uncached request**:

| Stage | Input tokens | Output tokens | Calls |
|---|---|---|---|
| Query understanding (cached per query) | ~780 | ~100 | 1 |
| Relevance (batched, ~70 input + ~50 output tokens per candidate, plus ~300 of prompt) | ~2,000–5,000 | ~1,000–2,500 | 1–2 batches |
| **Measured average, 5 test queries** | **~5,150** | **~2,420** | **2–3** |

Everything else (URL validation, contact validation, deduplication, website parsing) is deterministic code with no LLM cost.

### A. Provider comparison

Prices are the providers' **official** standard rates in USD per 1M tokens, checked on **2026-11-29**:
[OpenAI](https://developers.openai.com/api/docs/pricing) · [Google Gemini](https://aistudio.google.com/docs/pricing) · [Anthropic](https://platform.claude.com/docs/en/about-claude/pricing).
Cost per request uses the **measured average of 5,150 input + 2,420 output** tokens (§8).

| Provider | Model | Input $/1M | Output $/1M | ≈ Cost / request | Speed | Accuracy (this task) | Structured JSON | Suitability |
|---|---|---|---|---|---|---|---|---|
| OpenAI | **gpt-5.4-mini** (effort `none`) | 0.75 | 4.50 | **$0.0148** | **measured:** intent p50 2.4 s, relevance (10 items) p50 4.2 s | **measured:** intent 10/10, relevance 18/20 | Strict JSON-schema Structured Outputs (Pydantic) | ✅ **Primary**: best measured accuracy and fastest |
| OpenAI | gpt-5.4-mini (effort `low`) | 0.75 | 4.50 | $0.0148+ | measured: 2.9 s / 6.3 s | measured: 9/10, 17/20 | same | Reasoning adds latency and output tokens without gaining accuracy here |
| OpenAI | **gpt-4o-mini** | 0.15 | 0.60 | **$0.0022** | measured: 2.6 s / 7.7 s | measured: 10/10, 16/20 | same | ✅ **Fallback / budget mode**: ~6.6× cheaper, slightly weaker relevance |
| OpenAI | gpt-5-nano (effort `minimal`) | 0.05 | 0.40 | $0.0012 | measured: 2.7 s / 4.0 s | measured: 7/10, 15/20 | same | Cheapest; too many intent errors (wrong `target_type`) |
| OpenAI | gpt-5.4-nano (effort `low`) | 0.20 | 1.25 | $0.0041 | measured: 2.7 s / 6.8 s | measured: 4/10, 18/20 | same | Good classifier, weak query parser |
| OpenAI | gpt-5-mini (effort `minimal`) | 0.25 | 2.00 | $0.0061 | measured: 3.5 s / 7.4 s | measured: 9/10, 16/20 | same | Dominated by gpt-5.4-mini on speed and accuracy |
| OpenAI | gpt-4.1-mini | 0.40 | 1.60 | $0.0059 | measured: 2.5 s / 7.1 s | measured: 7/10, 16/20 | same | Dominated by gpt-4o-mini |
| Anthropic | Claude Haiku 5.5 | 0.10 | 0.50 | $0.0017 | *estimated (not measured; no key)* | *estimated* | Structured outputs / tool-use JSON schema | Strong price; worth benchmarking as an alternative |
| Google | gemini-3.5-flash-lite | 0.30 | 2.50 | $0.0076 | *estimated* | *estimated* | `response_schema` JSON mode | Mid-price; output includes thinking tokens |
| Google | gemini-3.8-flash | 0.75 (→1.50 from 2027-01-01) | 3.75 (→7.50) | $0.0129 | *estimated* | *estimated* | `response_schema` JSON mode | Price doubles in January 2027 |

**How "accuracy" was measured** (`scripts/benchmark_llm.py`, 2 runs per model, results in [`samples/llm_benchmark.json`](samples/llm_benchmark.json)):
* *Intent*: the 5 required queries. A parse counts as correct only if `target_type`, the ISO country code and the city are all right.
* *Relevance*: 10 hand-labelled candidates for the football query (fans, a news recap, an official team page, an off-topic nurse, a listicle, a fan in another city, and so on).
* These are **small samples**: they separate models that are clearly worse, not ones within a point or two of each other. Only OpenAI models were **measured** (the only key available). Every Anthropic and Gemini figure other than price is **estimated** from documentation and has not been verified here.

### B. Best model selection

| Need | Winner (measured) |
|---|---|
| Natural-language query understanding | gpt-5.4-mini (`none`) and gpt-4o-mini tied at 10/10 |
| Search-query generation | Deterministic templates fed by the intent's keywords and location aliases. Keyword quality tracks intent quality, same ranking. |
| Prospect relevance classification | gpt-5.4-mini (`none`) and gpt-5.4-nano, 18/20 |
| Structured JSON reliability | All OpenAI models: 0 schema failures in 84 calls (strict Structured Outputs) |
| Response speed | gpt-5.4-mini (`none`): fastest relevance stage (4.2 s for 10 items) |
| API cost | gpt-5-nano, then gpt-4o-mini |

### C. Cost optimisation (implemented)

1. **Two calls per request, maximum.** One intent call and one *batched* relevance call; batches run in parallel only above 40 candidates.
2. **Deterministic first.** URL patterns, the domain blocklist, email, phone and WhatsApp validation, deduplication and website parsing involve no LLM. A keyword and location pre-filter removes junk before the LLM sees it.
3. **Compact prompts.** Snippets are truncated to 320 characters and titles to 160. Items are sent as single-line JSON. Short system prompts; no examples in the prompt.
4. **No reasoning tokens.** Reasoning effort `none` cut relevance output tokens by 38% (809 → 501) and latency by a third, with no loss in accuracy.
5. **Caching.** Parsed intents, raw search results, fetched pages and full responses are cached for 1 hour, so a repeated query costs $0.
6. **Fallback chain.** A provider error retries on the cheaper `gpt-4o-mini` instead of failing.
7. **Further options, not needed at this scale:** prompt caching (OpenAI caches repeated system-prompt prefixes automatically, and cached input is 10× cheaper on gpt-5.4-mini); the Batch API (−50%) for offline bulk discovery; `gpt-4o-mini` for both stages when cost matters more than the last ~10% of relevance accuracy.

### D. Final recommendation

| | |
|---|---|
| **Provider** | OpenAI |
| **Model** | `gpt-5.4-mini` with `reasoning.effort = "none"` |
| **Input tokens / request** | ~5,150 measured (≈780 intent + ~4,400 relevance) |
| **Output tokens / request** | ~2,420 measured (≈100 intent + ~2,300 relevance) |
| **LLM cost / request** | ≈ **$0.015** (5,150 × $0.75/1M + 2,420 × $4.50/1M) → ~$15 per 1,000 requests; **$0** for cached repeats |
| **Expected LLM time** | ≈ 2.5 s intent + 4–10 s relevance (measured). The end-to-end request took 14–36 s (average 25 s), dominated by search and relevance (see §8). |
| **Why** | Highest measured accuracy on both stages, fastest relevance stage, and no schema failures. Its 400k context comfortably fits large candidate batches. |
| **Fallback** | `gpt-4o-mini` ($0.0022/request, 10/10 intent, 16/20 relevance). Configured as `OPENAI_FALLBACK_MODEL`. |
| **Balancing approach** | Use the stronger mini model only where judgement matters (relevance), keep everything checkable in deterministic code, cache aggressively, and switch `OPENAI_MODEL=gpt-4o-mini` for a ~6.6× cheaper budget mode. |

Search cost is separate: each uncached request uses ~12–14 Serper searches, plus at most 101 YouTube API quota units.

---

## 10. Error handling, rate limits, caching

* **Per-platform isolation:** each adapter runs under `asyncio.wait_for(PLATFORM_TIMEOUT_SECONDS)`. A failure, timeout or missing key marks only that platform as `failed`, `timeout` or `not_configured` in the logs, and the others still return results.
* **Upstream rate limits:** `request_with_retry` retries 429 and 5xx responses and network errors with exponential backoff (honouring `Retry-After`, at most 3 attempts). A semaphore caps concurrent Serper calls at 10.
* **LLM resilience:** the OpenAI SDK retries, then falls back automatically from `OPENAI_MODEL` to `OPENAI_FALLBACK_MODEL`.
* **Caching (TTL, default 1 h):** parsed intents, raw search/API responses, fetched pages and whole responses. A repeated query costs no API calls. A response is cached only if every platform and relevance batch succeeded, so a rate-limited run is never served to later callers.
* **Inbound rate limit:** `RATE_LIMIT_PER_MINUTE` per client IP (default 10), so a public demo can't burn through the keys. The client IP can't be spoofed: `X-Forwarded-For` is ignored unless `TRUSTED_PROXY_HOPS` is set, and then only the entry appended by our own proxy (counted from the right) is used. The limiter's memory is bounded.
* **Secrets:** keys come only from environment variables. The YouTube key is sent in a header, never in the URL. HTTP client request logging is silenced, and error messages are scrubbed of URLs and `key=` parameters, so credentials can't leak into logs.
* **SSRF protection** (`app/utils/net_safety.py`). The website crawler fetches URLs that come from search results, which is untrusted input. Before **every** request, including each redirect hop (redirects are followed manually, at most 3), the URL must use http(s) on the default port, carry no credentials, be a hostname rather than a raw IP, and resolve **only** to public, globally routable addresses. Loopback, private ranges, link-local and cloud-metadata addresses (`169.254.169.254`), and `localhost` / `.internal` names are all refused. Response bodies are streamed and size-capped (1.5 MB). Tests: `tests/test_security.py`.
* **No secrets in code or repo:** `.env` is git- and docker-ignored, and `.env.example` holds placeholders only. The container runs as a non-root user and hides the server banner.
* **Structured logs** per request: parsed intent, per-platform status, count and latency, candidates before and after each filter, merge reasons, LLM tokens and latency per stage. See `samples/*.log`.

---

## 11. Deployment

The image honours `$PORT` (default 4000) and runs as a non-root user, with a health check on `/health`.

**Render (free tier) — example:**
1. Push this repository to GitHub (public).
2. Render → *New Web Service* → connect the repo → Runtime **Docker**.
3. Add the environment variables `OPENAI_API_KEY`, `SERPER_API_KEY`, `YOUTUBE_API_KEY`, and **`TRUSTED_PROXY_HOPS=1`** (Render's proxy appends the real client IP, so the rate limit counts real clients). Optionally set `RATE_LIMIT_PER_MINUTE`.
4. Deploy. Your URLs: `https://<service>.onrender.com/prospect-discovery` and `https://<service>.onrender.com/docs`.

Railway and Fly.io work the same way, since they build from the `Dockerfile`.

---

## 12. Project structure & extending

```text
app/
├── main.py                  FastAPI app, error handlers, rate limit
├── config.py                Settings (env vars)
├── schemas.py               Public API models + LLM structured-output models + internal models
├── cache.py                 TTL caches
├── services/
│   ├── query_service.py         NL query → QueryIntent (LLM, cached)
│   ├── search_service.py        intent → per-platform search queries (templates)
│   ├── prospect_service.py      pipeline orchestrator
│   ├── profile_extractor.py     search result → Candidate; owned-website enrichment
│   ├── relevance_service.py     pre-filter + batched LLM relevance + verification
│   ├── deduplication_service.py union-find entity resolution
│   └── llm_service.py           OpenAI Structured Outputs wrapper, fallback, token accounting
├── platforms/
│   ├── base.py                  PlatformAdapter / SearchEngineAdapter interfaces
│   ├── registry.py              list of enabled adapters
│   ├── serper_client.py         Serper Google Search client
│   └── google.py linkedin.py x_platform.py youtube.py instagram.py
│       facebook.py threads.py whatsapp.py email_platform.py
└── utils/
    ├── normalizers.py           URL canonicalisation, profile classification, post→author, names
    ├── validators.py            email / phone / WhatsApp validation
    └── http.py                  retry/backoff helper
tests/                       79 offline tests (incl. security + review regressions)
scripts/                     live test-query runner, LLM benchmark
samples/                     real responses + logs for the 5 test queries, benchmark output
```

**Adding a platform** (e.g. TikTok) takes three steps:
1. Add its profile-URL pattern to `classify_url()` in `utils/normalizers.py`.
2. Create `platforms/tiktok.py` with a `SearchEngineAdapter` subclass, or a `PlatformAdapter` that calls an official API.
3. Add one line to `platforms/registry.py`, plus the name to `PlatformName` in `schemas.py`.

---

## 13. Known limitations

* **Coverage depends on what Google has indexed.** Many personal Instagram, Facebook and Threads accounts are private or not indexed. Hobbyist audiences (e.g. "cricket lovers in Ahmedabad") therefore return fewer, mostly single-platform prospects. Professional and business audiences return more, with richer contact data.
* **Merging is conservative by design.** It prefers two records for one person over one record that blends two people. Cross-platform merges happen only where the person or business publishes a link between their accounts, or reuses a contact or handle.
* **A real name is not always published.** When a public account shows no name, the `name` field is the public `@handle`, never a guessed name.
* **YouTube Data API quota.** The default quota allows about 100 searches a day, after which discovery uses the search fallback.
* **Results are a snapshot** of public data at request time. Verified means the link was published by, or on, the prospect's own page or the platform's own result. Accounts are not proven to be active.
