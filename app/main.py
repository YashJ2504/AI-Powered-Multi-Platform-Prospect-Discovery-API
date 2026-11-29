"""FastAPI entry point: POST /prospect-discovery."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.logging_config import configure_logging
from app.schemas import ErrorResponse, ProspectRequest, ProspectResponse
from app.services.prospect_service import DiscoveryUnavailableError, InvalidQueryError, ProspectService

settings = get_settings()
configure_logging(settings.log_level)
log = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    limits = httpx.Limits(max_connections=50, max_keepalive_connections=20)
    async with httpx.AsyncClient(limits=limits, timeout=15) as client:
        app.state.prospect_service = ProspectService(settings, client)
        missing = [k for k in ("openai_api_key", "serper_api_key", "youtube_api_key") if not getattr(settings, k)]
        if missing:
            log.warning("missing configuration: %s", ", ".join(k.upper() for k in missing))
        yield


app = FastAPI(
    title="AI Prospect Discovery API",
    version="1.0.0",
    description="Discovers real, publicly listed prospects across Google, LinkedIn, X, YouTube, Instagram, "
    "Facebook, Threads, plus published email / phone / WhatsApp contacts, from a natural-language query.",
    lifespan=lifespan,
)


def _error(status: int, error: str, query: str | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content=ErrorResponse(query=query, error=error).model_dump())


# --- simple per-IP rate limit (protects paid API keys on a public deployment) ---
_hits: dict[str, deque] = defaultdict(deque)
_MAX_TRACKED_IPS = 10_000


def client_ip(request: Request) -> str:
    """Client IP that callers cannot spoof.

    X-Forwarded-For is client-controlled except for the entries appended by OUR proxies, so with
    TRUSTED_PROXY_HOPS=N we take the N-th entry from the right (the one our outermost proxy added).
    With 0 (default, e.g. direct exposure or local runs) the header is ignored entirely.
    """
    peer = request.client.host if request.client else "unknown"
    hops = settings.trusted_proxy_hops
    if hops <= 0:
        return peer
    forwarded = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",") if p.strip()]
    return forwarded[-hops] if len(forwarded) >= hops else peer


def _rate_limited(ip: str) -> bool:
    now = time.monotonic()
    if len(_hits) > _MAX_TRACKED_IPS:  # bound memory under many distinct clients
        for key in [k for k, q in _hits.items() if not q or now - q[-1] > 60]:
            del _hits[key]
    q = _hits[ip]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= settings.rate_limit_per_minute:
        return True
    q.append(now)
    return False


@app.exception_handler(RequestValidationError)
async def _validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    first = exc.errors()[0] if exc.errors() else {}
    loc = ".".join(str(p) for p in first.get("loc", []) if p != "body")
    return _error(422, f"Invalid request: {loc + ': ' if loc else ''}{first.get('msg', 'invalid body')}")


@app.post(
    "/prospect-discovery",
    response_model=ProspectResponse,
    response_model_exclude_none=True,
    responses={400: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 429: {"model": ErrorResponse},
               503: {"model": ErrorResponse}, 504: {"model": ErrorResponse}},
)
async def prospect_discovery(body: ProspectRequest, request: Request):
    if _rate_limited(client_ip(request)):
        return _error(429, "Rate limit exceeded, try again in a minute", body.query)
    service: ProspectService = request.app.state.prospect_service
    try:
        return await asyncio.wait_for(service.discover(body.query), settings.request_timeout_seconds)
    except asyncio.TimeoutError:
        log.error("discovery exceeded %ss for %r", settings.request_timeout_seconds, body.query)
        return _error(504, "Discovery took too long, please retry", body.query)
    except InvalidQueryError as exc:
        return _error(400, str(exc), body.query)
    except DiscoveryUnavailableError as exc:
        log.error("discovery unavailable: %s", exc)
        return _error(503, str(exc), body.query)
    except Exception:  # noqa: BLE001
        log.exception("unexpected error")
        return _error(500, "Internal error while discovering prospects", body.query)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/")
async def root() -> dict:
    return {"service": "AI Prospect Discovery API", "endpoint": "POST /prospect-discovery", "docs": "/docs"}
