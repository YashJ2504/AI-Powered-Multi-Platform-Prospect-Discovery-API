"""SSRF protection for outbound fetches of third-party websites.

The crawler fetches URLs that come from search results, i.e. attacker-influenced input. Before every
request (including each redirect hop) we require: http(s) scheme, default port, a hostname (not a raw
private IP), and DNS resolving ONLY to public, globally routable addresses. Bodies are size-capped.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import socket
from urllib.parse import urljoin, urlsplit

import httpx

log = logging.getLogger(__name__)

MAX_REDIRECTS = 3
ALLOWED_PORTS = {None, 80, 443}


class UnsafeURLError(ValueError):
    pass


def _is_ip_literal(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    return True


def _is_public_ip(ip: str) -> bool:
    addr = ipaddress.ip_address(ip.split("%", 1)[0])
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
        addr = addr.ipv4_mapped
    return addr.is_global and not addr.is_multicast


async def resolve_host(host: str, port: int) -> set[str]:
    infos = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return {info[4][0] for info in infos}


async def assert_public_url(url: str) -> None:
    """Raise UnsafeURLError unless the URL points to a public internet host."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise UnsafeURLError(f"scheme not allowed: {parts.scheme!r}")
    if parts.username or parts.password:
        raise UnsafeURLError("credentials in URL not allowed")
    try:
        port = parts.port
    except ValueError as exc:
        raise UnsafeURLError("invalid port") from exc
    if port not in ALLOWED_PORTS:
        raise UnsafeURLError(f"port not allowed: {port}")
    host = (parts.hostname or "").rstrip(".").lower()
    if not host or host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        raise UnsafeURLError("internal hostname")
    if _is_ip_literal(host):
        raise UnsafeURLError("raw IP addresses are not crawled")
    try:
        ips = await resolve_host(host, port or 443)
    except socket.gaierror as exc:
        raise UnsafeURLError("DNS resolution failed") from exc
    if not ips or not all(_is_public_ip(ip) for ip in ips):
        raise UnsafeURLError(f"{host} resolves to a non-public address")


def _peer_ip(resp: httpx.Response) -> str | None:
    """IP of the server the response came from (None when the transport doesn't expose it)."""
    stream = resp.extensions.get("network_stream")
    if stream is None:
        return None
    try:
        addr = stream.get_extra_info("server_addr")
    except Exception:  # noqa: BLE001 - transport-specific
        return None
    return addr[0] if addr else None


async def safe_get(
    client: httpx.AsyncClient, url: str, *, timeout: float, headers: dict, max_bytes: int
) -> tuple[httpx.Response, str] | None:
    """GET with SSRF checks on every hop, manual redirects and a body size cap.

    Returns (response, text) or None if the URL is unsafe/unreachable.
    """
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        try:
            await assert_public_url(current)
        except UnsafeURLError as exc:
            log.info("blocked fetch of %s: %s", urlsplit(current).netloc, exc)
            return None
        try:
            async with client.stream("GET", current, timeout=timeout, headers=headers,
                                     follow_redirects=False) as resp:
                # DNS-rebinding guard: the pre-check resolved the name, but the connection resolved it
                # again. Verify the address we ACTUALLY connected to before using anything it sent.
                peer = _peer_ip(resp)
                if peer is not None and not _is_public_ip(peer):
                    log.warning("blocked response from non-public peer for %s", urlsplit(current).netloc)
                    return None
                if resp.is_redirect:
                    location = resp.headers.get("location")
                    if not location:
                        return None
                    current = urljoin(current, location)
                    continue
                body = bytearray()
                async for chunk in resp.aiter_bytes():
                    body.extend(chunk)
                    if len(body) >= max_bytes:
                        break
                encoding = resp.encoding or "utf-8"
                return resp, bytes(body[:max_bytes]).decode(encoding, errors="replace")
        except httpx.HTTPError:
            return None
    log.info("too many redirects for %s", urlsplit(url).netloc)
    return None
