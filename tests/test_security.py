"""Security tests: SSRF protection for the website crawler and unspoofable rate-limit IPs."""

import httpx
import pytest
import respx
from starlette.requests import Request

from app.utils import net_safety
from app.utils.net_safety import UnsafeURLError, assert_public_url, safe_get

PUBLIC_IP = "93.184.216.34"




@pytest.mark.asyncio
@pytest.mark.parametrize("url", [
    "file:///etc/passwd",
    "ftp://example.com/x",
    "http://localhost/admin",
    "http://127.0.0.1/",
    "http://169.254.169.254/latest/meta-data/",   # cloud metadata endpoint
    "http://[::1]/",
    "http://10.0.0.5/",
    "http://example.com:8080/",                    # non-standard port
    "http://user:pass@example.com/",
    "http://db.internal/",
])
async def test_rejects_unsafe_urls(url, fake_dns):
    with pytest.raises(UnsafeURLError):
        await assert_public_url(url)


@pytest.mark.asyncio
async def test_rejects_hostname_resolving_to_private_ip(fake_dns):
    fake_dns["evil.example"] = {"192.168.1.10"}
    with pytest.raises(UnsafeURLError):
        await assert_public_url("https://evil.example/")
    fake_dns["mixed.example"] = {PUBLIC_IP, "127.0.0.1"}  # any private answer is rejected
    with pytest.raises(UnsafeURLError):
        await assert_public_url("https://mixed.example/")


@pytest.mark.asyncio
async def test_accepts_public_host(fake_dns):
    await assert_public_url("https://acmebistro.ae/contact")


@pytest.mark.asyncio
async def test_redirect_to_internal_address_is_blocked(fake_dns):
    fake_dns["internal-redirect.example"] = {"10.1.2.3"}
    with respx.mock:
        respx.get("https://shop.example/").mock(
            return_value=httpx.Response(302, headers={"location": "http://169.254.169.254/latest/meta-data/"}))
        respx.get("https://shop2.example/").mock(
            return_value=httpx.Response(301, headers={"location": "https://internal-redirect.example/"}))
        metadata = respx.get("http://169.254.169.254/latest/meta-data/")
        async with httpx.AsyncClient() as client:
            assert await safe_get(client, "https://shop.example/", timeout=5, headers={}, max_bytes=1000) is None
            assert await safe_get(client, "https://shop2.example/", timeout=5, headers={}, max_bytes=1000) is None
        assert not metadata.called


@pytest.mark.asyncio
async def test_public_redirect_followed_and_body_capped(fake_dns):
    with respx.mock:
        respx.get("https://a.example/").mock(return_value=httpx.Response(301, headers={"location": "/home"}))
        respx.get("https://a.example/home").mock(return_value=httpx.Response(200, text="x" * 5000))
        async with httpx.AsyncClient() as client:
            resp, text = await safe_get(client, "https://a.example/", timeout=5, headers={}, max_bytes=100)
    assert resp.status_code == 200 and len(text) == 100


@pytest.mark.asyncio
async def test_redirect_loop_gives_up(fake_dns):
    with respx.mock:
        respx.get("https://loop.example/").mock(return_value=httpx.Response(302, headers={"location": "/"}))
        async with httpx.AsyncClient() as client:
            assert await safe_get(client, "https://loop.example/", timeout=5, headers={}, max_bytes=100) is None


def _request(peer: str, xff: str | None) -> Request:
    headers = [(b"x-forwarded-for", xff.encode())] if xff else []
    return Request({"type": "http", "client": (peer, 1234), "headers": headers})


def test_client_ip_ignores_spoofed_header_by_default(monkeypatch):
    from app import main

    monkeypatch.setattr(main.settings, "trusted_proxy_hops", 0)
    assert main.client_ip(_request("203.0.113.7", "1.2.3.4")) == "203.0.113.7"


def test_client_ip_behind_one_proxy_uses_rightmost_entry(monkeypatch):
    from app import main

    monkeypatch.setattr(main.settings, "trusted_proxy_hops", 1)
    # Attacker sends "X-Forwarded-For: 1.2.3.4"; the proxy appends the real IP 198.51.100.9.
    assert main.client_ip(_request("10.0.0.2", "1.2.3.4, 198.51.100.9")) == "198.51.100.9"
    assert main.client_ip(_request("10.0.0.2", None)) == "10.0.0.2"


def test_rate_limit_cannot_be_bypassed_by_rotating_header(monkeypatch):
    from fastapi.testclient import TestClient

    from app import main
    from app.schemas import ProspectResponse

    class StubService:
        async def discover(self, query):
            return ProspectResponse(query=query, total_prospects=0, prospects=[])

    monkeypatch.setattr(main.settings, "trusted_proxy_hops", 0)
    monkeypatch.setattr(main.settings, "rate_limit_per_minute", 2)
    with TestClient(main.app) as client:
        client.app.state.prospect_service = StubService()
        codes = [
            client.post("/prospect-discovery", json={"query": "Football lovers in DC"},
                        headers={"X-Forwarded-For": f"9.9.9.{i}"}).status_code
            for i in range(3)
        ]
    assert codes == [200, 200, 429]
