"""Deterministic validation of public contact details (no LLM, no guessing)."""

from __future__ import annotations

import re
from urllib.parse import parse_qs, unquote, urlsplit

import phonenumbers
from email_validator import EmailNotValidError, validate_email

EMAIL_RE = re.compile(r"(?<![\w.+-])[A-Za-z0-9][A-Za-z0-9._%+-]{0,63}@[A-Za-z0-9.-]+\.[A-Za-z]{2,24}(?![\w-])")
WHATSAPP_RE = re.compile(
    r"(?:https?://)?(?:wa\.me/\+?\d{6,15}|(?:api|web)\.whatsapp\.com/send/?\?[^\s\"'<>]*phone=\+?\d{6,15}[^\s\"'<>]*)",
    re.I,
)
URL_RE = re.compile(r"https?://[^\s\"'<>()\[\]]+", re.I)

_PLACEHOLDER_DOMAINS = {"example.com", "example.org", "domain.com", "email.com", "yourdomain.com",
                        "yoursite.com", "test.com", "sentry.io", "wixpress.com", "sentry-next.wixpress.com"}
_ROLE_BLOCK = re.compile(r"^(no-?reply|do-?not-?reply|mailer-daemon|postmaster|abuse|privacy|dpo|webmaster)@", re.I)
_FILE_EXT = re.compile(r"\.(png|jpe?g|gif|webp|svg|css|js|ico|bmp|tiff?)$", re.I)


def is_valid_email(email: str) -> bool:
    email = email.strip().strip(".").lower()
    if _FILE_EXT.search(email) or _ROLE_BLOCK.match(email):
        return False
    domain = email.rsplit("@", 1)[-1]
    if domain in _PLACEHOLDER_DOMAINS or any(domain.endswith("." + d) for d in _PLACEHOLDER_DOMAINS):
        return False
    try:
        validate_email(email, check_deliverability=False)
    except EmailNotValidError:
        return False
    return True


def extract_emails(text: str) -> set[str]:
    if not text:
        return set()
    out = set()
    for m in EMAIL_RE.findall(text):
        e = m.strip().strip(".").lower()
        if is_valid_email(e):
            out.add(e)
    return out


def normalize_phone(raw: str, region: str | None) -> str | None:
    """Return E.164 if the number is valid, else None."""
    raw = unquote(raw or "").strip()
    if not raw:
        return None
    if raw.startswith("00"):
        raw = "+" + raw[2:]
    if not region and not raw.startswith("+"):
        return None  # a national-format number is ambiguous without a country: never guess one
    try:
        num = phonenumbers.parse(raw, region.upper() if region else None)
    except phonenumbers.NumberParseException:
        return None
    if not phonenumbers.is_valid_number(num):
        return None
    return phonenumbers.format_number(num, phonenumbers.PhoneNumberFormat.E164)


def extract_phones(text: str, region: str | None) -> set[str]:
    """Find valid phone numbers in free text. Strict matcher avoids dates/IDs."""
    if not text:
        return set()
    out = set()
    try:
        # Without a region ('ZZ'), only explicitly international (+CC) numbers can match.
        matcher = phonenumbers.PhoneNumberMatcher(
            text, (region or "ZZ").upper(), leniency=phonenumbers.Leniency.VALID
        )
        for match in matcher:
            out.add(phonenumbers.format_number(match.number, phonenumbers.PhoneNumberFormat.E164))
    except Exception:  # noqa: BLE001 - phonenumbers can raise on odd unicode
        return set()
    return out


def normalize_whatsapp(url: str) -> str | None:
    """Return https://wa.me/<digits> for a published WhatsApp click-to-chat link, else None."""
    if not url:
        return None
    u = url if "://" in url else "https://" + url
    parts = urlsplit(u)
    host = parts.netloc.lower().removeprefix("www.")
    digits = None
    if host == "wa.me":
        digits = re.sub(r"\D", "", parts.path)
    elif host.endswith("whatsapp.com") and parts.path.rstrip("/") in {"/send", ""}:
        digits = re.sub(r"\D", "", parse_qs(parts.query).get("phone", [""])[0])
    if not digits or not normalize_phone("+" + digits, None):
        return None
    return f"https://wa.me/{digits}"


def extract_whatsapp(text: str) -> set[str]:
    if not text:
        return set()
    return {w for m in WHATSAPP_RE.findall(text) if (w := normalize_whatsapp(m))}


def extract_urls(text: str) -> set[str]:
    if not text:
        return set()
    return {u.rstrip(".,;:!?") for u in URL_RE.findall(text)}
