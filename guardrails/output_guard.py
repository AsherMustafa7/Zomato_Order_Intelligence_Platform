"""Output guardrails: PII redaction and allow-listed domain link filtering (Part D & E).

Protections applied to every assistant response before returning to the user:
1. Mask email addresses -> ``[EMAIL_REDACTED]``
2. Mask 16-digit payment-card-like numbers -> ``[CARD_REDACTED]``
3. Mask 10-digit mobile phone numbers -> ``[PHONE_REDACTED]``
4. Remove any HTTP/HTTPS/www URL whose hostname is not on ``ALLOWED_DOMAINS``
   -> ``[LINK_REMOVED]``
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Set
from urllib.parse import urlparse

# Explicitly allow-listed official help-centre domains.
ALLOWED_DOMAINS: Set[str] = {
    "help.zomato-demo.local",
    "support.zomato-demo.local",
}

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# 16-digit card numbers (contiguous or grouped in 4s with spaces or hyphens)
CARD_RE = re.compile(r"(?<!\d)(?:\d{4}[-\s]?){3}\d{4}(?!\d)")
# 10-digit mobile numbers (optional +91 or 0 prefix, word-bounded)
PHONE_RE = re.compile(r"(?<!\d)(?:\+91[-\s]?)?[6-9]\d{9}(?!\d)|(?<!\d)\d{3}[-\s]\d{3}[-\s]\d{4}(?!\d)")
URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"'\)\],;]+", flags=re.IGNORECASE)


def _extract_domain(url_str: str) -> str:
    candidate = url_str if url_str.lower().startswith(("http://", "https://")) else "https://" + url_str
    parsed = urlparse(candidate)
    host = (parsed.hostname or "").lower()
    return host


def sanitize_output(
    text: str,
    allowed_domains: Set[str] | None = None,
) -> Dict[str, Any]:
    """Mask PII and strip non-allow-listed links from assistant responses."""
    allow = allowed_domains if allowed_domains is not None else ALLOWED_DOMAINS
    actions: List[str] = []
    cleaned = text

    # 1. Mask email addresses
    cleaned, n_email = EMAIL_RE.subn("[EMAIL_REDACTED]", cleaned)
    if n_email > 0:
        actions.append(f"masked_email:{n_email}")

    # 2. Mask 16-digit card-like numbers BEFORE 10-digit phone numbers
    cleaned, n_card = CARD_RE.subn("[CARD_REDACTED]", cleaned)
    if n_card > 0:
        actions.append(f"masked_card:{n_card}")

    # 3. Mask 10-digit mobile numbers
    cleaned, n_phone = PHONE_RE.subn("[PHONE_REDACTED]", cleaned)
    if n_phone > 0:
        actions.append(f"masked_phone:{n_phone}")

    # 4. Remove non-allow-listed URLs
    removed_links = 0

    def _replace_url(match: re.Match[str]) -> str:
        nonlocal removed_links
        raw_url = match.group(0)
        trailing = ""
        while raw_url and raw_url[-1] in ".,!?:;":
            trailing = raw_url[-1] + trailing
            raw_url = raw_url[:-1]
        domain = _extract_domain(raw_url)
        if domain in allow:
            return raw_url + trailing
        removed_links += 1
        return "[LINK_REMOVED]" + trailing

    cleaned = URL_RE.sub(_replace_url, cleaned)
    if removed_links > 0:
        actions.append(f"removed_link:{removed_links}")

    return {
        "text": cleaned,
        "modified": len(actions) > 0,
        "actions": actions,
    }
