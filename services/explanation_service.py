"""Explainable AI heuristic text inspection service.

Note: These indicators are explanatory heuristics that highlight suspicious
text patterns commonly associated with spam. They are NOT direct internal
weights of the Bidirectional LSTM model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b(?:bit\.ly|tinyurl\.com|t\.co|goo\.gl)/\S+)", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}\b|\b\d{5,6}\b")
_REPEATED_CHAR_RE = re.compile(r"([a-zA-Z])\1{3,}")
_REPEATED_PUNCT_RE = re.compile(r"([!?])\1{1,}|!\?|\?!")

_HEURISTIC_RULES: list[tuple[str, str, str, tuple[str, ...]]] = [
    (
        "Urgent Wording",
        "High",
        "Uses time-pressure or account-threat language to rush user action.",
        (
            "urgent", "immediately", "act now", "limited time", "expires",
            "expiring", "suspended", "last chance", "final notice", "asap",
            "within 24 hours", "respond now", "hurry",
        ),
    ),
    (
        "Prize or Reward Language",
        "High",
        "Promises unexpected winnings, gifts, or sweepstakes rewards.",
        (
            "congratulations", "winner", "won", "prize", "free gift",
            "claim", "jackpot", "sweepstakes", "selected", "reward",
            "voucher", "bonus",
        ),
    ),
    (
        "Requests for Personal Info",
        "High",
        "Asks for credentials, identity verification, or sensitive personal data.",
        (
            "password", "pin", "ssn", "social security", "verify your account",
            "confirm your account", "login", "bank details", "credit card",
            "cvv", "otp", "security code", "verify identity",
        ),
    ),
    (
        "Financial or Payment Wording",
        "Medium",
        "References money transfers, refunds, invoices, or cash payouts.",
        (
            "cash", "transfer", "wire", "refund", "invoice", "payment",
            "loan", "bitcoin", "crypto", "deposit", "payout", "credit",
        ),
    ),
    (
        "Excessive Promotional Language",
        "Medium",
        "Contains aggressive marketing or promotional call-to-action phrases.",
        (
            "free", "100%", "guarantee", "guaranteed", "offer", "discount",
            "buy now", "subscribe", "unsubscribe", "click here", "call now",
            "text back", "reply stop", "special promotion",
        ),
    ),
]


@dataclass
class IndicatorMatch:
    """Single heuristic indicator detected in a message."""

    name: str
    severity: str
    description: str
    matched_terms: list[str] = field(default_factory=list)


@dataclass
class TextInspection:
    """Detailed statistical and heuristic inspection of a message."""

    char_count: int
    word_count: int
    url_count: int
    email_count: int
    phone_count: int
    uppercase_ratio: float
    repeated_char_count: int
    repeated_punct_count: int
    length_category: str
    indicators: list[IndicatorMatch]

    @property
    def indicator_labels(self) -> list[str]:
        return [ind.name for ind in self.indicators]


def _categorize_length(char_count: int) -> str:
    if char_count < 50:
        return "Short (< 50 chars)"
    if char_count <= 160:
        return "Medium (50–160 chars)"
    return "Long (> 160 chars)"


def inspect_text(text: str) -> TextInspection:
    """Run statistical inspection and heuristic pattern detection on text."""
    safe_text = text if isinstance(text, str) else ""
    stripped = safe_text.strip()
    char_count = len(stripped)
    words = stripped.split() if stripped else []
    word_count = len(words)

    urls = _URL_RE.findall(stripped)
    emails = _EMAIL_RE.findall(stripped)
    phones = _PHONE_RE.findall(stripped)
    repeated_chars = _REPEATED_CHAR_RE.findall(stripped)
    repeated_punct = _REPEATED_PUNCT_RE.findall(stripped)

    alpha_chars = [c for c in stripped if c.isalpha()]
    upper_chars = [c for c in alpha_chars if c.isupper()]
    uppercase_ratio = (len(upper_chars) / len(alpha_chars)) if alpha_chars else 0.0

    indicators: list[IndicatorMatch] = []
    lowered = stripped.lower()

    for name, severity, description, keywords in _HEURISTIC_RULES:
        matched: list[str] = []
        for kw in keywords:
            if " " in kw:
                if kw in lowered:
                    matched.append(kw)
            else:
                if re.search(rf"\b{re.escape(kw)}\b", lowered):
                    matched.append(kw)
        if matched:
            indicators.append(
                IndicatorMatch(
                    name=name,
                    severity=severity,
                    description=description,
                    matched_terms=matched[:6],
                )
            )

    if urls:
        indicators.append(
            IndicatorMatch(
                name="Suspicious Links",
                severity="High",
                description="Contains embedded URLs or shortened links.",
                matched_terms=[f"{len(urls)} link(s) detected"],
            )
        )

    all_caps_words = [w for w in words if len(w) >= 3 and w.isalpha() and w.isupper()]
    if uppercase_ratio >= 0.30 or len(all_caps_words) >= 2:
        indicators.append(
            IndicatorMatch(
                name="Unusual Capitalization",
                severity="Low",
                description="Elevated uppercase ratio or multiple ALL-CAPS words.",
                matched_terms=[f"{uppercase_ratio * 100:.0f}% uppercase"],
            )
        )

    if repeated_punct:
        indicators.append(
            IndicatorMatch(
                name="Repeated Punctuation",
                severity="Low",
                description="Uses repeated exclamation or question marks for emphasis.",
                matched_terms=[f"{len(repeated_punct)} pattern(s)"],
            )
        )

    if repeated_chars:
        indicators.append(
            IndicatorMatch(
                name="Repeated Character Patterns",
                severity="Low",
                description="Contains elongated words with repeated letters.",
                matched_terms=[f"{len(repeated_chars)} pattern(s)"],
            )
        )

    return TextInspection(
        char_count=char_count,
        word_count=word_count,
        url_count=len(urls),
        email_count=len(emails),
        phone_count=len(phones),
        uppercase_ratio=round(uppercase_ratio, 4),
        repeated_char_count=len(repeated_chars),
        repeated_punct_count=len(repeated_punct),
        length_category=_categorize_length(char_count),
        indicators=indicators,
    )
