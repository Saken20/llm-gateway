"""Regex PII filter for KZ: IIN, phones, emails, cards + kk/ru/en sensitive terms."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from llmgw.protocols import PIIKind, PIIMatch, PIIResult
from llmgw.types import ChatCompletionRequest, ChatMessage

DEFAULT_SENSITIVE_TERMS: tuple[str, ...] = (
    # en
    "confidential",
    "passport",
    "salary",
    "diagnosis",
    "password",
    "personal data",
    # ru (stems, so cases/declensions still match)
    "конфиденциальн",
    "паспорт",
    "зарплат",
    "диагноз",
    "пароль",
    "персональные данные",
    "медицинск",
    # kk
    "құпия",
    "төлқұжат",
    "жалақы",
    "жеке деректер",
    "жеке куәлік",
)

PLACEHOLDER: dict[PIIKind, str] = {
    "iin": "[IIN]",
    "phone": "[PHONE]",
    "email": "[EMAIL]",
    "card": "[CARD]",
    "sensitive_term": "",
}

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_PHONE = re.compile(
    r"(?<![\d+])(?:\+7|8|7)[\s-]?\(?7\d{2}\)?[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}(?!\d)"
)
_IIN = re.compile(r"(?<!\d)\d{12}(?!\d)")


def luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def iin_ok(iin: str) -> bool:
    """KZ IIN: YYMMDD + century/sex digit + 4 serial + check digit."""
    if len(iin) != 12 or not iin.isdigit():
        return False
    d = [int(c) for c in iin]
    if not (1 <= int(iin[2:4]) <= 12 and 1 <= int(iin[4:6]) <= 31 and d[6] <= 6):
        return False
    check = sum(d[i] * (i + 1) for i in range(11)) % 11
    if check == 10:
        # second pass with shifted weights, per the official algorithm
        weights = (3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2)
        check = sum(d[i] * weights[i] for i in range(11)) % 11
        if check == 10:
            return False
    return check == d[11]


class RegexPIIFilter:
    def __init__(self, sensitive_terms: Iterable[str] | None = None) -> None:
        terms = list(sensitive_terms) if sensitive_terms is not None else DEFAULT_SENSITIVE_TERMS
        self._terms = (
            re.compile(r"(?<!\w)(?:" + "|".join(re.escape(t) for t in terms) + ")", re.I)
            if terms
            else None
        )

    def _find(self, text: str) -> list[PIIMatch]:
        found: list[PIIMatch] = []
        taken: list[tuple[int, int]] = []

        def add(kind: PIIKind, s: int, e: int) -> None:
            if any(s < te and ts < e for ts, te in taken):
                return  # earlier (more specific) detector already owns this span
            taken.append((s, e))
            found.append(PIIMatch(kind, s, e))

        for m in _EMAIL.finditer(text):
            add("email", m.start(), m.end())
        for m in _CARD.finditer(text):
            digits = re.sub(r"\D", "", m.group())
            if 13 <= len(digits) <= 19 and luhn_ok(digits):
                add("card", m.start(), m.end())
        for m in _PHONE.finditer(text):
            add("phone", m.start(), m.end())
        for m in _IIN.finditer(text):
            if iin_ok(m.group()):
                add("iin", m.start(), m.end())
        if self._terms:
            # flagged only (forces on-prem), not masked
            found.extend(
                PIIMatch("sensitive_term", m.start(), m.end()) for m in self._terms.finditer(text)
            )
        return sorted(found, key=lambda x: x.start)

    def scan(self, text: str) -> PIIResult:
        matches = self._find(text)
        out: list[str] = []
        pos = 0
        for m in matches:
            if m.kind == "sensitive_term":
                continue
            out.append(text[pos : m.start])
            out.append(PLACEHOLDER[m.kind])
            pos = m.end
        out.append(text[pos:])
        return PIIResult("".join(out), tuple(matches))

    def mask_request(self, req: ChatCompletionRequest) -> tuple[ChatCompletionRequest, PIIResult]:
        """Masks every message. Match offsets are per message, masked = joined masked texts."""
        new_msgs: list[ChatMessage] = []
        all_matches: list[PIIMatch] = []
        masked_texts: list[str] = []
        for msg in req.messages:
            content: Any = msg.content
            if isinstance(content, str):
                r = self.scan(content)
                all_matches.extend(r.matches)
                masked_texts.append(r.masked)
                content = r.masked
            elif isinstance(content, list):
                parts = []
                for p in content:
                    if p.get("type") == "text" and isinstance(p.get("text"), str):
                        r = self.scan(p["text"])
                        all_matches.extend(r.matches)
                        masked_texts.append(r.masked)
                        p = {**p, "text": r.masked}
                    parts.append(p)
                content = parts
            new_msgs.append(msg.model_copy(update={"content": content}))
        return (
            req.model_copy(update={"messages": new_msgs}),
            PIIResult("\n".join(masked_texts), tuple(all_matches)),
        )
