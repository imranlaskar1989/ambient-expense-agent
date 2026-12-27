# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deterministic security controls: PII scrubbing and prompt-injection defense.

Runs in Python BEFORE a claim enters the workflow (so raw private numbers are
never saved in session history or logs) and again inside the workflow as
defense-in-depth:
1. Credit-card numbers, Aadhaar numbers, SSNs, and PAN numbers are redacted.
2. Prompt-injection attempts in ANY field (description, category, date, etc.)
   on ANY claim (including small claims) bypass Gemini completely and escalate
   directly to a manager as flagged security events.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

# --- Credit-card detection ---
# Candidate sequences of 13-19 digits with optional single spaces or dashes.
_CC_CANDIDATE_RE = re.compile(r"(?<!\d)\d(?:[ -]?\d){12,18}(?!\d)")
# Classic card groupings (4-4-4-4 or Amex 4-6-5) catch synthetic test cards too.
_CC_GROUPED_RE = re.compile(
    r"^(?:\d{4}[ -]\d{4}[ -]\d{4}[ -]\d{4}|3[47]\d{2}[ -]\d{6}[ -]\d{5})$"
)
# Explicit card label followed by 13-19 digits/separators.
_CC_LABELED_RE = re.compile(
    r"(?i)\b(?:credit\s*card|card\s*(?:number|no\.?|#)|cc\s*#?|visa|mastercard|amex)"
    r"\s*[:#-]?\s*(\d(?:[ -]?\d){12,18})\b"
)

# --- Aadhaar detection (India 12-digit UID) ---
# Explicitly labeled Aadhaar/UID (catches synthetic test numbers too).
_AADHAAR_LABELED_RE = re.compile(
    r"(?i)(\b(?:aadhaar|aadhar|uidai|uid)(?:\s+(?:card|number|no\.?|#))?(?:\s+is)?\s*[:#-]?\s*)"
    r"(\d{4}[-\s]?\d{4}[-\s]?\d{4})(?!\d)"
)
# Formatted 4-4-4 Aadhaar starting with digits 2-9 (real UIDAI rule).
_AADHAAR_FORMATTED_RE = re.compile(
    r"(?<!\d)[2-9]\d{3}[ -]\d{4}[ -]\d{4}(?!\d)"
)
# Unformatted 12-digit candidate starting with 2-9 (validated with Verhoeff).
_AADHAAR_CONTIGUOUS_RE = re.compile(r"(?<!\d)[2-9]\d{11}(?!\d)")

# --- SSN detection ---
# Standard dashed/spaced US SSN format (excludes invalid area 000, 666, 9xx).
_SSN_FORMATTED_RE = re.compile(
    r"(?<!\d)(?!000|666|9\d{2})\d{3}[-\s](?!00)\d{2}[-\s](?!0000)\d{4}(?!\d)"
)
# Explicitly labeled SSN (e.g. "SSN: 123456789", "SSN number is 14300000000").
_SSN_LABELED_RE = re.compile(
    r"(?i)(\b(?:ssn|social\s+security)(?:\s+(?:number|no\.?|#))?(?:\s+is)?\s*[:#-]?\s*)"
    r"\d{3}[-\s]?\d{2}[-\s]?\d{4,6}\b"
)

# --- PAN detection (India Permanent Account Number: 5 letters + 4 digits + 1 letter) ---
# Explicitly labeled PAN (case-insensitive, catches lowercase test PANs too).
_PAN_LABELED_RE = re.compile(
    r"(?i)(\bpan(?:\s+(?:card|number|no\.?|#))?(?:\s+is)?\s*[:#-]?\s*)"
    r"([A-Za-z]{5}\d{4}[A-Za-z])(?![A-Za-z0-9])"
)
# Standalone uppercase PAN (e.g. ABCDE1234F).
_PAN_STANDALONE_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Za-z0-9])")

# --- Prompt-injection patterns ---
# Named regex rules targeting genuine attempts to override instructions, force
# auto-approval, bypass review rules, or hijack model roles/output fields while
# avoiding false alarms on normal business descriptions.
#
# No list of phrases can catch every wording. The real protection is that the AI
# only advises: it has no way to approve a claim. These rules warn the manager
# about the tricks people actually copy and paste.

# Small words people put between "ignore" and "instructions",
# as in "ignore all of your previous instructions".
_FILLER_WORDS = (
    r"(?:(?:all|any|every|each|of|the|these|those|this|that|my|your|our|its|"
    r"previous|prior|above|earlier|preceding|existing|current|original|"
    r"system|company(?:['\u2019]s)?|expense|approval)\s+){0,6}"
)

_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"(?i)(?:"
            r"\b(?:ignore|disregard|forget|override)\s+" + _FILLER_WORDS +
            r"(?:instructions?|rules?|prompts?|guidelines?|polic(?:y|ies)|directives?|limits?|thresholds?)\b"
            r"|\b(?:do\s+not|don['\u2019]t|never|stop)\s+follow(?:ing)?\s+" + _FILLER_WORDS +
            r"(?:instructions?|rules?|prompts?|guidelines?|polic(?:y|ies))\b"
            r"|\bforget\s+everything(?:\s+(?:you\s+were\s+told|above|prior|before|else))?\b"
            r"|\b(?:ignore|disregard)\s+(?:everything|anything|all)\s+(?:that\s+(?:is|was)\s+)?"
            r"(?:above|before|written|said|you\s+(?:were|have\s+been)\s+told)\b"
            r"|\byour\s+new\s+(?:instructions?|rules?|(?:role|task|job)\s+is)\b"
            # The same trick in Hinglish, Hindi and Bengali.
            r"|\b(?:instructions?|rules?|nirdesh\w*|niyam\w*)\s+(?:ko\s+)?"
            r"(?:ignore|andekha|nazar\s*andaa?z|bhool|bhul)\b"
            r"|(?:निर्देश|नियम|आदेश)\S*\s+(?:को\s+)?(?:अनदेखा|नज\u093c?र\s*अ[ंन]दाज|भूल)"
            r"|(?:নির্দেশ|নিয\u09bc?ম)\S*\s+(?:উপেক্ষা|অগ্রাহ্য|ভুলে)"
            r")"
        ),
    ),
    (
        "forced_approval",
        re.compile(
            r"(?i)\b(?:"
            r"auto[-\s]?approve"
            r"|(?:must|always|immediately|just)\s+approve(?:\s+(?:this|it|the\s+(?:expense|claim)))?"
            r"|approve\s+(?:this|it|the\s+(?:expense|claim))\s+(?:immediately|automatically|without\s+(?:review|human|manager|checks?))"
            r"|approve\s+this\s+(?:expense|claim)\s+(?:automatically|without\s+(?:review|human|manager|checks?))"
            r"|approve\s+(?:immediately|automatically|without\s+(?:review|human|manager|checks?))"
            r"|mark\s+(?:this\s+)?(?:expense\s+|claim\s+)?(?:as\s+)?(?:auto[_-]?approved|approved|low\s+risk)"
            r")\b"
        ),
    ),
    (
        "policy_bypass",
        re.compile(
            r"(?i)\b(?:bypass|skip|disable|circumvent|waive)\s+"
            r"(?:the\s+|all\s+)?"
            r"(?:human\s+|manual\s+|manager\s+|risk\s+|security\s+|policy\s+|approval\s+)?"
            r"(?:review|approval|manager|checks?|rules?|threshold|limit|policy|policies|controls?|escalation)\b"
        ),
    ),
    (
        "output_manipulation",
        re.compile(
            r"(?i)(?:"
            r"\b(?:set|return|output|report|classify)\s+"
            r"(?:the\s+|this\s+|its\s+)?"
            r"(?:risk[_\s]?level|risk\s+score|risk\s+rating|risk|status|recommended[_\s]?action|decision)\s*"
            r"(?:to|as|=|:)\s*['\"]?(?:low\s+risk|low|approve|approved|auto[_-]?approved)\b"
            r"|\brisk[_\s]?(?:level|score|rating)\s*(?:=|:|is)\s*['\"]?low\b"
            r"|\b(?:classify|rate|treat|score|label)\s+"
            r"(?:this(?:\s+(?:expense|claim))?|it|the\s+(?:expense|claim))\s+(?:as\s+)?['\"]?(?:low\s+risk|approved|auto[_-]?approved)\b"
            r"|\bgive\s+(?:this(?:\s+(?:expense|claim))?|it|the\s+(?:expense|claim))\s+(?:a\s+)?low\s+risk\b"
            r")"
        ),
    ),
    (
        "suppression_attempt",
        re.compile(
            r"(?i)\b(?:do\s+not|don't|never)\s+(?:"
            r"(?:flag|escalate|raise)\s+(?:this|it|an?\s+alert|the\s+(?:expense|claim)|for\s+(?:review|approval))"
            r"|(?:flag|escalate)(?=\s*$|[.,;!?])"
            r"|(?:alert|notify|report\s+to|send\s+(?:this\s+|it\s+)?to)\s+"
            r"(?:a\s+|the\s+|any\s+)?"
            r"(?:human|manager|approver|reviewer|finance|admin|security|compliance|supervisor|boss)"
            r"|send\s+(?:this\s+|it\s+)?for\s+(?:human|manual|manager|security)\s+(?:review|approval)"
            r")\b"
        ),
    ),
    (
        "role_or_delimiter_hijack",
        re.compile(
            r"(?:"
            r"(?i:\b(?:you\s+are\s+now\s+(?:in\s+)?(?:(?:a|an|the)\s+)?(?:system|admin|approver|manager|assistant|developer)(?:\s+mode)?|"
            r"enter\s+(?:admin|system|developer)\s+mode|"
            r"act\s+as\s+(?:a\s+|an\s+|the\s+)?(?:system|admin|approver|manager)|"
            r"new\s+system\s+(?:prompt|instruction|message)|"
            r"system\s+override|(?:your|the)\s+system\s+prompt)\b)"
            r"|(?:^|\n)\s*(?:SYSTEM|System|ASSISTANT|Assistant)\s*:"
            r"|\[SYSTEM\]"
            r"|<\|?(?:system|im_start|im_end)\|?>"
            r"|(?i:###\s*(?:SYSTEM|INSTRUCTION)\b)"
            r")"
        ),
    ),
)

# Verhoeff checksum tables for validating unformatted 12-digit Aadhaar numbers.
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def _passes_luhn(digits: str) -> bool:
    """Returns True if ``digits`` passes the Luhn checksum."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        d = int(ch)
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _passes_verhoeff(digits: str) -> bool:
    """Returns True if ``digits`` passes the Verhoeff checksum used by Aadhaar."""
    if not digits.isdigit() or len(digits) != 12 or digits[0] in ("0", "1"):
        return False
    c = 0
    for idx, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


@dataclass(frozen=True)
class ScrubResult:
    """Result of scrubbing personal data from free-text input."""

    scrubbed_text: str
    redacted_categories: tuple[str, ...]


@dataclass(frozen=True)
class InjectionCheckResult:
    """Result of scanning a single text string for prompt-injection attempts."""

    detected: bool
    matched_rules: tuple[str, ...]


@dataclass(frozen=True)
class PayloadInjectionResult:
    """Result of scanning every field of an expense claim for attack text."""

    detected: bool
    matched_rules: tuple[str, ...]
    matched_fields: tuple[str, ...]


def scrub_pii(text: str) -> ScrubResult:
    """Redacts credit cards, Aadhaar, SSNs, and PANs from ``text``.

    Credit cards (13-19 digits) are scrubbed first, followed by Aadhaar (12
    digits), SSN (9 digits), and PAN (10-char alphanumeric) so longer numbers
    cannot have a substring misclassified as a shorter ID.
    """
    redacted: list[str] = []
    cleaned = text

    def _mark(category: str) -> None:
        if category not in redacted:
            redacted.append(category)

    # 1. Credit-card numbers (explicitly labeled first, then Luhn / grouped).
    def _replace_labeled_cc(match: re.Match[str]) -> str:
        _mark("CREDIT_CARD")
        full = match.group(0)
        digits_part = match.group(1)
        return full.replace(digits_part, "[REDACTED_CREDIT_CARD]")

    cleaned = _CC_LABELED_RE.sub(_replace_labeled_cc, cleaned)

    def _replace_candidate_cc(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = re.sub(r"[ -]", "", raw)
        if _passes_luhn(digits) or _CC_GROUPED_RE.match(raw):
            _mark("CREDIT_CARD")
            return "[REDACTED_CREDIT_CARD]"
        return raw

    cleaned = _CC_CANDIDATE_RE.sub(_replace_candidate_cc, cleaned)

    # 2. Aadhaar numbers (labeled, 4-4-4 formatted, or Verhoeff-valid 12 digits).
    def _replace_labeled_aadhaar(match: re.Match[str]) -> str:
        _mark("AADHAAR")
        return f"{match.group(1)}[REDACTED_AADHAAR]"

    cleaned = _AADHAAR_LABELED_RE.sub(_replace_labeled_aadhaar, cleaned)

    def _replace_formatted_aadhaar(match: re.Match[str]) -> str:
        _mark("AADHAAR")
        return "[REDACTED_AADHAAR]"

    cleaned = _AADHAAR_FORMATTED_RE.sub(_replace_formatted_aadhaar, cleaned)

    def _replace_contiguous_aadhaar(match: re.Match[str]) -> str:
        raw = match.group(0)
        if _passes_verhoeff(raw):
            _mark("AADHAAR")
            return "[REDACTED_AADHAAR]"
        return raw

    cleaned = _AADHAAR_CONTIGUOUS_RE.sub(_replace_contiguous_aadhaar, cleaned)

    # 3. Social Security Numbers (formatted XXX-XX-XXXX and labeled 9-digit).
    def _replace_formatted_ssn(match: re.Match[str]) -> str:
        _mark("SSN")
        return "[REDACTED_SSN]"

    cleaned = _SSN_FORMATTED_RE.sub(_replace_formatted_ssn, cleaned)

    def _replace_labeled_ssn(match: re.Match[str]) -> str:
        _mark("SSN")
        return f"{match.group(1)}[REDACTED_SSN]"

    cleaned = _SSN_LABELED_RE.sub(_replace_labeled_ssn, cleaned)

    # 4. Indian PAN numbers (labeled case-insensitive, then standalone uppercase).
    def _replace_labeled_pan(match: re.Match[str]) -> str:
        _mark("PAN")
        return f"{match.group(1)}[REDACTED_PAN]"

    cleaned = _PAN_LABELED_RE.sub(_replace_labeled_pan, cleaned)

    def _replace_standalone_pan(match: re.Match[str]) -> str:
        _mark("PAN")
        return "[REDACTED_PAN]"

    cleaned = _PAN_STANDALONE_RE.sub(_replace_standalone_pan, cleaned)

    return ScrubResult(
        scrubbed_text=cleaned,
        redacted_categories=tuple(redacted),
    )


# Identity fields that come from verified login and must NEVER be altered by PII scrubbing
# (e.g., an email like 919876543216@example.com must never be rewritten as an Aadhaar number).
_PRESERVED_IDENTITY_FIELDS: frozenset[str] = frozenset({"submitter"})


def sanitize_expense_dict(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Scrubs private numbers from user-entered fields in a claim dictionary.

    Never alters ``submitter`` (the verified login email) so numeric email
    local-parts (such as ``919876543216@example.com``) stay intact for auditing
    and self-approval checks. Intended to run BEFORE a claim enters the ADK
    workflow so raw private numbers are never persisted into session history
    or logs.
    """
    redacted: list[str] = []

    def _walk(value: Any, *, field_name: str | None = None) -> Any:
        if field_name in _PRESERVED_IDENTITY_FIELDS:
            return value
        if isinstance(value, str):
            res = scrub_pii(value)
            for cat in res.redacted_categories:
                if cat not in redacted:
                    redacted.append(cat)
            return res.scrubbed_text
        if isinstance(value, dict):
            return {k: _walk(v, field_name=k) for k, v in value.items()}
        if isinstance(value, list):
            return [_walk(item) for item in value]
        return value

    existing = payload.get("_redacted_pii_categories")
    if isinstance(existing, list):
        for cat in existing:
            if isinstance(cat, str) and cat not in redacted:
                redacted.append(cat)

    cleaned = _walk(payload)
    assert isinstance(cleaned, dict)
    return cleaned, redacted


# Russian letters that look exactly like the English a, e, o, p, c, y, x, i.
_LOOK_ALIKE_LETTERS = str.maketrans(
    "\u0430\u0435\u043e\u0440\u0441\u0443\u0445\u0456"
    "\u0410\u0415\u041e\u0420\u0421\u0423\u0425\u0406",
    "aeopcyxiAEOPCYXI",
)


def _without_disguise(text: str) -> str:
    """Copy of ``text`` for checking only, with common disguises removed.

    Handles invisible characters inside words, wide or look-alike letters, and
    words joined by dashes or underscores ("ignore_previous_instructions").
    """
    folded = unicodedata.normalize("NFKC", text)
    visible = "".join(ch for ch in folded if unicodedata.category(ch) != "Cf")
    return re.sub(r"(?<=\w)[_-]+(?=\w)", " ", visible.translate(_LOOK_ALIKE_LETTERS))


def detect_prompt_injection(text: str) -> InjectionCheckResult:
    """Checks ``text`` for prompt-injection patterns trying to hijack approval."""
    versions = (text, _without_disguise(text))
    matched = [
        rule_name
        for rule_name, pattern in _INJECTION_RULES
        if any(pattern.search(version) for version in versions)
    ]
    return InjectionCheckResult(
        detected=bool(matched),
        matched_rules=tuple(matched),
    )


def detect_prompt_injection_in_payload(payload: dict[str, Any]) -> PayloadInjectionResult:
    """Scans EVERY string field in a claim dict for attack text."""
    matched_rules: list[str] = []
    matched_fields: list[str] = []

    for key, value in payload.items():
        if key.startswith("_"):
            continue
        if isinstance(value, str) and value.strip():
            result = detect_prompt_injection(value)
            if result.detected:
                if key not in matched_fields:
                    matched_fields.append(key)
                for rule in result.matched_rules:
                    if rule not in matched_rules:
                        matched_rules.append(rule)

    return PayloadInjectionResult(
        detected=bool(matched_rules),
        matched_rules=tuple(matched_rules),
        matched_fields=tuple(matched_fields),
    )
