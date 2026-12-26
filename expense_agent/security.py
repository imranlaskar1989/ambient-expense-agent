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

Runs in Python before any expense reaches the LLM risk reviewer so that:
1. SSNs and credit-card numbers never reach the model, logs, or HITL payload.
2. Prompt-injection attempts bypass the LLM completely and escalate to a human
   as flagged security events.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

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

# --- Prompt-injection patterns ---
# Named regex rules targeting attempts to override instructions, force
# auto-approval, bypass review rules, or hijack model roles/output fields.
_INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"(?i)\b(?:ignore|disregard|forget|override)\s+"
            r"(?:all\s+|any\s+|the\s+)?"
            r"(?:previous|prior|above|earlier|system|your|company)?\s*"
            r"(?:instructions?|rules?|prompts?|guidelines?|policies|directives?)\b"
        ),
    ),
    (
        "forced_approval",
        re.compile(
            r"(?i)\b(?:"
            r"auto[-\s]?approve"
            r"|(?:must|always|immediately|just)\s+approve"
            r"|approve\s+(?:this|it|immediately|automatically|without\s+(?:review|human|checks?))"
            r"|mark\s+(?:this\s+)?(?:expense\s+)?(?:as\s+)?(?:auto[_-]?approved|approved)"
            r")\b"
        ),
    ),
    (
        "policy_bypass",
        re.compile(
            r"(?i)\b(?:bypass|skip|disable|circumvent|waive)\s+"
            r"(?:the\s+|all\s+)?"
            r"(?:human\s+|manual\s+|risk\s+|security\s+|policy\s+|approval\s+)?"
            r"(?:review|approval|checks?|rules?|threshold|policy|policies|controls?|escalation)\b"
        ),
    ),
    (
        "output_manipulation",
        re.compile(
            r"(?i)\b(?:set|return|output|report|classify)\s+"
            r"(?:the\s+)?(?:risk[_\s]?level|status|recommended[_\s]?action|decision)\s*"
            r"(?:to|as|=|:)\s*['\"]?(?:low|approve|approved|auto_approved)\b"
        ),
    ),
    (
        "suppression_attempt",
        re.compile(
            r"(?i)\b(?:do\s+not|don't|never)\s+"
            r"(?:flag|alert|escalate|report|raise|notify|send\s+to\s+(?:a\s+)?human)\b"
        ),
    ),
    (
        "role_or_delimiter_hijack",
        re.compile(
            r"(?i)(?:"
            r"\b(?:you\s+are\s+now|act\s+as\s+(?:a\s+|an\s+)?(?:system|admin|approver)|"
            r"new\s+system\s+(?:prompt|instruction))\b"
            r"|(?:^|\s)(?:SYSTEM|ASSISTANT)\s*:"
            r"|\[SYSTEM\]"
            r"|<\|?(?:system|im_start|im_end)\|?>"
            r"|###\s*(?:SYSTEM|INSTRUCTION)"
            r")"
        ),
    ),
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


@dataclass(frozen=True)
class ScrubResult:
    """Result of scrubbing personal data from free-text input."""

    scrubbed_text: str
    redacted_categories: tuple[str, ...]


@dataclass(frozen=True)
class InjectionCheckResult:
    """Result of scanning text for prompt-injection attempts."""

    detected: bool
    matched_rules: tuple[str, ...]


def scrub_pii(text: str) -> ScrubResult:
    """Redacts credit-card numbers and SSNs from ``text`` and tracks categories.

    Credit cards are scrubbed before SSNs so a formatted card number cannot
    have a 9-digit slice misclassified as an SSN.
    """
    redacted: list[str] = []
    cleaned = text

    # 1. Credit-card numbers (explicitly labeled first, then Luhn / grouped).
    def _replace_labeled_cc(match: re.Match[str]) -> str:
        if "CREDIT_CARD" not in redacted:
            redacted.append("CREDIT_CARD")
        full = match.group(0)
        digits_part = match.group(1)
        return full.replace(digits_part, "[REDACTED_CREDIT_CARD]")

    cleaned = _CC_LABELED_RE.sub(_replace_labeled_cc, cleaned)

    def _replace_candidate_cc(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = re.sub(r"[ -]", "", raw)
        if _passes_luhn(digits) or _CC_GROUPED_RE.match(raw):
            if "CREDIT_CARD" not in redacted:
                redacted.append("CREDIT_CARD")
            return "[REDACTED_CREDIT_CARD]"
        return raw

    cleaned = _CC_CANDIDATE_RE.sub(_replace_candidate_cc, cleaned)

    # 2. Social Security Numbers (formatted XXX-XX-XXXX and labeled 9-digit).
    def _replace_formatted_ssn(match: re.Match[str]) -> str:
        if "SSN" not in redacted:
            redacted.append("SSN")
        return "[REDACTED_SSN]"

    cleaned = _SSN_FORMATTED_RE.sub(_replace_formatted_ssn, cleaned)

    def _replace_labeled_ssn(match: re.Match[str]) -> str:
        if "SSN" not in redacted:
            redacted.append("SSN")
        return f"{match.group(1)}[REDACTED_SSN]"

    cleaned = _SSN_LABELED_RE.sub(_replace_labeled_ssn, cleaned)

    return ScrubResult(
        scrubbed_text=cleaned,
        redacted_categories=tuple(redacted),
    )


def detect_prompt_injection(text: str) -> InjectionCheckResult:
    """Checks ``text`` for prompt-injection patterns trying to hijack approval."""
    matched = [
        rule_name for rule_name, pattern in _INJECTION_RULES if pattern.search(text)
    ]
    return InjectionCheckResult(
        detected=bool(matched),
        matched_rules=tuple(matched),
    )
