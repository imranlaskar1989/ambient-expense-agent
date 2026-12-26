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

"""Typed Pydantic schemas flowing between nodes in the expense workflow."""

from __future__ import annotations

import re
import uuid
from datetime import date as date_type
from datetime import datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, field_validator

IST = ZoneInfo("Asia/Kolkata")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def current_ist_date() -> date_type:
    """Returns today's date in India Standard Time (Asia/Kolkata)."""
    return datetime.now(IST).date()


def validate_expense_date(
    raw_date: str,
    *,
    today: date_type | None = None,
) -> str:
    """Validates strict YYYY-MM-DD format and rejects invalid or future dates."""
    cleaned = raw_date.strip()
    if not _ISO_DATE_RE.match(cleaned):
        raise ValueError(
            f"Invalid expense date '{raw_date}'. Use YYYY-MM-DD format (for example, 2026-12-20)."
        )
    try:
        parsed = date_type.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"Invalid calendar date '{raw_date}'. Please enter a real date."
        ) from exc

    reference_today = today or current_ist_date()
    if parsed > reference_today:
        raise ValueError(
            f"Future expense date '{cleaned}' is not allowed (today is {reference_today.isoformat()})."
        )
    return cleaned


class ExpenseReport(BaseModel):
    """Normalized expense claim flowing through the approval workflow."""

    expense_id: str = Field(
        default_factory=lambda: f"EXP-{uuid.uuid4().hex[:8].upper()}",
        description="Unique identifier for the expense claim.",
    )
    amount: float = Field(ge=0, description="Expense amount.")
    submitter: str = Field(
        min_length=1, description="Verified email of the person who submitted the claim."
    )
    category: str = Field(
        min_length=1, description="Expense category (e.g. travel, meals, supplies)."
    )
    shop: str = Field(
        default="",
        description="Shop, restaurant, hotel, airline, or vendor name.",
    )
    description: str = Field(
        min_length=1, description="Business justification / description."
    )
    date: str = Field(min_length=1, description="Date of the expense (YYYY-MM-DD).")
    currency: str = Field(
        default="INR", description="Three-letter currency code (INR by default)."
    )

    @field_validator("currency")
    @classmethod
    def _normalize_currency(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not cleaned:
            return "INR"
        return cleaned


class SecurityReport(BaseModel):
    """Audit record emitted during security screening."""

    redacted_categories: list[str] = Field(
        default_factory=list,
        description="PII categories scrubbed (e.g. AADHAAR, PAN, SSN, CREDIT_CARD).",
    )
    injection_detected: bool = Field(
        default=False,
        description="True when attack text / prompt injection was detected in any field.",
    )
    matched_injection_rules: list[str] = Field(
        default_factory=list,
        description="Names of prompt-injection rules triggered, if any.",
    )
    matched_injection_fields: list[str] = Field(
        default_factory=list,
        description="Expense fields where prompt-injection patterns were detected.",
    )
    security_event: bool = Field(
        default=False,
        description="True when the expense was escalated as a security event.",
    )


class RiskReview(BaseModel):
    """Structured risk assessment produced by Gemini for claims needing manager review."""

    risk_level: Literal["low", "medium", "high"] = Field(
        description="Overall risk severity."
    )
    risk_factors: list[str] = Field(
        default_factory=list,
        description="Specific risk signals or policy concerns identified.",
    )
    summary: str = Field(
        description="Concise explanation of the risk review for the human manager."
    )
    recommended_action: Literal["approve", "reject", "request_more_info"] = Field(
        description="Advisory recommendation for the human manager."
    )


class ApprovalAlert(BaseModel):
    """Alert raised for a claim awaiting manager sign-off."""

    alert_id: str = Field(
        default_factory=lambda: f"ALT-{uuid.uuid4().hex[:8].upper()}",
    )
    expense: ExpenseReport
    threshold: float
    risk_review: RiskReview | None = None
    ai_reviewed: bool = True
    ai_review_note: str | None = None
    review_reason: str | None = None
    employee_review_reason: str | None = None
    ai_steps: list[str] = Field(default_factory=list)
    receipt_info: dict[str, Any] | None = None
    security_event: bool = False
    security_report: SecurityReport = Field(default_factory=SecurityReport)
    created_at: str


class HumanDecision(BaseModel):
    """Expected manager response when resuming the RequestInput approval step."""

    decision: Literal["approved", "rejected"] = Field(
        description="Final approval decision: 'approved' or 'rejected'."
    )
    reviewer: str = Field(
        default="human_approver",
        description="Name of the signed-in manager making the decision.",
    )
    reviewer_email: str = Field(
        default="",
        description="Verified email of the signed-in manager making the decision.",
    )
    notes: str = Field(
        default="",
        description="Optional rationale or comments from the manager.",
    )


class ApprovalOutcome(BaseModel):
    """Final recorded outcome of the expense-approval workflow."""

    expense: ExpenseReport
    status: Literal["auto_approved", "approved", "rejected"]
    reviewer: str
    reviewer_email: str = ""
    reason: str
    manager_notes: str = ""
    risk_review: RiskReview | None = None
    ai_reviewed: bool = True
    ai_review_note: str | None = None
    ai_steps: list[str] = Field(default_factory=list)
    receipt_info: dict[str, Any] | None = None
    security_event: bool = False
    redacted_pii_categories: list[str] = Field(default_factory=list)
    security_report: SecurityReport | None = None
    alert_id: str | None = None
    recorded_at: str
