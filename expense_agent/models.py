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

import uuid
from typing import Literal

from pydantic import BaseModel, Field


class ExpenseReport(BaseModel):
    """Normalized expense report extracted from an incoming Pub/Sub or JSON event."""

    expense_id: str = Field(
        default_factory=lambda: f"EXP-{uuid.uuid4().hex[:8].upper()}",
        description="Unique identifier for the expense report.",
    )
    amount: float = Field(ge=0, description="Expense amount in USD.")
    submitter: str = Field(min_length=1, description="Employee who submitted the expense.")
    category: str = Field(min_length=1, description="Expense category (e.g. travel, meals).")
    description: str = Field(min_length=1, description="Business justification / description.")
    date: str = Field(min_length=1, description="Date of the expense (YYYY-MM-DD).")
    currency: str = Field(default="USD", description="Currency code.")


class SecurityReport(BaseModel):
    """Audit record emitted by the security_checkpoint node."""

    redacted_categories: list[str] = Field(
        default_factory=list,
        description="PII categories scrubbed from the description (e.g. SSN, CREDIT_CARD).",
    )
    injection_detected: bool = Field(
        default=False,
        description="True when prompt-injection patterns were detected in the description.",
    )
    matched_injection_rules: list[str] = Field(
        default_factory=list,
        description="Names of prompt-injection rules triggered, if any.",
    )
    security_event: bool = Field(
        default=False,
        description="True when the expense was escalated as a security event.",
    )


class RiskReview(BaseModel):
    """Structured risk assessment produced by the LLM for high-value expenses."""

    risk_level: Literal["low", "medium", "high"] = Field(
        description="Overall risk severity."
    )
    risk_factors: list[str] = Field(
        default_factory=list,
        description="Specific risk signals or policy concerns identified.",
    )
    summary: str = Field(
        description="Concise explanation of the risk review for the human approver."
    )
    recommended_action: Literal["approve", "reject", "request_more_info"] = Field(
        description="Advisory recommendation for the human reviewer."
    )


class ApprovalAlert(BaseModel):
    """Alert raised for an expense awaiting human sign-off."""

    alert_id: str = Field(
        default_factory=lambda: f"ALT-{uuid.uuid4().hex[:8].upper()}",
    )
    expense: ExpenseReport
    threshold: float
    risk_review: RiskReview | None = None
    security_event: bool = False
    security_report: SecurityReport = Field(default_factory=SecurityReport)
    created_at: str


class HumanDecision(BaseModel):
    """Expected human response when resuming the RequestInput approval step."""

    decision: Literal["approved", "rejected"] = Field(
        description="Final approval decision: 'approved' or 'rejected'."
    )
    reviewer: str = Field(
        default="human_approver",
        description="Name or email of the person making the decision.",
    )
    notes: str = Field(
        default="",
        description="Optional rationale or comments from the reviewer.",
    )


class ApprovalOutcome(BaseModel):
    """Final recorded outcome of the expense-approval workflow."""

    expense: ExpenseReport
    status: Literal["auto_approved", "approved", "rejected"]
    reviewer: str
    reason: str
    risk_review: RiskReview | None = None
    security_event: bool = False
    redacted_pii_categories: list[str] = Field(default_factory=list)
    security_report: SecurityReport | None = None
    alert_id: str | None = None
    recorded_at: str
