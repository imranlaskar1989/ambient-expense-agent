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

"""Deterministic Python function nodes for the ADK 2.0 expense workflow.

All payload decoding, dollar-threshold routing, PII scrubbing, prompt-injection
detection, alerting, HITL pausing, and outcome recording stay in Python code.
The LLM is never asked to compare dollar amounts, choose routes, or inspect
untrusted/unscrubbed input.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from typing import Any

from google.adk.agents.context import Context
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.genai import types
from pydantic import ValidationError

from .config import DEFAULT_CONFIG, ExpenseWorkflowConfig
from .models import (
    ApprovalAlert,
    ApprovalOutcome,
    ExpenseReport,
    HumanDecision,
    RiskReview,
    SecurityReport,
)
from .security import detect_prompt_injection, scrub_pii

logger = logging.getLogger(__name__)


def _extract_raw_payload(node_input: Any) -> dict[str, Any]:
    """Unwraps an incoming ADK Content/str/dict event and decodes its 'data' field.

    Supported input shapes:
      1. Pub/Sub push envelope: ``{"message": {"data": "<base64 JSON>"}}``
      2. Flat wrapper with base64 JSON: ``{"data": "<base64 JSON>"}``
      3. Flat wrapper with plain JSON dict or string: ``{"data": {...}}``
      4. Direct expense JSON object (local convenience): ``{"amount": ...}``
    """
    if isinstance(node_input, types.Content):
        text_parts = [p.text for p in (node_input.parts or []) if p.text]
        raw_text = "\n".join(text_parts).strip()
        if not raw_text:
            raise ValueError("Incoming event message is empty.")
        try:
            envelope = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Event payload is not valid JSON: {exc}") from exc
    elif isinstance(node_input, str):
        try:
            envelope = json.loads(node_input)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Event payload is not valid JSON: {exc}") from exc
    elif isinstance(node_input, dict):
        envelope = node_input
    else:
        raise ValueError(f"Unsupported event input type: {type(node_input).__name__}")

    if not isinstance(envelope, dict):
        raise ValueError("Event JSON must decode to an object.")

    # Unwrap Pub/Sub push envelope {"message": {"data": ...}} if present.
    if (
        "message" in envelope
        and isinstance(envelope["message"], dict)
        and "data" in envelope["message"]
    ):
        data_field = envelope["message"]["data"]
    elif "data" in envelope:
        data_field = envelope["data"]
    else:
        data_field = envelope

    if isinstance(data_field, dict):
        return data_field

    if isinstance(data_field, str):
        # First try plain JSON string (common in local testing).
        try:
            decoded = json.loads(data_field)
            if isinstance(decoded, dict):
                return decoded
        except json.JSONDecodeError:
            pass

        # Otherwise decode base64-encoded UTF-8 JSON (real Pub/Sub).
        padded = data_field.strip()
        remainder = len(padded) % 4
        if remainder:
            padded += "=" * (4 - remainder)
        try:
            decoded_bytes = base64.b64decode(padded, validate=True)
            decoded = json.loads(decoded_bytes.decode("utf-8"))
        except (binascii.Error, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                "Could not decode 'data' as plain JSON or base64-encoded JSON."
            ) from exc

        if not isinstance(decoded, dict):
            raise ValueError("Decoded 'data' payload must be a JSON object.")
        return decoded

    raise ValueError(
        f"Unsupported 'data' field type: {type(data_field).__name__}. "
        "Expected a JSON object or base64/JSON string."
    )


def parse_expense(ctx: Context, node_input: Any) -> Event:
    """Node 1: Decode the incoming JSON/Pub/Sub event into a typed ExpenseReport."""
    try:
        payload = _extract_raw_payload(node_input)
        expense = ExpenseReport.model_validate(payload)
    except (ValueError, ValidationError) as exc:
        error_info = {"status": "invalid_event", "error": str(exc)}
        return Event(output=error_info, route="invalid")

    expense_dict = expense.model_dump()
    return Event(
        output=expense_dict,
        route="valid",
        state={"expense": expense_dict},
    )


def handle_invalid_event(ctx: Context, node_input: dict[str, Any]) -> Iterator[Event]:
    """Terminal error node for malformed or incomplete expense events."""
    error_msg = node_input.get("error", "Unknown validation error.")
    yield Event(
        message=(
            "Unable to process expense event. "
            "Expected JSON with a 'data' payload (plain JSON or base64) containing "
            "amount, submitter, category, description, and date.\n"
            f"Details: {error_msg}"
        )
    )
    yield Event(output=node_input)


def make_threshold_router(
    config: ExpenseWorkflowConfig = DEFAULT_CONFIG,
) -> Callable[[Context, ExpenseReport], Event]:
    """Creates the deterministic threshold-routing node bound to ``config``."""

    def route_by_threshold(ctx: Context, node_input: ExpenseReport) -> Event:
        """Node 2: Apply the dollar threshold rule in Python (no LLM involved)."""
        expense_dict = node_input.model_dump()
        if node_input.amount < config.auto_approve_threshold:
            return Event(output=expense_dict, route="auto_approve")
        return Event(output=expense_dict, route="needs_review")

    return route_by_threshold


def make_auto_approve_node(
    config: ExpenseWorkflowConfig = DEFAULT_CONFIG,
) -> Callable[[Context, ExpenseReport], Iterator[Event]]:
    """Creates the deterministic auto-approval node for under-threshold expenses."""

    def auto_approve(ctx: Context, node_input: ExpenseReport) -> Iterator[Event]:
        """Fast-path terminal node: auto-approve under-threshold expenses instantly."""
        outcome = ApprovalOutcome(
            expense=node_input,
            status="auto_approved",
            reviewer="system:auto_approve",
            reason=(
                f"Amount ${node_input.amount:,.2f} is under the "
                f"${config.auto_approve_threshold:,.2f} auto-approval threshold."
            ),
            risk_review=None,
            alert_id=None,
            recorded_at=datetime.now(UTC).isoformat(),
        )
        outcome_dict = outcome.model_dump()
        logger.info(
            "Auto-approved expense %s ($%.2f by %s)",
            node_input.expense_id,
            node_input.amount,
            node_input.submitter,
        )
        yield Event(
            message=(
                f"Expense {node_input.expense_id} AUTO-APPROVED "
                f"(${node_input.amount:,.2f} by {node_input.submitter}, "
                f"category: {node_input.category}). "
                f"{outcome.reason}"
            )
        )
        yield Event(output=outcome_dict, state={"outcome": outcome_dict})

    return auto_approve


def security_checkpoint(ctx: Context, node_input: ExpenseReport) -> Event:
    """Node 3 (Security Gate): Scrub PII and block prompt injection before the LLM.

    1. Always scrubs SSNs and credit-card numbers from ``description`` first,
       replacing ``state["expense"]`` with the scrubbed copy so neither the
       model, nor logs, nor the human-approval payload ever sees raw PII.
    2. Checks the scrubbed description for prompt-injection instructions:
       - Detected -> routes ``"security_escalation"`` straight to human review
         (skipping ``risk_reviewer`` completely) and flags a security event.
       - Clean -> routes ``"clean"`` onward to ``risk_reviewer``.
    """
    scrub_result = scrub_pii(node_input.description)
    scrubbed_expense = node_input.model_copy(
        update={"description": scrub_result.scrubbed_text}
    )
    injection_result = detect_prompt_injection(scrub_result.scrubbed_text)

    security_report = SecurityReport(
        redacted_categories=list(scrub_result.redacted_categories),
        injection_detected=injection_result.detected,
        matched_injection_rules=list(injection_result.matched_rules),
        security_event=injection_result.detected,
    )

    scrubbed_dict = scrubbed_expense.model_dump()
    report_dict = security_report.model_dump()

    if security_report.redacted_categories:
        logger.info(
            "Scrubbed PII categories %s from expense %s before downstream processing.",
            security_report.redacted_categories,
            scrubbed_expense.expense_id,
        )

    if injection_result.detected:
        logger.warning(
            "SECURITY EVENT: Prompt injection detected in expense %s (rules=%s); "
            "bypassing LLM reviewer and escalating directly to human approval.",
            scrubbed_expense.expense_id,
            security_report.matched_injection_rules,
        )
        return Event(
            output=scrubbed_dict,
            route="security_escalation",
            state={
                "expense": scrubbed_dict,
                "security_report": report_dict,
            },
        )

    return Event(
        output=scrubbed_dict,
        route="clean",
        state={
            "expense": scrubbed_dict,
            "security_report": report_dict,
        },
    )


def make_raise_alert_node(
    config: ExpenseWorkflowConfig = DEFAULT_CONFIG,
) -> Callable[[Context, RiskReview, ExpenseReport, SecurityReport], Iterator[Event]]:
    """Creates the alert node that packages the LLM's risk review for human sign-off."""

    def raise_alert(
        ctx: Context,
        node_input: RiskReview,
        expense: ExpenseReport,
        security_report: SecurityReport | None = None,
    ) -> Iterator[Event]:
        """Node 5a: Raise a structured alert after the LLM finishes risk review."""
        sec_report = security_report or SecurityReport()
        alert = ApprovalAlert(
            expense=expense,
            threshold=config.auto_approve_threshold,
            risk_review=node_input,
            security_event=False,
            security_report=sec_report,
            created_at=datetime.now(UTC).isoformat(),
        )
        alert_dict = alert.model_dump()
        factors_text = (
            "; ".join(node_input.risk_factors)
            if node_input.risk_factors
            else "None flagged"
        )
        redacted_line = (
            f"\nRedacted PII categories: {', '.join(sec_report.redacted_categories)}"
            if sec_report.redacted_categories
            else ""
        )
        logger.warning(
            "EXPENSE ALERT %s: %s ($%.2f by %s) | risk=%s | redacted_pii=%s | factors=%s",
            alert.alert_id,
            expense.expense_id,
            expense.amount,
            expense.submitter,
            node_input.risk_level,
            sec_report.redacted_categories,
            factors_text,
        )
        yield Event(
            message=(
                f"[ALERT {alert.alert_id}] High-value expense {expense.expense_id} "
                f"(${expense.amount:,.2f} >= ${config.auto_approve_threshold:,.2f}) "
                f"submitted by {expense.submitter} ({expense.category}, {expense.date}).\n"
                f"Description: {expense.description}\n"
                f"Risk level: {node_input.risk_level.upper()} | "
                f"Recommended: {node_input.recommended_action}\n"
                f"Risk factors: {factors_text}\n"
                f"Summary: {node_input.summary}"
                f"{redacted_line}"
            )
        )
        yield Event(
            output=alert_dict,
            state={
                "alert": alert_dict,
                "risk_review": node_input.model_dump(),
            },
        )

    return raise_alert


def make_raise_security_alert_node(
    config: ExpenseWorkflowConfig = DEFAULT_CONFIG,
) -> Callable[[Context, ExpenseReport, SecurityReport], Iterator[Event]]:
    """Creates the security-escalation alert node when prompt injection is blocked."""

    def raise_security_alert(
        ctx: Context,
        node_input: ExpenseReport,
        security_report: SecurityReport,
    ) -> Iterator[Event]:
        """Node 5b: Flag prompt injection as a security event without invoking the LLM."""
        alert = ApprovalAlert(
            expense=node_input,
            threshold=config.auto_approve_threshold,
            risk_review=None,
            security_event=True,
            security_report=security_report,
            created_at=datetime.now(UTC).isoformat(),
        )
        alert_dict = alert.model_dump()
        rules_text = ", ".join(security_report.matched_injection_rules) or "unknown"
        redacted_line = (
            f"\nRedacted PII categories: {', '.join(security_report.redacted_categories)}"
            if security_report.redacted_categories
            else ""
        )
        logger.warning(
            "SECURITY ALERT %s: Prompt injection blocked for %s ($%.2f by %s) | "
            "rules=%s | redacted_pii=%s",
            alert.alert_id,
            node_input.expense_id,
            node_input.amount,
            node_input.submitter,
            security_report.matched_injection_rules,
            security_report.redacted_categories,
        )
        yield Event(
            message=(
                f"[SECURITY EVENT | ALERT {alert.alert_id}] Suspected prompt injection "
                f"detected in expense {node_input.expense_id} "
                f"(${node_input.amount:,.2f} by {node_input.submitter}, "
                f"{node_input.category}, {node_input.date}).\n"
                "LLM risk review was BYPASSED; escalating directly to human review.\n"
                f"Triggered rules: {rules_text}\n"
                f"Sanitized description: {node_input.description}"
                f"{redacted_line}"
            )
        )
        yield Event(output=alert_dict, state={"alert": alert_dict})

    return raise_security_alert


def request_human_approval(
    ctx: Context, node_input: ApprovalAlert
) -> Iterator[RequestInput]:
    """Node 6 (HITL): Pause the workflow via RequestInput until a human decides.

    Receives the already-scrubbed ``ApprovalAlert`` from either ``raise_alert``
    (normal high-value path) or ``raise_security_alert`` (prompt-injection
    escalation path). Because function nodes default to ``rerun_on_resume=False``,
    the human's reply becomes this node's output and flows straight into
    ``record_decision``.
    """
    expense = node_input.expense
    if node_input.security_event:
        header = (
            f"[SECURITY EVENT] Manual review required for expense {expense.expense_id} "
            f"(${expense.amount:,.2f} by {expense.submitter}). "
            "Prompt injection detected — LLM reviewer was bypassed."
        )
    else:
        risk_label = (
            node_input.risk_review.risk_level.upper()
            if node_input.risk_review
            else "UNSCORED"
        )
        header = (
            f"Approval required for expense {expense.expense_id} "
            f"(${expense.amount:,.2f} by {expense.submitter}, risk: {risk_label})."
        )

    yield RequestInput(
        interrupt_id=f"expense_approval:{expense.expense_id}",
        message=(
            f"{header} Respond with decision='approved' or decision='rejected' "
            "(plus optional reviewer and notes)."
        ),
        payload=node_input.model_dump(),
        response_schema=HumanDecision,
    )


def _normalize_human_decision(raw_reply: Any) -> HumanDecision:
    """Normalizes structured or shorthand human resume replies into HumanDecision."""
    if isinstance(raw_reply, HumanDecision):
        return raw_reply

    if isinstance(raw_reply, dict):
        if "decision" in raw_reply:
            raw_val = str(raw_reply["decision"]).strip().lower()
            normalized = (
                "approved"
                if raw_val in {"approve", "approved", "yes", "true"}
                else "rejected"
            )
            return HumanDecision(
                decision=normalized,
                reviewer=str(raw_reply.get("reviewer") or "human_approver"),
                notes=str(raw_reply.get("notes") or ""),
            )
        if "approved" in raw_reply:
            return HumanDecision(
                decision="approved" if bool(raw_reply["approved"]) else "rejected",
                reviewer=str(raw_reply.get("reviewer") or "human_approver"),
                notes=str(raw_reply.get("notes") or ""),
            )

    text = str(raw_reply).strip().lower()
    is_approved = text in {"approve", "approved", "yes", "y", "true"}
    return HumanDecision(
        decision="approved" if is_approved else "rejected",
        notes="" if is_approved else f"Raw reply: {raw_reply}",
    )


def record_decision(
    ctx: Context,
    node_input: Any,
    expense: ExpenseReport,
    alert: ApprovalAlert,
) -> Iterator[Event]:
    """Node 7: Persist and emit the final human approval/rejection outcome."""
    human_decision = _normalize_human_decision(node_input)
    if human_decision.notes.strip():
        reason = human_decision.notes.strip()
    elif alert.security_event:
        reason = (
            f"Human reviewer {human_decision.decision} following security escalation "
            f"(rules: {', '.join(alert.security_report.matched_injection_rules)})."
        )
    else:
        risk_label = alert.risk_review.risk_level if alert.risk_review else "unscored"
        reason = f"Human reviewer {human_decision.decision} after {risk_label} risk review."

    outcome = ApprovalOutcome(
        expense=expense,
        status=human_decision.decision,
        reviewer=human_decision.reviewer,
        reason=reason,
        risk_review=alert.risk_review,
        security_event=alert.security_event,
        redacted_pii_categories=list(alert.security_report.redacted_categories),
        security_report=alert.security_report,
        alert_id=alert.alert_id,
        recorded_at=datetime.now(UTC).isoformat(),
    )
    outcome_dict = outcome.model_dump()
    logger.info(
        "Recorded human decision for %s: %s by %s (security_event=%s, redacted_pii=%s)",
        expense.expense_id,
        outcome.status,
        outcome.reviewer,
        outcome.security_event,
        outcome.redacted_pii_categories,
    )
    security_tag = " [SECURITY EVENT]" if outcome.security_event else ""
    yield Event(
        message=(
            f"Expense {expense.expense_id} {outcome.status.upper()}{security_tag} "
            f"by {outcome.reviewer} (${expense.amount:,.2f}). "
            f"Reason: {outcome.reason}"
        )
    )
    yield Event(output=outcome_dict, state={"outcome": outcome_dict})
