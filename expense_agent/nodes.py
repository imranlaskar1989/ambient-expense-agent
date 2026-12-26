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

All payload decoding, private-number scrubbing, attack-text checks (across
every field and every claim size), strict date validation, INR/threshold/7-day
rolling limit/receipt-mismatch routing, alerting, HITL pausing, and outcome
recording stay in Python code.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
from collections.abc import Callable, Iterator
from datetime import UTC, date, datetime
from typing import Any

from google.adk.agents.context import Context
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.genai import types
from pydantic import ValidationError

from .config import DEFAULT_CONFIG, ExpenseWorkflowConfig, format_amount
from .models import (
    ApprovalAlert,
    ApprovalOutcome,
    ExpenseReport,
    HumanDecision,
    RiskReview,
    SecurityReport,
    current_ist_date,
    validate_expense_date,
)
from .policy import lookup_policy_for_category
from .security import (
    detect_prompt_injection_in_payload,
    sanitize_expense_dict,
)

MAX_BILL_AGE_DAYS = 60

logger = logging.getLogger(__name__)


def _extract_raw_payload(node_input: Any) -> dict[str, Any]:
    """Unwraps an incoming ADK Content/str/dict event and decodes its 'data' field."""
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
        try:
            decoded = json.loads(data_field)
            if isinstance(decoded, dict):
                return decoded
        except json.JSONDecodeError:
            pass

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
    """Node 1: Decode, scrub PII, scan EVERY field (and receipt) for attack text, validate date."""
    try:
        raw_payload = _extract_raw_payload(node_input)
    except ValueError as exc:
        return Event(
            output={"status": "invalid_event", "error": str(exc)},
            route="invalid",
        )

    receipt_info = raw_payload.get("_receipt_info")
    pre_steps: list[str] = list(raw_payload.get("_pre_ai_steps") or [])

    cleaned_payload, redacted_categories = sanitize_expense_dict(raw_payload)
    if redacted_categories:
        logger.info(
            "Scrubbed PII categories %s from expense payload.",
            redacted_categories,
        )

    # Check EVERY string field for attack text BEFORE threshold routing and
    # BEFORE rejecting date formatting, so attack text hidden in category,
    # date, shop, or a small claim is always caught and sent to a manager.
    injection_result = detect_prompt_injection_in_payload(cleaned_payload)
    matched_rules = list(injection_result.matched_rules)
    matched_fields = list(injection_result.matched_fields)

    # Also check whether an uploaded receipt photo contained suspicious instructions.
    if isinstance(receipt_info, dict) and receipt_info.get("security_alert"):
        if "receipt_photo" not in matched_fields:
            matched_fields.append("receipt_photo")
        for rule in receipt_info.get("matched_injection_rules") or []:
            if rule not in matched_rules:
                matched_rules.append(rule)

    model_payload = {
        k: v for k, v in cleaned_payload.items() if not k.startswith("_")
    }

    try:
        expense = ExpenseReport.model_validate(model_payload)
    except ValidationError as exc:
        return Event(
            output={"status": "invalid_event", "error": str(exc)},
            route="invalid",
        )

    has_injection = bool(matched_rules)
    security_report = SecurityReport(
        redacted_categories=list(redacted_categories),
        injection_detected=has_injection,
        matched_injection_rules=matched_rules,
        matched_injection_fields=matched_fields,
        security_event=has_injection,
    )
    expense_dict = expense.model_dump()
    report_dict = security_report.model_dump()

    base_state: dict[str, Any] = {
        "expense": expense_dict,
        "security_report": report_dict,
        "receipt_info": receipt_info if isinstance(receipt_info, dict) else None,
        "ai_steps": pre_steps,
    }

    if has_injection:
        logger.warning(
            "SECURITY EVENT: Attack text detected in expense %s (fields=%s, rules=%s); "
            "bypassing Gemini and escalating directly to manager review.",
            expense.expense_id,
            security_report.matched_injection_fields,
            security_report.matched_injection_rules,
        )
        base_state["ai_steps"] = [
            *pre_steps,
            f"Security check flagged suspicious instructions in {', '.join(matched_fields)}; skipped AI review and sent directly to a manager.",
        ]
        return Event(
            output=expense_dict,
            route="security_escalation",
            state=base_state,
        )

    try:
        validated_date = validate_expense_date(expense.date)
    except ValueError as exc:
        return Event(
            output={"status": "invalid_event", "error": str(exc)},
            route="invalid",
        )

    if validated_date != expense.date:
        expense = expense.model_copy(update={"date": validated_date})
        expense_dict = expense.model_dump()
        base_state["expense"] = expense_dict

    return Event(
        output=expense_dict,
        route="valid",
        state=base_state,
    )


def handle_invalid_event(ctx: Context, node_input: dict[str, Any]) -> Iterator[Event]:
    """Terminal error node for malformed, invalid-date, or future-date expense claims."""
    error_msg = node_input.get("error", "Unknown validation error.")
    yield Event(
        message=(
            "Unable to process expense claim. "
            "Please provide a valid amount, category, description, currency, and "
            "a real date in YYYY-MM-DD format (not in the future).\n"
            f"Details: {error_msg}"
        )
    )
    yield Event(output=node_input, state={"outcome": node_input})


def make_threshold_router(
    config: ExpenseWorkflowConfig = DEFAULT_CONFIG,
    expense_store: Any | None = None,
) -> Callable[[Context, ExpenseReport, dict[str, Any] | None, list[str] | None], Event]:
    """Creates the deterministic policy-routing node bound to ``config`` and ``expense_store``."""

    def route_by_threshold(
        ctx: Context,
        node_input: ExpenseReport,
        receipt_info: dict[str, Any] | None = None,
        ai_steps: list[str] | None = None,
    ) -> Event:
        """Node 2: Enforce all deterministic money & policy rules in Python (no LLM).

        Routes to manager review when ANY of these hold:
          1. Reused receipt photo (same photo hash from anyone).
          2. Duplicate bill (same person, amount, date, and shop).
          3. Receipt mismatch (amount, currency, date, shop) or unreadable receipt.
          4. Foreign currency (not INR), whatever the amount.
          5. Bill older than 60 days.
          6. Missing receipt when policy.py requires one for that category.
          7. Single INR claim >= ₹2,000.
          8. Small INR claims adding up to > ₹2,000 within 7 days (by bill date OR submission day).
        """
        expense_dict = node_input.model_dump()
        steps = list(ai_steps or [])
        currency = node_input.currency.upper()
        default_currency = config.default_currency.upper()

        # 1. Reused receipt photo from ANYONE (including previously rejected) -> send to manager.
        if expense_store is not None and isinstance(receipt_info, dict):
            r_hash = str(receipt_info.get("receipt_hash") or "").strip()
            if r_hash:
                dup_photo = expense_store.find_duplicate_receipt_hash(
                    r_hash, exclude_expense_id=node_input.expense_id
                )
                if dup_photo is not None:
                    was_rejected = str(dup_photo.get("status") or "").strip().lower() == "rejected"
                    same_submitter = (
                        str(dup_photo.get("submitter") or "").strip().lower()
                        == node_input.submitter.strip().lower()
                    )
                    if was_rejected:
                        manager_reason = (
                            f"Reused receipt photo (rejected before): this exact receipt photo was already used on "
                            f"claim {dup_photo['expense_id']} (submitted by {dup_photo['submitter']}), "
                            "which was rejected before."
                        )
                        employee_reason = (
                            f"Reused receipt photo (rejected before): this receipt photo matches your earlier claim "
                            f"{dup_photo['expense_id']}, which was rejected before."
                            if same_submitter
                            else "Reused receipt photo (rejected before): this receipt photo matches a claim "
                            "that was rejected before and has been sent to a manager for review."
                        )
                    else:
                        manager_reason = (
                            f"Reused receipt photo: this exact receipt photo was already used on "
                            f"claim {dup_photo['expense_id']} (submitted by {dup_photo['submitter']})."
                        )
                        employee_reason = (
                            f"Reused receipt photo: you already used this receipt photo on your earlier claim "
                            f"{dup_photo['expense_id']}."
                            if same_submitter
                            else "Reused receipt photo: this receipt photo was already used on another claim "
                            "and has been sent to a manager for review."
                        )
                    steps.append(f"Duplicate photo check: {manager_reason}")
                    return Event(
                        output=expense_dict,
                        route="needs_review",
                        state={
                            "review_reason": manager_reason,
                            "employee_review_reason": employee_reason,
                            "ai_steps": steps,
                        },
                    )

        # 2. Same bill sent twice (including previously rejected) -> send to manager.
        if expense_store is not None:
            dup_bill = expense_store.find_duplicate_bill(
                submitter_email=node_input.submitter,
                amount=node_input.amount,
                bill_date=node_input.date,
                shop=node_input.shop,
                exclude_expense_id=node_input.expense_id,
            )
            if dup_bill is not None:
                shop_label = node_input.shop or "same vendor"
                was_rejected = str(dup_bill.get("status") or "").strip().lower() == "rejected"
                if was_rejected:
                    reason = (
                        f"Previously rejected bill: matches your earlier claim {dup_bill['expense_id']} "
                        f"for {format_amount(node_input.amount, currency)} on {node_input.date} ({shop_label}), "
                        "which was rejected before."
                    )
                else:
                    reason = (
                        f"Possible duplicate bill: matches your earlier claim {dup_bill['expense_id']} "
                        f"for {format_amount(node_input.amount, currency)} on {node_input.date} ({shop_label})."
                    )
                steps.append(f"Duplicate bill check: {reason}")
                return Event(
                    output=expense_dict,
                    route="needs_review",
                    state={
                        "review_reason": reason,
                        "employee_review_reason": reason,
                        "ai_steps": steps,
                    },
                )

        # 3. Receipt mismatch (amount, currency, date, shop) or unreadable receipt -> send to manager.
        if isinstance(receipt_info, dict):
            mismatches = receipt_info.get("mismatches") or []
            if mismatches or not receipt_info.get("ai_checked", True):
                reason = (
                    "Receipt did not match the claim: " + " ".join(mismatches)
                    if mismatches
                    else "Receipt could not be verified by AI; manager review required."
                )
                return Event(
                    output=expense_dict,
                    route="needs_review",
                    state={"review_reason": reason, "ai_steps": steps},
                )

        # 4. Any non-INR claim must go to a manager regardless of amount.
        if currency != default_currency:
            reason = (
                f"Non-{default_currency} currency ({currency}) requires manager review "
                "regardless of amount."
            )
            steps.append(
                f"Policy check: currency is {currency} (not INR), so routed to manager review."
            )
            return Event(
                output=expense_dict,
                route="needs_review",
                state={"review_reason": reason, "ai_steps": steps},
            )

        # 5. Bill older than 60 days -> send to manager.
        try:
            bill_dt = date.fromisoformat(node_input.date.strip())
            age_days = (current_ist_date() - bill_dt).days
            if age_days > MAX_BILL_AGE_DAYS:
                reason = (
                    f"Old bill: expense date {node_input.date} is {age_days} days old "
                    f"(older than the {MAX_BILL_AGE_DAYS}-day limit)."
                )
                steps.append(f"Bill age check: {reason}")
                return Event(
                    output=expense_dict,
                    route="needs_review",
                    state={"review_reason": reason, "ai_steps": steps},
                )
        except ValueError:
            pass

        # 6. Missing receipt when policy.py says this category requires one -> send to manager.
        if receipt_info is None:
            cat_policy = lookup_policy_for_category(node_input.category)
            policy_section = (
                cat_policy
                if cat_policy.get("found")
                else (cat_policy.get("fallback_policy") or {})
            )
            req_above = policy_section.get("receipt_required_above_inr")
            cat_label = policy_section.get("label") or node_input.category
            if req_above is not None:
                req_limit = float(req_above)
                if req_limit == 0.0:
                    reason = (
                        f"Missing receipt: {cat_label} claims always require a receipt photo."
                    )
                    steps.append(f"Receipt policy check: {reason}")
                    return Event(
                        output=expense_dict,
                        route="needs_review",
                        state={"review_reason": reason, "ai_steps": steps},
                    )
                if node_input.amount > req_limit:
                    reason = (
                        f"Missing receipt: {cat_label} claims above "
                        f"{format_amount(req_limit, default_currency)} require a receipt photo."
                    )
                    steps.append(f"Receipt policy check: {reason}")
                    return Event(
                        output=expense_dict,
                        route="needs_review",
                        state={"review_reason": reason, "ai_steps": steps},
                    )

        # 7. Single claim meeting or exceeding the ₹2,000 limit goes to a manager.
        if node_input.amount >= config.auto_approve_threshold:
            reason = (
                f"Amount {format_amount(node_input.amount, currency)} meets or exceeds the "
                f"{format_amount(config.auto_approve_threshold, default_currency)} auto-approval limit."
            )
            steps.append(
                f"Policy check: amount {format_amount(node_input.amount, currency)} is at or above the "
                f"{format_amount(config.auto_approve_threshold, default_currency)} limit; sent to AI and manager review."
            )
            return Event(
                output=expense_dict,
                route="needs_review",
                state={"review_reason": reason, "ai_steps": steps},
            )

        # 8. 7-day rolling small-claim limit (by BOTH bill date AND submission day).
        if expense_store is not None:
            totals = expense_store.sum_small_inr_claims_within_7_days(
                node_input.submitter,
                reference_date=node_input.date,
                submission_date=current_ist_date(),
                threshold=config.auto_approve_threshold,
                exclude_expense_id=node_input.expense_id,
            )
            bill_combined = round(totals["bill_date_total"] + node_input.amount, 2)
            sub_combined = round(totals["submission_date_total"] + node_input.amount, 2)

            if bill_combined > config.auto_approve_threshold:
                reason = (
                    f"7-day small-claim total by bill date is {format_amount(bill_combined, default_currency)} "
                    f"({format_amount(totals['bill_date_total'], default_currency)} from "
                    f"{len(totals['bill_date_claims'])} earlier claim(s) + "
                    f"{format_amount(node_input.amount, default_currency)} this claim), "
                    f"exceeding the {format_amount(config.auto_approve_threshold, default_currency)} 7-day limit."
                )
                steps.append(f"7-day rolling check (bill date): {reason}")
                return Event(
                    output=expense_dict,
                    route="needs_review",
                    state={"review_reason": reason, "ai_steps": steps},
                )

            if sub_combined > config.auto_approve_threshold:
                reason = (
                    f"7-day small-claim total by submission day is {format_amount(sub_combined, default_currency)} "
                    f"({format_amount(totals['submission_date_total'], default_currency)} from "
                    f"{len(totals['submission_date_claims'])} earlier claim(s) + "
                    f"{format_amount(node_input.amount, default_currency)} this claim), "
                    f"exceeding the {format_amount(config.auto_approve_threshold, default_currency)} 7-day limit."
                )
                steps.append(f"7-day rolling check (submission day): {reason}")
                return Event(
                    output=expense_dict,
                    route="needs_review",
                    state={"review_reason": reason, "ai_steps": steps},
                )

        return Event(output=expense_dict, route="auto_approve", state={"ai_steps": steps})

    return route_by_threshold


def make_auto_approve_node(
    config: ExpenseWorkflowConfig = DEFAULT_CONFIG,
) -> Callable[
    [Context, ExpenseReport, SecurityReport | None, dict[str, Any] | None, list[str] | None],
    Iterator[Event],
]:
    """Creates the deterministic auto-approval node for under-limit INR claims."""

    def auto_approve(
        ctx: Context,
        node_input: ExpenseReport,
        security_report: SecurityReport | None = None,
        receipt_info: dict[str, Any] | None = None,
        ai_steps: list[str] | None = None,
    ) -> Iterator[Event]:
        """Fast-path terminal node: auto-approve clean INR claims under ₹2,000 instantly."""
        sec_report = security_report or SecurityReport()
        steps = list(ai_steps or [])
        formatted_amount = format_amount(node_input.amount, node_input.currency)
        formatted_limit = format_amount(
            config.auto_approve_threshold, config.default_currency
        )
        steps.append(
            f"Auto-approved: clean INR claim ({formatted_amount}) under {formatted_limit} and within the 7-day limit."
        )
        outcome = ApprovalOutcome(
            expense=node_input,
            status="auto_approved",
            reviewer="system:auto_approve",
            reason=(
                f"Amount {formatted_amount} is under the "
                f"{formatted_limit} auto-approval limit."
            ),
            risk_review=None,
            ai_reviewed=False,
            ai_review_note=None,
            ai_steps=steps,
            receipt_info=receipt_info,
            redacted_pii_categories=list(sec_report.redacted_categories),
            security_report=sec_report,
            alert_id=None,
            recorded_at=datetime.now(UTC).isoformat(),
        )
        outcome_dict = outcome.model_dump()
        logger.info(
            "Auto-approved expense %s (%s by %s, redacted_pii=%s)",
            node_input.expense_id,
            formatted_amount,
            node_input.submitter,
            outcome.redacted_pii_categories,
        )
        yield Event(
            message=(
                f"Expense {node_input.expense_id} AUTO-APPROVED "
                f"({formatted_amount} by {node_input.submitter}, "
                f"category: {node_input.category}). "
                f"{outcome.reason}"
            )
        )
        yield Event(output=outcome_dict, state={"outcome": outcome_dict, "ai_steps": steps})

    return auto_approve


def make_raise_alert_node(
    config: ExpenseWorkflowConfig = DEFAULT_CONFIG,
) -> Callable[
    [
        Context,
        Any,
        ExpenseReport,
        SecurityReport | None,
        str | None,
        str | None,
        dict[str, Any] | None,
        list[str] | None,
    ],
    Iterator[Event],
]:
    """Creates the alert node that packages AI risk review (or fallback) for manager sign-off."""

    def raise_alert(
        ctx: Context,
        node_input: Any,
        expense: ExpenseReport,
        security_report: SecurityReport | None = None,
        review_reason: str | None = None,
        employee_review_reason: str | None = None,
        receipt_info: dict[str, Any] | None = None,
        ai_steps: list[str] | None = None,
    ) -> Iterator[Event]:
        """Node 4a: Raise a structured alert after AI risk review (or Gemini failure fallback)."""
        sec_report = security_report or SecurityReport()
        steps = list(ai_steps or [])

        ai_reviewed = True
        ai_review_note: str | None = None
        risk_review: RiskReview | None = None

        if isinstance(node_input, RiskReview):
            risk_review = node_input
        elif isinstance(node_input, dict):
            for step in node_input.get("ai_steps") or []:
                if isinstance(step, str) and step not in steps:
                    steps.append(step)
            if "ai_reviewed" in node_input:
                ai_reviewed = bool(node_input["ai_reviewed"])
                ai_review_note = node_input.get("ai_review_note")
                raw_rr = node_input.get("risk_review")
                if isinstance(raw_rr, RiskReview):
                    risk_review = raw_rr
                elif isinstance(raw_rr, dict):
                    risk_review = RiskReview.model_validate(raw_rr)
            elif "risk_level" in node_input:
                risk_review = RiskReview.model_validate(node_input)
            else:
                ai_reviewed = False
                ai_review_note = "not reviewed by AI"
        else:
            ai_reviewed = False
            ai_review_note = "not reviewed by AI"

        if not ai_reviewed and not ai_review_note:
            ai_review_note = "not reviewed by AI"

        formatted_amount = format_amount(expense.amount, expense.currency)
        formatted_limit = format_amount(
            config.auto_approve_threshold, config.default_currency
        )
        reason_line = (
            review_reason
            or f"Amount {formatted_amount} requires manager review (limit: {formatted_limit})."
        )

        alert = ApprovalAlert(
            expense=expense,
            threshold=config.auto_approve_threshold,
            risk_review=risk_review,
            ai_reviewed=ai_reviewed,
            ai_review_note=ai_review_note,
            review_reason=reason_line,
            employee_review_reason=employee_review_reason or reason_line,
            ai_steps=steps,
            receipt_info=receipt_info,
            security_event=False,
            security_report=sec_report,
            created_at=datetime.now(UTC).isoformat(),
        )
        alert_dict = alert.model_dump()

        redacted_line = (
            f"\nRedacted PII categories: {', '.join(sec_report.redacted_categories)}"
            if sec_report.redacted_categories
            else ""
        )

        if ai_reviewed and risk_review is not None:
            factors_text = (
                "; ".join(risk_review.risk_factors)
                if risk_review.risk_factors
                else "None flagged"
            )
            logger.warning(
                "EXPENSE ALERT %s: %s (%s by %s) | risk=%s | redacted_pii=%s | factors=%s",
                alert.alert_id,
                expense.expense_id,
                formatted_amount,
                expense.submitter,
                risk_review.risk_level,
                sec_report.redacted_categories,
                factors_text,
            )
            yield Event(
                message=(
                    f"[ALERT {alert.alert_id}] Expense {expense.expense_id} "
                    f"({formatted_amount}) submitted by {expense.submitter} "
                    f"({expense.category}, {expense.date}).\n"
                    f"Reason: {reason_line}\n"
                    f"Description: {expense.description}\n"
                    f"Risk level: {risk_review.risk_level.upper()} | "
                    f"Recommended: {risk_review.recommended_action}\n"
                    f"Risk factors: {factors_text}\n"
                    f"Summary: {risk_review.summary}"
                    f"{redacted_line}"
                )
            )
        else:
            logger.warning(
                "EXPENSE ALERT %s [NOT REVIEWED BY AI]: %s (%s by %s) | redacted_pii=%s",
                alert.alert_id,
                expense.expense_id,
                formatted_amount,
                expense.submitter,
                sec_report.redacted_categories,
            )
            yield Event(
                message=(
                    f"[ALERT {alert.alert_id} | NOT REVIEWED BY AI] Expense {expense.expense_id} "
                    f"({formatted_amount}) submitted by {expense.submitter} "
                    f"({expense.category}, {expense.date}).\n"
                    f"Reason: {reason_line}\n"
                    f"AI Status: {ai_review_note or 'not reviewed by AI'} "
                    "(Gemini could not review this claim; please inspect manually).\n"
                    f"Description: {expense.description}"
                    f"{redacted_line}"
                )
            )

        yield Event(
            output=alert_dict,
            state={
                "alert": alert_dict,
                "risk_review": risk_review.model_dump() if risk_review else None,
                "ai_reviewed": ai_reviewed,
                "ai_review_note": ai_review_note,
                "ai_steps": steps,
            },
        )

    return raise_alert


def make_raise_security_alert_node(
    config: ExpenseWorkflowConfig = DEFAULT_CONFIG,
) -> Callable[
    [Context, ExpenseReport, SecurityReport, dict[str, Any] | None, list[str] | None],
    Iterator[Event],
]:
    """Creates the security-escalation alert node when attack text is blocked."""

    def raise_security_alert(
        ctx: Context,
        node_input: ExpenseReport,
        security_report: SecurityReport,
        receipt_info: dict[str, Any] | None = None,
        ai_steps: list[str] | None = None,
    ) -> Iterator[Event]:
        """Node 4b: Flag attack text as a security event without invoking Gemini."""
        fields_text = ", ".join(security_report.matched_injection_fields) or "unknown"
        rules_text = ", ".join(security_report.matched_injection_rules) or "unknown"
        formatted_amount = format_amount(node_input.amount, node_input.currency)
        steps = list(ai_steps or [])

        alert = ApprovalAlert(
            expense=node_input,
            threshold=config.auto_approve_threshold,
            risk_review=None,
            ai_reviewed=False,
            ai_review_note="not reviewed by AI",
            review_reason=(
                f"Security alert: suspicious instructions detected in field(s): {fields_text}."
            ),
            employee_review_reason="Sent to a manager for security review.",
            ai_steps=steps,
            receipt_info=receipt_info,
            security_event=True,
            security_report=security_report,
            created_at=datetime.now(UTC).isoformat(),
        )
        alert_dict = alert.model_dump()
        redacted_line = (
            f"\nRedacted PII categories: {', '.join(security_report.redacted_categories)}"
            if security_report.redacted_categories
            else ""
        )
        logger.warning(
            "SECURITY ALERT %s: Attack text blocked for %s (%s by %s) | "
            "fields=%s | rules=%s | redacted_pii=%s",
            alert.alert_id,
            node_input.expense_id,
            formatted_amount,
            node_input.submitter,
            security_report.matched_injection_fields,
            security_report.matched_injection_rules,
            security_report.redacted_categories,
        )
        yield Event(
            message=(
                f"[SECURITY EVENT | ALERT {alert.alert_id}] Suspected attack text "
                f"detected in expense {node_input.expense_id} "
                f"({formatted_amount} by {node_input.submitter}, "
                f"{node_input.category}, {node_input.date}).\n"
                "Gemini AI review was BYPASSED (not reviewed by AI); "
                "escalating directly to manager review.\n"
                f"Flagged fields: {fields_text}\n"
                f"Triggered rules: {rules_text}\n"
                f"Sanitized description: {node_input.description}"
                f"{redacted_line}"
            )
        )
        yield Event(output=alert_dict, state={"alert": alert_dict, "ai_steps": steps})

    return raise_security_alert


def request_human_approval(
    ctx: Context, node_input: ApprovalAlert
) -> Iterator[RequestInput]:
    """Node 5 (HITL): Pause the workflow via RequestInput until a manager decides."""
    expense = node_input.expense
    formatted_amount = format_amount(expense.amount, expense.currency)

    if node_input.security_event:
        header = (
            f"[SECURITY EVENT] Manager review required for expense {expense.expense_id} "
            f"({formatted_amount} by {expense.submitter}). "
            "Suspicious attack text detected — not reviewed by AI."
        )
    elif not node_input.ai_reviewed:
        header = (
            f"[NOT REVIEWED BY AI] Manager review required for expense {expense.expense_id} "
            f"({formatted_amount} by {expense.submitter}). "
            "AI review was unavailable — not reviewed by AI."
        )
    else:
        risk_label = (
            node_input.risk_review.risk_level.upper()
            if node_input.risk_review
            else "UNSCORED"
        )
        header = (
            f"Manager approval required for expense {expense.expense_id} "
            f"({formatted_amount} by {expense.submitter}, risk: {risk_label})."
        )

    yield RequestInput(
        interrupt_id=f"expense_approval:{expense.expense_id}",
        message=(
            f"{header} Respond with decision='approved' or decision='rejected' "
            "(plus reviewer, reviewer_email, and optional notes)."
        ),
        payload=node_input.model_dump(),
        response_schema=HumanDecision,
    )


def _normalize_human_decision(raw_reply: Any) -> HumanDecision:
    """Normalizes structured manager resume replies into HumanDecision."""
    if isinstance(raw_reply, HumanDecision):
        return raw_reply

    if isinstance(raw_reply, dict):
        if "decision" in raw_reply:
            raw_val = str(raw_reply["decision"]).strip().lower()
            normalized = (
                "approved"
                if raw_val in {"approve", "approved"}
                else "rejected"
            )
            return HumanDecision(
                decision=normalized,
                reviewer=str(raw_reply.get("reviewer") or "human_approver"),
                reviewer_email=str(raw_reply.get("reviewer_email") or ""),
                notes=str(raw_reply.get("notes") or ""),
            )
        if "approved" in raw_reply:
            return HumanDecision(
                decision="approved" if bool(raw_reply["approved"]) else "rejected",
                reviewer=str(raw_reply.get("reviewer") or "human_approver"),
                reviewer_email=str(raw_reply.get("reviewer_email") or ""),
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
    """Node 6: Persist and emit the final manager approval/rejection outcome."""
    human_decision = _normalize_human_decision(node_input)

    # Defense-in-depth: check self-approval strictly by email, never by name.
    if (
        human_decision.decision == "approved"
        and human_decision.reviewer_email.strip()
        and human_decision.reviewer_email.strip().lower()
        == expense.submitter.strip().lower()
    ):
        raise PermissionError(
            "Self-approval is not allowed: reviewer email matches submitter email."
        )

    manager_notes = human_decision.notes.strip()
    if manager_notes:
        reason = manager_notes
    else:
        reason = f"Manager {human_decision.decision}."

    formatted_amount = format_amount(expense.amount, expense.currency)
    outcome = ApprovalOutcome(
        expense=expense,
        status=human_decision.decision,
        reviewer=human_decision.reviewer,
        reviewer_email=human_decision.reviewer_email,
        reason=reason,
        manager_notes=manager_notes,
        risk_review=alert.risk_review,
        ai_reviewed=alert.ai_reviewed,
        ai_review_note=alert.ai_review_note,
        ai_steps=list(alert.ai_steps),
        receipt_info=alert.receipt_info,
        security_event=alert.security_event,
        redacted_pii_categories=list(alert.security_report.redacted_categories),
        security_report=alert.security_report,
        alert_id=alert.alert_id,
        recorded_at=datetime.now(UTC).isoformat(),
    )
    outcome_dict = outcome.model_dump()
    logger.info(
        "Recorded manager decision for %s: %s by %s (ai_reviewed=%s, security_event=%s, redacted_pii=%s)",
        expense.expense_id,
        outcome.status,
        outcome.reviewer,
        outcome.ai_reviewed,
        outcome.security_event,
        outcome.redacted_pii_categories,
    )
    tags: list[str] = []
    if outcome.security_event:
        tags.append("[SECURITY EVENT]")
    if not outcome.ai_reviewed:
        tags.append("[NOT REVIEWED BY AI]")
    tag_prefix = f" {' '.join(tags)}" if tags else ""

    yield Event(
        message=(
            f"Expense {expense.expense_id} {outcome.status.upper()}{tag_prefix} "
            f"by {outcome.reviewer} ({formatted_amount}). "
            f"Reason: {outcome.reason}"
        )
    )
    yield Event(output=outcome_dict, state={"outcome": outcome_dict})
