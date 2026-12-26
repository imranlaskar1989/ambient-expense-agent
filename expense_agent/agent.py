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

"""ADK 2.0 graph Workflow definition for the ambient expense-approval agent."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncGenerator
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.apps import App, ResumabilityConfig
from google.adk.events.event import Event
from google.adk.models import Gemini
from google.adk.workflow import START, BaseNode, Node, Workflow, node
from google.genai import types
from pydantic import ValidationError

from .config import DEFAULT_CONFIG, ExpenseWorkflowConfig, format_amount
from .models import RiskReview
from .nodes import (
    handle_invalid_event,
    make_auto_approve_node,
    make_raise_alert_node,
    make_raise_security_alert_node,
    make_threshold_router,
    parse_expense,
    record_decision,
    request_human_approval,
)

logger = logging.getLogger(__name__)

RISK_REVIEW_INSTRUCTION = """You are a corporate expense risk reviewer for an Indian company whose main currency is Indian Rupees (INR / ₹).

You receive a single expense claim (amount, currency, submitter, category,
description, date) that requires manager review—either because it meets or
exceeds the INR auto-approval limit or because it is in a foreign currency.
Private numbers and attack text have already been screened in code.

Your ONLY job is to assess risk factors for the human manager:
- Identify concrete risk signals (e.g., vague or missing business justification,
  unusually high amount for the category, weekend/holiday timing, foreign
  currency conversion risk, personal or non-business items, split-expense
  patterns, or policy red flags).
- Assign an overall risk_level ("low", "medium", or "high").
- Provide a concise summary and an advisory recommended_action ("approve",
  "reject", or "request_more_info").

Do not attempt to approve or reject the expense yourself—a signed-in manager
will make the final decision after seeing your assessment."""


def create_risk_reviewer(
    config: ExpenseWorkflowConfig = DEFAULT_CONFIG,
) -> LlmAgent:
    """Builds the single-turn LLM node that evaluates risk on claims needing review."""
    return LlmAgent(
        name="risk_reviewer_llm",
        model=Gemini(
            model=config.model,
            retry_options=types.HttpRetryOptions(attempts=3),
        ),
        instruction=RISK_REVIEW_INSTRUCTION,
        output_schema=RiskReview,
        output_key="risk_review",
    )


def _extract_risk_review(event: Any) -> RiskReview | None:
    """Attempts to extract a validated RiskReview from an ADK event."""
    if not isinstance(event, Event):
        return None
    candidates: list[Any] = []
    if event.output is not None:
        candidates.append(event.output)
    if event.actions and event.actions.state_delta:
        if "risk_review" in event.actions.state_delta:
            candidates.append(event.actions.state_delta["risk_review"])
    if event.content and event.content.parts:
        for part in event.content.parts:
            if getattr(part, "text", None):
                try:
                    candidates.append(json.loads(part.text))
                except (json.JSONDecodeError, TypeError):
                    pass

    for candidate in candidates:
        if isinstance(candidate, RiskReview):
            return candidate
        if isinstance(candidate, dict) and "risk_level" in candidate:
            try:
                return RiskReview.model_validate(candidate)
            except ValidationError:
                continue
    return None


class ResilientRiskReviewer(Node):
    """Runs the real Gemini LlmAgent and falls back cleanly if Gemini fails.

    If Gemini raises an error (network issue, quota, auth failure, timeout, or
    unusable response), this node catches it and forwards the claim to the
    manager marked ``"not reviewed by AI"`` instead of crashing the workflow.
    """

    reviewer: BaseNode
    rerun_on_resume: bool = False

    async def run_node_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
        parsed_review: RiskReview | None = None
        had_error = False

        try:
            async for event in self.reviewer.run(ctx=ctx, node_input=node_input):
                if isinstance(event, Event) and (
                    getattr(event, "error_code", None)
                    or getattr(event, "error_message", None)
                ):
                    had_error = True
                    logger.warning(
                        "Gemini returned model error (%s: %s); falling back to manual manager review.",
                        getattr(event, "error_code", None),
                        getattr(event, "error_message", None),
                    )
                    continue

                extracted = _extract_risk_review(event)
                if extracted is not None:
                    parsed_review = extracted
        except Exception as exc:
            had_error = True
            logger.warning(
                "Gemini risk review failed (%s: %s); sending claim to manager marked 'not reviewed by AI'.",
                type(exc).__name__,
                exc,
            )

        if not had_error and parsed_review is not None:
            review_dict = parsed_review.model_dump()
            result = {
                "ai_reviewed": True,
                "ai_review_note": None,
                "risk_review": review_dict,
            }
            yield Event(
                output=result,
                state={
                    "risk_review": review_dict,
                    "ai_reviewed": True,
                    "ai_review_note": None,
                },
            )
            return

        fallback = {
            "ai_reviewed": False,
            "ai_review_note": "not reviewed by AI",
            "risk_review": None,
        }
        yield Event(
            message="Gemini AI review could not complete; forwarding claim to manager marked 'not reviewed by AI'.",
            output=fallback,
            state=fallback,
        )


def build_expense_workflow(
    *,
    name: str = "expense_agent",
    config: ExpenseWorkflowConfig = DEFAULT_CONFIG,
    risk_reviewer_node: Any | None = None,
) -> Workflow:
    """Wires the ADK 2.0 graph Workflow for ambient expense approval.

    Graph topology:
        START
          -> parse_expense  (PII scrub + attack-text check on EVERY field + strict date/future-date validation)
             ├── "invalid"             -> handle_invalid_event
             ├── "security_escalation" -> raise_security_alert -> request_human_approval -> record_decision
             └── "valid"               -> route_by_threshold (non-INR -> needs_review; INR < ₹2,000 -> auto_approve)
                                          ├── "auto_approve" -> auto_approve
                                          └── "needs_review" -> risk_reviewer (with "not reviewed by AI" fallback)
                                                                -> raise_alert -> request_human_approval -> record_decision
    """
    route_by_threshold = make_threshold_router(config)
    auto_approve = make_auto_approve_node(config)
    raise_alert = make_raise_alert_node(config)
    raise_security_alert = make_raise_security_alert_node(config)

    inner_reviewer = node(risk_reviewer_node or create_risk_reviewer(config))
    reviewer = ResilientRiskReviewer(
        name="risk_reviewer",
        reviewer=inner_reviewer,
    )

    formatted_limit = format_amount(
        config.auto_approve_threshold, config.default_currency
    )

    return Workflow(
        name=name,
        description=(
            "Expense-approval workflow: auto-approves clean INR claims under "
            f"{formatted_limit} in code, routes non-INR claims and claims at or "
            "above the limit to manager review, scrubs Aadhaar/PAN/SSN/card "
            "numbers, checks every field for attack text, and falls back to "
            "'not reviewed by AI' if Gemini fails."
        ),
        edges=[
            (
                START,
                parse_expense,
                {
                    "valid": route_by_threshold,
                    "invalid": handle_invalid_event,
                    "security_escalation": raise_security_alert,
                },
            ),
            (
                route_by_threshold,
                {
                    "auto_approve": auto_approve,
                    "needs_review": reviewer,
                },
            ),
            (reviewer, raise_alert, request_human_approval, record_decision),
            (raise_security_alert, request_human_approval),
        ],
    )


root_agent = build_expense_workflow(name="expense_agent")

# ResumabilityConfig(is_resumable=True) is required so ADK persists workflow
# state when request_human_approval yields RequestInput and resumes cleanly.
app = App(
    name="expense_agent",
    root_agent=root_agent,
    resumability_config=ResumabilityConfig(is_resumable=True),
)
