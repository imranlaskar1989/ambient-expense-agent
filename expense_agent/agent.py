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

from typing import Any

from google.adk.agents import LlmAgent
from google.adk.apps import App, ResumabilityConfig
from google.adk.models import Gemini
from google.adk.workflow import START, Workflow
from google.genai import types

from .config import DEFAULT_CONFIG, ExpenseWorkflowConfig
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
    security_checkpoint,
)

RISK_REVIEW_INSTRUCTION = """You are a corporate expense risk reviewer.

You receive a single expense report (amount, submitter, category, description,
date) that has ALREADY exceeded the company's auto-approval threshold and
passed the security checkpoint.

Your ONLY job is to assess risk factors for a human approver:
- Identify concrete risk signals (e.g., vague or missing business justification,
  unusually high amount for the category, weekend/holiday timing, personal or
  non-business items, split-expense patterns, or policy red flags).
- Assign an overall risk_level ("low", "medium", or "high").
- Provide a concise summary and an advisory recommended_action ("approve",
  "reject", or "request_more_info").

Do not attempt to approve or reject the expense yourself—a human reviewer will
make the final decision after seeing your assessment."""


def create_risk_reviewer(
    config: ExpenseWorkflowConfig = DEFAULT_CONFIG,
) -> LlmAgent:
    """Builds the single-turn LLM node that evaluates risk on high-value expenses."""
    return LlmAgent(
        name="risk_reviewer",
        model=Gemini(
            model=config.model,
            retry_options=types.HttpRetryOptions(attempts=3),
        ),
        instruction=RISK_REVIEW_INSTRUCTION,
        output_schema=RiskReview,
        output_key="risk_review",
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
          -> parse_expense
             ├── "invalid"      -> handle_invalid_event
             └── "valid"        -> route_by_threshold
                                   ├── "auto_approve" -> auto_approve
                                   └── "needs_review" -> security_checkpoint
                                                         ├── "clean"               -> risk_reviewer -> raise_alert -> request_human_approval -> record_decision
                                                         └── "security_escalation" -> raise_security_alert ---------> request_human_approval -> record_decision
    """
    route_by_threshold = make_threshold_router(config)
    auto_approve = make_auto_approve_node(config)
    raise_alert = make_raise_alert_node(config)
    raise_security_alert = make_raise_security_alert_node(config)
    reviewer = risk_reviewer_node or create_risk_reviewer(config)

    return Workflow(
        name=name,
        description=(
            "Ambient expense-approval workflow: auto-approves expenses under "
            f"${config.auto_approve_threshold:,.2f} in code, scrubs PII and "
            "blocks prompt injection before LLM risk review, and pauses for "
            "human approval on high-value or security-flagged expenses."
        ),
        edges=[
            (
                START,
                parse_expense,
                {
                    "valid": route_by_threshold,
                    "invalid": handle_invalid_event,
                },
            ),
            (
                route_by_threshold,
                {
                    "auto_approve": auto_approve,
                    "needs_review": security_checkpoint,
                },
            ),
            (
                security_checkpoint,
                {
                    "clean": reviewer,
                    "security_escalation": raise_security_alert,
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
