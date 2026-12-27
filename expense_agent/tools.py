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

"""ADK tools available to the AI risk reviewer (Gemini chooses which to call)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from google.adk.tools import ToolContext

from .policy import lookup_policy_for_category


def create_reviewer_tools(expense_store: Any | None = None) -> list[Callable[..., Any]]:
    """Builds the two tools given to the AI risk reviewer.

    Security:
      ``get_submitter_recent_expenses`` NEVER accepts an email parameter from
      the AI. It reads the verified submitter email strictly from ADK's
      ``tool_context.state["expense"]["submitter"]`` so the model can only
      ever look up claims belonging to the person who sent the current claim.
    """

    def get_submitter_recent_expenses(
        days: int = 30,
        tool_context: ToolContext | None = None,
    ) -> dict[str, Any]:
        """Looks up recent expense claims submitted by the person who sent this claim.

        The submitter's email is automatically loaded from the verified login
        session—you only choose how many past days to look back.

        Args:
            days: Number of past days to look back (1 to 90, default 30).
        """
        expense_state = (
            tool_context.state.get("expense")
            if tool_context is not None and tool_context.state is not None
            else None
        ) or {}
        cleaned_email = str(expense_state.get("submitter") or "").strip().lower()
        current_expense_id = str(expense_state.get("expense_id") or "").strip() or None

        if not cleaned_email:
            return {
                "found": False,
                "message": "Could not identify the claim's submitter from session state.",
                "count": 0,
                "total_inr": 0.0,
                "claims": [],
            }

        try:
            lookback = max(1, min(int(days or 30), 90))
        except (TypeError, ValueError):
            lookback = 30  # the AI sent something that is not a number
        if expense_store is None:
            return {
                "found": False,
                "submitter_email": cleaned_email,
                "days": lookback,
                "count": 0,
                "total_inr": 0.0,
                "claims": [],
                "message": "No history database is attached in this environment.",
            }

        rows = expense_store.list_recent_by_submitter(
            cleaned_email,
            days=lookback,
            limit=20,
            exclude_expense_id=current_expense_id,
        )
        summaries = [
            {
                "expense_id": r["expense_id"],
                "amount": r["amount"],
                "currency": r["currency"],
                "category": r["category"],
                "shop": r.get("shop", ""),
                "date": r["date"],
                "status": r["status"],
                "description": r["description"],
            }
            for r in rows
        ]
        total_inr = round(
            sum(
                float(r["amount"])
                for r in rows
                if str(r.get("currency", "INR")).upper() == "INR"
                and r.get("status") != "rejected"
            ),
            2,
        )
        return {
            "found": bool(summaries),
            "submitter_email": cleaned_email,
            "days": lookback,
            "count": len(summaries),
            "total_inr": total_inr,
            "claims": summaries,
            "message": (
                f"Found {len(summaries)} recent claim(s) for {cleaned_email} in the last {lookback} days."
                if summaries
                else f"No recent claims found for {cleaned_email} in the last {lookback} days."
            ),
        }

    def lookup_expense_policy(category: str) -> dict[str, Any]:
        """Looks up the company expense policy and INR guidelines for a category.

        Use this tool to check category spending caps, receipt rules, and
        excluded items (such as alcohol or personal items) before rating risk.

        Args:
            category: Expense category name (e.g. meals, travel, lodging,
                office_supplies, software, equipment, other).
        """
        return lookup_policy_for_category(category)

    return [get_submitter_recent_expenses, lookup_expense_policy]
