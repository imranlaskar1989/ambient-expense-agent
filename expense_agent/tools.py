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

from .policy import lookup_policy_for_category


def create_reviewer_tools(expense_store: Any | None = None) -> list[Callable[..., Any]]:
    """Builds the two tools given to the AI risk reviewer."""

    def get_submitter_recent_expenses(
        submitter_email: str,
        days: int = 30,
    ) -> dict[str, Any]:
        """Looks up recent expense claims submitted by a specific employee.

        Use this tool to check for repeated claims, split bills, or frequent
        spending patterns by the same person over the past ``days`` days.

        Args:
            submitter_email: The employee's verified email address.
            days: Number of past days to look back (1 to 90, default 30).
        """
        cleaned_email = (submitter_email or "").strip().lower()
        if not cleaned_email:
            return {
                "found": False,
                "message": "No submitter email was provided.",
                "count": 0,
                "claims": [],
            }

        lookback = max(1, min(int(days or 30), 90))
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
