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

"""Configuration for the ambient expense-approval workflow."""

from __future__ import annotations

import os
from dataclasses import dataclass

# Default model used solely for risk evaluation on claims requiring manager review.
MODEL: str = os.getenv("EXPENSE_AGENT_MODEL", "gemini-3.1-flash-lite")

# Primary currency for expense claims. Non-INR claims always go to a manager.
DEFAULT_CURRENCY: str = "INR"

# Auto-approval limit in INR enforced in deterministic Python code (not by the LLM).
# Clean INR claims strictly under this amount are auto-approved with zero LLM calls.
AUTO_APPROVE_THRESHOLD: float = float(
    os.getenv("AUTO_APPROVE_THRESHOLD", "2000.0")
)


def format_amount(amount: float, currency: str = DEFAULT_CURRENCY) -> str:
    """Formats a monetary amount with ₹ for INR or ISO code for other currencies."""
    code = (currency or DEFAULT_CURRENCY).strip().upper()
    if code == "INR":
        return f"₹{amount:,.2f}"
    return f"{code} {amount:,.2f}"


@dataclass(frozen=True)
class ExpenseWorkflowConfig:
    """Runtime settings for the expense-approval workflow."""

    model: str = MODEL
    auto_approve_threshold: float = AUTO_APPROVE_THRESHOLD
    default_currency: str = DEFAULT_CURRENCY


DEFAULT_CONFIG = ExpenseWorkflowConfig()
