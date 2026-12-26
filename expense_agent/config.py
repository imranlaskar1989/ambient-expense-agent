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

# Default model used solely for risk evaluation on high-value expenses.
MODEL: str = os.getenv("EXPENSE_AGENT_MODEL", "gemini-3.1-flash-lite")

# Dollar threshold enforced in deterministic Python code (not by the LLM).
# Expenses strictly under this amount are auto-approved with zero LLM calls.
AUTO_APPROVE_THRESHOLD: float = float(
    os.getenv("AUTO_APPROVE_THRESHOLD", "100.0")
)


@dataclass(frozen=True)
class ExpenseWorkflowConfig:
    """Runtime settings for the expense-approval workflow."""

    model: str = MODEL
    auto_approve_threshold: float = AUTO_APPROVE_THRESHOLD


DEFAULT_CONFIG = ExpenseWorkflowConfig()
