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

"""Short made-up company expense policy (INR) for the AI risk reviewer tool."""

from __future__ import annotations

from typing import Any

COMPANY_POLICY_NAME = "Meridian Tech India — Corporate Expense Policy (Sample)"

GENERAL_RULES: list[str] = [
    "Main currency is Indian Rupees (INR / ₹). Any claim in another currency must be reviewed by a manager.",
    "Clean INR claims strictly under ₹2,000 may be approved automatically, unless the employee's small claims add up to more than ₹2,000 within 7 days.",
    "No employee or manager may approve their own claim.",
    "Personal items, alcohol, tobacco, fines, and family travel are not reimbursable.",
    "Claims with missing receipts above ₹500 or mismatched receipt details must be checked by a manager.",
]

CATEGORY_POLICIES: dict[str, dict[str, Any]] = {
    "meals": {
        "label": "Meals & Client Dining",
        "guideline_limit_inr": 3500.0,
        "solo_meal_limit_inr": 1500.0,
        "receipt_required_above_inr": 500.0,
        "rules": [
            "Solo working meals are capped at ₹1,500 per meal.",
            "Client or team dinners up to ₹3,500 require attendee names and business purpose.",
            "Alcohol and personal snacks are strictly excluded.",
        ],
    },
    "travel": {
        "label": "Travel & Commute",
        "guideline_limit_inr": 10000.0,
        "receipt_required_above_inr": 500.0,
        "rules": [
            "Economy class domestic flights, AC trains, and standard cabs/autos are allowed.",
            "Airfare above ₹10,000 needs manager sign-off and a clear client/project reason.",
            "Personal detours or weekend extensions are not covered.",
        ],
    },
    "lodging": {
        "label": "Hotel & Lodging",
        "guideline_limit_inr": 6000.0,
        "receipt_required_above_inr": 0.0,
        "rules": [
            "Hotel rooms are capped at ₹6,000/night in metro cities and ₹4,000/night elsewhere.",
            "Mini-bar, spa, laundry for short trips, and room upgrades are not reimbursable.",
            "Itemized hotel invoice is always required.",
        ],
    },
    "office_supplies": {
        "label": "Office Supplies",
        "guideline_limit_inr": 2000.0,
        "receipt_required_above_inr": 500.0,
        "rules": [
            "Everyday stationery, cables, and small supplies under ₹2,000 are standard.",
            "Bulk orders at or above ₹2,000 require manager review.",
        ],
    },
    "software": {
        "label": "Software & Subscriptions",
        "guideline_limit_inr": 5000.0,
        "receipt_required_above_inr": 0.0,
        "rules": [
            "Only work-related developer/productivity tools are allowed.",
            "Recurring subscriptions or foreign-currency charges must be reviewed by a manager.",
            "Personal entertainment or consumer apps are not reimbursable.",
        ],
    },
    "equipment": {
        "label": "Work Equipment",
        "guideline_limit_inr": 8000.0,
        "receipt_required_above_inr": 0.0,
        "rules": [
            "Keyboards, mice, headsets, and monitor stands up to ₹8,000 need manager approval.",
            "Laptops, phones, or items over ₹8,000 require manager and IT pre-approval.",
        ],
    },
    "other": {
        "label": "Other",
        "guideline_limit_inr": 2000.0,
        "receipt_required_above_inr": 0.0,
        "rules": [
            "Miscellaneous claims must clearly explain the business need and include a receipt.",
            "Managers should ask for more info if the justification is vague.",
        ],
    },
}


def lookup_policy_for_category(category: str) -> dict[str, Any]:
    """Returns the policy rules for a given expense category plus general company rules."""
    cleaned = (category or "").strip().lower().replace(" ", "_")
    if not cleaned:
        return {
            "found": False,
            "policy_name": COMPANY_POLICY_NAME,
            "message": "No category provided; returning general rules.",
            "available_categories": sorted(CATEGORY_POLICIES.keys()),
            "general_rules": GENERAL_RULES,
        }

    # Allow partial match for common variations (e.g. "hotel" -> "lodging", "flight" -> "travel")
    aliases = {
        "hotel": "lodging",
        "hotels": "lodging",
        "flight": "travel",
        "flights": "travel",
        "cab": "travel",
        "food": "meals",
        "dinner": "meals",
        "lunch": "meals",
        "supplies": "office_supplies",
        "stationery": "office_supplies",
        "hardware": "equipment",
    }
    resolved_key = aliases.get(cleaned, cleaned)
    policy = CATEGORY_POLICIES.get(resolved_key)
    if policy is None:
        return {
            "found": False,
            "policy_name": COMPANY_POLICY_NAME,
            "category": cleaned,
            "message": (
                f"No dedicated policy section for '{cleaned}'. "
                "Apply the 'other' category policy and general rules."
            ),
            "fallback_policy": CATEGORY_POLICIES["other"],
            "general_rules": GENERAL_RULES,
        }

    return {
        "found": True,
        "policy_name": COMPANY_POLICY_NAME,
        "category": resolved_key,
        **policy,
        "general_rules": GENERAL_RULES,
    }
