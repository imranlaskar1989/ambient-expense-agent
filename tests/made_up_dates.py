"""Dates for made-up claims, counted back from today.

A fixed date such as "2026-12-20" works only for a while: after 60 days the app
rightly calls it an old bill, and the tests fail although no code has changed.
"""

from datetime import timedelta

from expense_agent.models import current_ist_date


def days_ago(days: int) -> str:
    """Returns the date that many days before today, as YYYY-MM-DD."""
    return (current_ist_date() - timedelta(days=days)).isoformat()
