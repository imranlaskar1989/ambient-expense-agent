"""Tests for the unified app entrypoint exported via submission_frontend/main.py.

Uses the real unified app and real ADK workflow with zero fake agent and zero
Agent Runtime dependency (only Gemini's reply is faked).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from google.adk.models import Gemini, LlmResponse
from google.genai import types

FRONTEND_DIR = Path(__file__).resolve().parent.parent
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

import main  # noqa: E402
from expense_agent.auth import AuthError  # noqa: E402
from made_up_dates import days_ago  # noqa: E402


def _make_verifier() -> Any:
    users = {
        "tok-emp": {
            "email": "ananya@example.com",
            "email_verified": True,
            "name": "Ananya Iyer",
        },
        "tok-mgr": {
            "email": "rohan@example.com",
            "email_verified": True,
            "name": "Rohan Mehta",
        },
    }

    def _verify(token: str, client_id: str) -> dict[str, Any]:
        if token not in users:
            raise AuthError("Invalid token.", status_code=401)
        return users[token]

    return _verify


@pytest.fixture
def dashboard_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    # Confirm no Agent Runtime / GCP project vars are needed!
    monkeypatch.delenv("AGENT_RUNTIME_ID", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_ID", "demo-client.apps.googleusercontent.com")
    monkeypatch.setenv("MANAGER_EMAILS", "rohan@example.com")
    monkeypatch.setenv("EMPLOYEE_EMAILS", "ananya@example.com")
    monkeypatch.setenv("SESSION_SECRET", "dashboard-test-secret-0123456789")
    return TestClient(main.create_app(token_verifier=_make_verifier()))


def test_root_serves_unified_login_and_console_html(
    dashboard_client: TestClient,
) -> None:
    resp = dashboard_client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Expense Approval App" in resp.text
    assert "Submit Expense" in resp.text
    assert "Not reviewed by AI" in resp.text
    # Plain-English labels, receipt upload, AI steps, and dark-mode calendar icon without invert filter
    assert "Ask for more info" in resp.text
    assert "MANAGER_EMAILS" not in resp.text
    assert "Steps AI Took" in resp.text
    assert "Receipt Photo" in resp.text
    assert "color-scheme: dark" in resp.text
    assert "filter: invert" not in resp.text


def test_real_workflow_pause_and_resume_via_submission_frontend_entrypoint(
    dashboard_client: TestClient,
) -> None:
    """Submits a real ₹3,100 claim and approves it through submission_frontend.main with no fake agent."""
    async def _fake_gemini(self, llm_request, stream: bool = False):
        body = json.dumps(
            {
                "risk_level": "low",
                "risk_factors": ["Routine travel claim"],
                "summary": "Standard business travel claim in INR.",
                "recommended_action": "approve",
            }
        )
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text=body)])
        )

    with patch.object(Gemini, "generate_content_async", _fake_gemini):
        submitted = dashboard_client.post(
            "/api/expenses",
            headers={"Authorization": "Bearer tok-emp"},
            json={
                "expense_id": "EXP-FE-3100",
                "amount": 3100.0,
                "currency": "INR",
                "category": "travel",
                "description": "Train ticket Bengaluru to Chennai",
                "date": days_ago(7),
            },
        )
    assert submitted.status_code == 200
    sub_body = submitted.json()
    assert sub_body["status"] == "pending_approval"

    pending = dashboard_client.get(
        "/api/pending",
        headers={"Authorization": "Bearer tok-mgr"},
    )
    assert pending.status_code == 200
    assert pending.json()["count"] == 1
    item = pending.json()["pending"][0]
    assert item["expense"]["expense_id"] == "EXP-FE-3100"
    assert item["user_id"] == "ananya@example.com"

    action = dashboard_client.post(
        f"/api/action/{item['session_id']}",
        headers={"Authorization": "Bearer tok-mgr"},
        json={
            "interrupt_id": item["interrupt_id"],
            "decision": "approved",
            "notes": "Ticket receipt verified.",
            "user_id": item["user_id"],
        },
    )
    assert action.status_code == 200
    act_body = action.json()
    assert act_body["decision"] == "approved"
    assert act_body["reviewer"] == "Rohan Mehta"
    assert act_body["outcome"]["status"] == "approved"
