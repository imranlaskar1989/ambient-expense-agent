"""Unit tests for the standalone Manager Dashboard FastAPI service."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

FRONTEND_DIR = Path(__file__).resolve().parent.parent
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

import main  # noqa: E402


@pytest.fixture(autouse=True)
def _runtime_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "demo-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-east1")
    monkeypatch.setenv(
        "AGENT_RUNTIME_ID",
        "projects/demo-project/locations/us-east1/reasoningEngines/1234567890",
    )


def test_get_root_serves_dashboard_html() -> None:
    client = TestClient(main.app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Expense Approval Console" in resp.text
    assert "Outfit" in resp.text
    assert "backdrop-filter" in resp.text


def test_get_pending_filters_unresolved_adk_request_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unresolved_session = SimpleNamespace(
        id="sess-pending-1",
        user_id="default-user",
        events=[
            {
                "timestamp": "2026-12-26T12:00:00Z",
                "content": {
                    "role": "model",
                    "parts": [
                        {
                            "function_call": {
                                "id": "expense_approval:EXP-150",
                                "name": "adk_request_input",
                                "args": {
                                    "interruptId": "expense_approval:EXP-150",
                                    "message": "Approval required for EXP-150",
                                    "payload": {
                                        "alert_id": "ALT-001",
                                        "expense": {
                                            "expense_id": "EXP-150",
                                            "amount": 150.0,
                                            "submitter": "alice@company.com",
                                            "category": "meals",
                                            "description": "Client dinner",
                                            "date": "2026-12-26",
                                        },
                                        "threshold": 100.0,
                                        "risk_review": {
                                            "risk_level": "medium",
                                            "summary": "Needs attendee list",
                                            "risk_factors": ["Missing attendees"],
                                            "recommended_action": "request_more_info",
                                        },
                                        "security_event": False,
                                    },
                                },
                            }
                        }
                    ],
                },
            }
        ],
    )

    resolved_session = SimpleNamespace(
        id="sess-done-2",
        user_id="default-user",
        events=[
            {
                "content": {
                    "role": "model",
                    "parts": [
                        {
                            "function_call": {
                                "id": "expense_approval:EXP-200",
                                "name": "adk_request_input",
                                "args": {
                                    "interruptId": "expense_approval:EXP-200",
                                    "payload": {"expense": {"expense_id": "EXP-200", "amount": 200.0}},
                                },
                            }
                        }
                    ],
                }
            },
            {
                "content": {
                    "role": "user",
                    "parts": [
                        {
                            "function_response": {
                                "id": "expense_approval:EXP-200",
                                "name": "adk_request_input",
                                "response": {"approved": True},
                            }
                        }
                    ],
                }
            },
        ],
    )

    class FakeSessionService:
        async def list_sessions(self, *, app_name: str, user_id: str | None = None):
            assert app_name == "1234567890"
            assert user_id is None
            return SimpleNamespace(
                sessions=[
                    SimpleNamespace(id="sess-pending-1", user_id="default-user"),
                    SimpleNamespace(id="sess-done-2", user_id="default-user"),
                ]
            )

        async def get_session(self, *, app_name: str, user_id: str, session_id: str):
            return (
                unresolved_session
                if session_id == "sess-pending-1"
                else resolved_session
            )

    monkeypatch.setattr(main, "get_session_service", lambda cfg: FakeSessionService())

    client = TestClient(main.app)
    resp = client.get("/api/pending")
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 1
    assert len(body["pending"]) == 1
    item = body["pending"][0]
    assert item["session_id"] == "sess-pending-1"
    assert item["interrupt_id"] == "expense_approval:EXP-150"
    assert item["expense"]["amount"] == 150.0


def test_post_action_passes_exact_resume_message_and_default_user(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class FakeRemoteAgent:
        async def async_stream_query(
            self,
            *,
            user_id: str,
            session_id: str,
            message: dict[str, Any],
        ):
            captured["user_id"] = user_id
            captured["session_id"] = session_id
            captured["message"] = message
            yield {
                "content": {
                    "role": "model",
                    "parts": [
                        {
                            "text": (
                                "Expense EXP-150 APPROVED by manager_dashboard ($150.00). "
                                "Reason: Verified with client agenda."
                            )
                        }
                    ],
                },
                "actions": {
                    "stateDelta": {
                        "outcome": {
                            "status": "approved",
                            "reviewer": "manager_dashboard",
                            "reason": "Verified with client agenda.",
                            "recorded_at": "2026-12-26T12:05:00Z",
                            "expense": {"expense_id": "EXP-150", "amount": 150.0},
                        }
                    }
                },
            }

    monkeypatch.setattr(main, "get_remote_agent", lambda cfg: FakeRemoteAgent())

    client = TestClient(main.app)
    resp = client.post(
        "/api/action/sess-pending-1",
        json={
            "interrupt_id": "expense_approval:EXP-150",
            "approved": True,
            "reviewer": "manager_dashboard",
            "notes": "Verified with client agenda.",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["decision"] == "approved"
    assert data["user_id"] == "default-user"
    assert "EXP-150 APPROVED" in data["compliance_review"]

    # Verify strict SDK contract requirements
    assert captured["user_id"] == "default-user"
    assert captured["session_id"] == "sess-pending-1"
    assert captured["message"] == {
        "role": "user",
        "parts": [
            {
                "function_response": {
                    "id": "expense_approval:EXP-150",
                    "name": "adk_request_input",
                    "response": {
                        "approved": True,
                        "reviewer": "manager_dashboard",
                        "notes": "Verified with client agenda.",
                    },
                }
            }
        ],
    }
