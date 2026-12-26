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

"""Unit tests for the ambient FastAPI Pub/Sub trigger service."""

from __future__ import annotations

import base64
import json

import pytest
from fastapi.testclient import TestClient

from app.fast_api_app import app as ambient_app
from app.fast_api_app import normalize_subscription_name, otel_to_cloud


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "projects/my-gcp-project/subscriptions/expense-reports-sub",
            "expense-reports-sub",
        ),
        (
            "/projects/demo/subscriptions/finance-events/",
            "finance-events",
        ),
        ("expense-reports-sub", "expense-reports-sub"),
        ("", ""),
        (None, None),
    ],
)
def test_normalize_subscription_name(raw: str | None, expected: str | None) -> None:
    """Full Pub/Sub subscription paths collapse to their readable short name."""
    assert normalize_subscription_name(raw) == expected


def test_ambient_app_checklist_settings() -> None:
    """Ambient service disables cloud telemetry and exposes Pub/Sub trigger routes."""
    assert otel_to_cloud is False
    paths = {route.path for route in ambient_app.routes}
    assert "/apps/{app_name}/trigger/pubsub" in paths


def test_pubsub_trigger_normalizes_subscription_and_auto_approves_under_threshold() -> None:
    """Pub/Sub push message triggers expense_agent and records session under short subscription name."""
    expense = {
        "expense_id": "EXP-PUBSUB-42",
        "amount": 42.00,
        "submitter": "alex@company.com",
        "category": "office_supplies",
        "description": "Notebook and pens",
        "date": "2026-06-06",
    }
    encoded = base64.b64encode(json.dumps(expense).encode("utf-8")).decode("ascii")
    pubsub_body = {
        "message": {
            "data": encoded,
            "messageId": "pubsub-msg-001",
            "publishTime": "2026-06-06T10:00:00Z",
        },
        "subscription": "projects/my-gcp-project/subscriptions/expense-reports-sub",
    }

    with TestClient(ambient_app) as client:
        resp = client.post("/apps/expense_agent/trigger/pubsub", json=pubsub_body)
        assert resp.status_code == 200
        assert resp.json() == {"status": "success"}

        # Verify session was created under the normalized short name, not the full path.
        sessions_resp = client.get(
            "/apps/expense_agent/users/expense-reports-sub/sessions"
        )
        assert sessions_resp.status_code == 200
        sessions = sessions_resp.json()
        assert len(sessions) >= 1

        matching = [
            s
            for s in sessions
            if (s.get("state") or {}).get("expense", {}).get("expense_id")
            == "EXP-PUBSUB-42"
        ]
        assert len(matching) == 1
        session = matching[0]
        assert session["userId"] == "expense-reports-sub"
        assert session["state"]["outcome"]["status"] == "auto_approved"
        assert (
            session["state"]["trigger_delivery"]["subscription"]
            == "expense-reports-sub"
        )
