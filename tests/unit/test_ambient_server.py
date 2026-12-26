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

"""Unit tests for the unified app's invite-only Google Sign-In and route lockdown."""

from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from app.fast_api_app import create_app
from expense_agent.auth import SAMPLE_SESSION_SECRET


def _make_token_verifier(tokens: dict[str, dict]):
    def _verify(token: str, client_id: str) -> dict:
        if token not in tokens:
            from expense_agent.auth import AuthError

            raise AuthError("Invalid Google ID token.", status_code=401)
        return tokens[token]

    return _verify


@pytest.fixture
def auth_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("GOOGLE_OAUTH_CLIENT_ID", "test-client-id.apps.googleusercontent.com")
    monkeypatch.setenv("MANAGER_EMAILS", "rohan@example.com,priya.mgr@example.com")
    monkeypatch.setenv("EMPLOYEE_EMAILS", "ananya@example.com,priya.emp@example.com")
    monkeypatch.setenv("SESSION_SECRET", "unit-test-session-secret-0123456789")

    tokens = {
        "tok-manager": {
            "email": "rohan@example.com",
            "email_verified": True,
            "name": "Rohan Mehta",
        },
        "tok-employee": {
            "email": "ananya@example.com",
            "email_verified": True,
            "name": "Ananya Iyer",
        },
        "tok-stranger": {
            "email": "outsider@gmail.com",
            "email_verified": True,
            "name": "Uninvited User",
        },
    }
    test_app = create_app(token_verifier=_make_token_verifier(tokens))
    return TestClient(test_app)


def test_public_routes_serve_login_health_and_config(auth_client: TestClient) -> None:
    """Root HTML, /health, and /auth/config work before login."""
    assert auth_client.get("/health").status_code == 200
    root_resp = auth_client.get("/")
    assert root_resp.status_code == 200
    assert "Expense Approval App" in root_resp.text

    cfg = auth_client.get("/auth/config").json()
    assert cfg["currency"] == "INR"
    assert cfg["auto_approve_threshold"] == 2000.0


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/auth/me"),
        ("POST", "/api/expenses"),
        ("GET", "/api/my-expenses"),
        ("GET", "/api/pending"),
        ("POST", "/api/action/some-session"),
        ("POST", "/run"),
        ("POST", "/run_sse"),
        ("GET", "/list-apps"),
        ("GET", "/apps/app/users/u1/sessions"),
        ("POST", "/apps/expense_agent/trigger/pubsub"),
        ("GET", "/a2a/app/.well-known/agent-card.json"),
        ("POST", "/api/reasoning_engine"),
        ("POST", "/api/stream_reasoning_engine"),
    ],
)
def test_every_api_route_blocks_unsigned_in_callers(
    auth_client: TestClient, method: str, path: str
) -> None:
    """Every non-public route (including /run) returns 401 when not signed in."""
    resp = auth_client.request(method, path)
    assert resp.status_code == 401


@pytest.mark.parametrize("token", ["tok-employee", "tok-manager"])
@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/run"),
        ("POST", "/run_sse"),
        ("GET", "/list-apps"),
        ("GET", "/apps/app/users/u1/sessions"),
        ("POST", "/apps/expense_agent/trigger/pubsub"),
        ("GET", "/a2a/app/.well-known/agent-card.json"),
        ("POST", "/a2a/app/"),
        ("POST", "/api/reasoning_engine"),
        ("POST", "/api/stream_reasoning_engine"),
    ],
)
def test_raw_adk_a2a_and_reasoning_engine_routes_are_turned_off_for_everyone(
    auth_client: TestClient, token: str, method: str, path: str
) -> None:
    """Even signed-in employees and managers cannot reach /run, /run_sse, /apps/*, /a2a/*, or reasoning_engine."""
    resp = auth_client.request(
        method,
        path,
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 404


def test_only_invited_emails_can_sign_in(auth_client: TestClient) -> None:
    """Invited managers and employees sign in with the right roles; everyone else is refused."""
    mgr_login = auth_client.post("/auth/google", json={"credential": "tok-manager"})
    assert mgr_login.status_code == 200
    assert mgr_login.json()["user"] == {
        "email": "rohan@example.com",
        "name": "Rohan Mehta",
        "role": "manager",
    }

    emp_login = auth_client.post("/auth/google", json={"credential": "tok-employee"})
    assert emp_login.status_code == 200
    assert emp_login.json()["user"] == {
        "email": "ananya@example.com",
        "name": "Ananya Iyer",
        "role": "employee",
    }

    stranger_login = auth_client.post("/auth/google", json={"credential": "tok-stranger"})
    assert stranger_login.status_code == 403
    assert "invite list" in stranger_login.json()["detail"].lower()

    # Stranger is also refused with Bearer token on any API route.
    stranger_api = auth_client.get(
        "/auth/me",
        headers={"Authorization": "Bearer tok-stranger"},
    )
    assert stranger_api.status_code == 403


def test_employee_cannot_access_manager_routes(auth_client: TestClient) -> None:
    """Signed-in employees are blocked from /api/pending and /api/action/* with 403."""
    headers = {"Authorization": "Bearer tok-employee"}
    assert auth_client.get("/api/pending", headers=headers).status_code == 403
    assert (
        auth_client.post(
            "/api/action/sess-1",
            headers=headers,
            json={"interrupt_id": "expense_approval:EXP-1", "decision": "approved"},
        ).status_code
        == 403
    )


@pytest.mark.parametrize(
    "bad_secret",
    [
        "",
        "short-secret",
        "31-chars-is-still-too-short-123",
        SAMPLE_SESSION_SECRET,
        "REPLACE-WITH-A-LONG-RANDOM-SECRET",
    ],
)
def test_app_refuses_to_start_with_missing_short_or_sample_session_secret(
    monkeypatch: pytest.MonkeyPatch, bad_secret: str
) -> None:
    """App refuses to start if SESSION_SECRET is missing, < 32 chars, or the .env.example sample."""
    if bad_secret:
        monkeypatch.setenv("SESSION_SECRET", bad_secret)
    else:
        monkeypatch.delenv("SESSION_SECRET", raising=False)

    with pytest.raises(RuntimeError, match="SESSION_SECRET"):
        create_app()


def test_deploy_script_handles_multiple_emails_and_passes_gemini_api_key(
    tmp_path: Path,
) -> None:
    """deploy.sh passes comma-separated MANAGER_EMAILS/EMPLOYEE_EMAILS and GEMINI_API_KEY via YAML env file."""
    repo_root = Path(__file__).resolve().parents[2]
    deploy_sh = repo_root / "submission_frontend" / "deploy.sh"

    captured_yaml = tmp_path / "captured_env.yaml"
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_gcloud = fake_bin / "gcloud"
    fake_gcloud.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
while [[ $# -gt 0 ]]; do
  if [[ "$1" == "--env-vars-file" ]]; then
    cp "$2" "{captured_yaml}"
    exit 0
  fi
  shift
done
echo "Missing --env-vars-file" >&2
exit 1
""",
        encoding="utf-8",
    )
    fake_gcloud.chmod(fake_gcloud.stat().st_mode | stat.S_IEXEC)

    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
    env["GOOGLE_CLOUD_PROJECT"] = "demo-starter-proj"
    env["GOOGLE_OAUTH_CLIENT_ID"] = "client-123.apps.googleusercontent.com"
    env["MANAGER_EMAILS"] = "boss1@example.com,boss2@example.com"
    env["EMPLOYEE_EMAILS"] = "emp1@example.com,emp2@example.com,emp3@example.com"
    env["SESSION_SECRET"] = "a-real-random-deploy-secret-at-least-32-chars"
    env["GEMINI_API_KEY"] = "test-gemini-key-xyz"

    result = subprocess.run(
        ["bash", str(deploy_sh)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    parsed = yaml.safe_load(captured_yaml.read_text(encoding="utf-8"))
    assert parsed["MANAGER_EMAILS"] == "boss1@example.com,boss2@example.com"
    assert parsed["EMPLOYEE_EMAILS"] == "emp1@example.com,emp2@example.com,emp3@example.com"
    assert parsed["GEMINI_API_KEY"] == "test-gemini-key-xyz"
    assert parsed["AUTO_APPROVE_THRESHOLD"] == "2000"
    assert parsed["EXPENSE_STORE_BACKEND"] == "firestore"
    assert parsed["GOOGLE_CLOUD_PROJECT"] == "demo-starter-proj"

    # Also verify deploy.sh rejects the sample SESSION_SECRET before calling gcloud.
    bad_env = env.copy()
    bad_env["SESSION_SECRET"] = SAMPLE_SESSION_SECRET
    bad_res = subprocess.run(
        ["bash", str(deploy_sh)],
        env=bad_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_res.returncode != 0
    assert "SESSION_SECRET" in bad_res.stderr


def test_github_workflows_pr_checks_no_gcp_login_and_staging_manual_only() -> None:
    """PR Checks runs tests without Google Cloud login; Deploy to Staging is manual-only."""
    repo_root = Path(__file__).resolve().parents[2]
    pr_checks_text = (repo_root / ".github" / "workflows" / "pr_checks.yaml").read_text(
        encoding="utf-8"
    )
    assert "google-github-actions/auth" not in pr_checks_text
    assert "pytest" in pr_checks_text

    staging_yaml = yaml.safe_load(
        (repo_root / ".github" / "workflows" / "staging.yaml").read_text(encoding="utf-8")
    )
    # PyYAML parses bare `on:` as boolean True key in YAML 1.1
    triggers = staging_yaml.get("on", staging_yaml.get(True))
    assert list(triggers.keys()) == ["workflow_dispatch"]
