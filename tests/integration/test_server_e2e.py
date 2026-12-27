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

"""Live subprocess HTTP E2E test for the unified FastAPI server.

Verifies the live server boots without Agent Runtime, serves the login page,
enforces 401 for unsigned-in callers on every API route (including /run), and
keeps raw ADK/A2A/reasoning_engine routes turned off even for signed-in managers.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import requests
from requests.exceptions import RequestException

from expense_agent.auth import AuthenticatedUser, create_session_cookie_value
from made_up_dates import days_ago

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

PORT = 18088
BASE_URL = f"http://127.0.0.1:{PORT}"
TEST_SECRET = "e2e-subprocess-session-secret-9876543210"


def _log_output(pipe: Any, log_func: Any) -> None:
    for line in iter(pipe.readline, ""):
        log_func(line.strip())


def _start_server(db_path: Path, receipt_dir: Path) -> subprocess.Popen[str]:
    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "app.fast_api_app:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
    ]
    env = os.environ.copy()
    env.pop("AGENT_RUNTIME_ID", None)
    env.pop("GOOGLE_CLOUD_AGENT_ENGINE_ID", None)
    env["GOOGLE_OAUTH_CLIENT_ID"] = "e2e-client.apps.googleusercontent.com"
    env["MANAGER_EMAILS"] = "rohan@example.com"
    env["EMPLOYEE_EMAILS"] = "ananya@example.com"
    env["SESSION_SECRET"] = TEST_SECRET
    env["EXPENSE_DB_PATH"] = str(db_path)
    env["RECEIPT_STORAGE_DIR"] = str(receipt_dir)

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )
    threading.Thread(
        target=_log_output, args=(process.stdout, logger.info), daemon=True
    ).start()
    threading.Thread(
        target=_log_output, args=(process.stderr, logger.error), daemon=True
    ).start()
    return process


def _http() -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    return session


def _wait_for_server(timeout: int = 30) -> bool:
    deadline = time.time() + timeout
    http = _http()
    while time.time() < deadline:
        try:
            resp = http.get(f"{BASE_URL}/health", timeout=3)
            if resp.status_code == 200:
                return True
        except RequestException:
            pass
        time.sleep(0.5)
    return False


@pytest.fixture(scope="module")
def live_server() -> Iterator[subprocess.Popen[str]]:
    with tempfile.TemporaryDirectory(prefix="e2e_server_") as tmpdir:
        proc = _start_server(Path(tmpdir) / "expenses.db", Path(tmpdir) / "receipts")
        if not _wait_for_server():
            proc.terminate()
            pytest.fail("Unified FastAPI server failed to start.")
        yield proc
        proc.terminate()
        proc.wait(timeout=10)


def test_live_server_serves_login_and_blocks_unauthenticated_routes(
    live_server: subprocess.Popen[str],
) -> None:
    """Live server serves login UI and returns 401 for every protected or disabled route."""
    http = _http()
    root = http.get(f"{BASE_URL}/", timeout=5)
    assert root.status_code == 200
    assert "Expense Approval App" in root.text

    for method, path in (
        ("GET", "/auth/me"),
        ("POST", "/api/expenses"),
        ("GET", "/api/pending"),
        ("POST", "/run"),
        ("POST", "/run_sse"),
        ("GET", "/apps/app/users/u1/sessions"),
        ("GET", "/a2a/app/.well-known/agent-card.json"),
        ("POST", "/api/reasoning_engine"),
    ):
        resp = http.request(method, f"{BASE_URL}{path}", timeout=5)
        assert resp.status_code == 401, f"Expected 401 on {method} {path}, got {resp.status_code}"


def test_live_server_disables_adk_routes_and_runs_in_process_workflow(
    live_server: subprocess.Popen[str],
) -> None:
    """Signed-in employee can submit a made-up ₹1,100 INR claim; raw ADK routes stay off even for managers."""
    http = _http()
    emp_cookie = create_session_cookie_value(
        AuthenticatedUser(email="ananya@example.com", name="Ananya Iyer", role="employee"),
        secret=TEST_SECRET,
    )
    mgr_cookie = create_session_cookie_value(
        AuthenticatedUser(email="rohan@example.com", name="Rohan Mehta", role="manager"),
        secret=TEST_SECRET,
    )

    # Raw ADK/A2A/reasoning_engine routes stay 404 even for a signed-in manager.
    for method, path in (
        ("POST", "/run"),
        ("POST", "/run_sse"),
        ("GET", "/apps/app/users/ananya@example.com/sessions"),
        ("GET", "/a2a/app/.well-known/agent-card.json"),
        ("POST", "/api/reasoning_engine"),
        ("POST", "/api/stream_reasoning_engine"),
    ):
        r = http.request(
            method,
            f"{BASE_URL}{path}",
            cookies={"expense_session": mgr_cookie},
            timeout=5,
        )
        assert r.status_code == 404, f"Expected 404 on {method} {path}, got {r.status_code}"

    # Employee submits a real under-limit INR claim (<= ₹500, no receipt required) through the live server.
    sub = http.post(
        f"{BASE_URL}/api/expenses",
        cookies={"expense_session": emp_cookie},
        json={
            "expense_id": "EXP-LIVE-450",
            "amount": 450.0,
            "currency": "INR",
            "category": "office_supplies",
            "description": "Printer paper and sticky notes",
            "date": days_ago(7),
        },
        timeout=10,
    )
    assert sub.status_code == 200
    assert sub.json()["status"] == "auto_approved"
    assert sub.json()["outcome"]["expense"]["submitter"] == "ananya@example.com"


def test_live_server_refuses_to_start_with_sample_session_secret() -> None:
    """Real uvicorn server refuses to boot if SESSION_SECRET is still the .env.example sample."""
    env = os.environ.copy()
    env["SESSION_SECRET"] = "replace-with-a-long-random-secret"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app.fast_api_app:app",
            "--host",
            "127.0.0.1",
            "--port",
            "18089",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    assert proc.returncode != 0
    combined = proc.stdout + proc.stderr
    assert "SESSION_SECRET" in combined
