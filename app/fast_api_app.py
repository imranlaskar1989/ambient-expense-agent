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

"""Unified Expense Approval App (Login + Employee Form + Manager Dashboard + In-Process ADK Runner).

Phase 2 capabilities:
  - Persistent SQLite database (default ``data/expenses.db``) + optional Google Cloud
    Firestore Starter-Tier backend so claims, decisions, AI steps, and waiting
    approvals survive restarts.
  - Two AI reviewer tools (``lookup_expense_policy`` and
    ``get_submitter_recent_expenses``) chosen autonomously by Gemini, with every
    step recorded and displayed on the manager page.
  - Receipt photo upload (``multipart/form-data``) stored locally in
    ``data/receipts/`` (or Cloud Storage Always Free bucket) and cross-checked
    against amount, date, and shop — treating all receipt text strictly as
    untrusted data.
  - Duplicate claim ID idempotency (same ``expense_id`` handled only once).
  - 7-day rolling ₹2,000 small-claim limit (prevents splitting bills).
  - Invite-only Google Sign-In, strict email-based session-owner self-approval
    blocking, and all raw ADK/A2A/reasoning_engine routes turned off for everyone.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import tempfile
import uuid
import weakref
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from google.adk.agents.run_config import RunConfig
from google.adk.apps import App, ResumabilityConfig
from google.adk.artifacts import InMemoryArtifactService
from google.adk.runners import Runner
from google.genai import types
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware

from app.app_utils import services
from expense_agent.agent import MAX_AI_CALLS_PER_CLAIM, build_expense_workflow
from expense_agent.auth import (
    SESSION_COOKIE_NAME,
    AuthenticatedUser,
    AuthError,
    TokenVerifier,
    authenticate_google_token,
    create_session_cookie_value,
    get_google_client_id,
    validate_session_secret,
    verify_session_cookie_value,
)
from expense_agent.config import DEFAULT_CONFIG, ExpenseWorkflowConfig
from expense_agent.models import validate_expense_date
from expense_agent.receipts import (
    LocalReceiptStore,
    check_receipt_against_claim,
)
from expense_agent.security import (
    detect_prompt_injection_in_payload,
    sanitize_expense_dict,
    scrub_pii,
)
from expense_agent.storage import (
    ClaimAlreadyExistsError,
    SqliteExpenseStore,
    SqliteSessionService,
)

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("ambient_expense_agent")

REQUEST_INPUT_TOOL_NAME = "adk_request_input"
BASE_DIR = Path(__file__).resolve().parent
UI_HTML_PATH = BASE_DIR / "static" / "index.html"

# Anything above this is a typing mistake, not an expense.
MAX_CLAIM_AMOUNT = 1_000_000_000_000.0
_CLAIM_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")

# Public routes that do not require an active login session.
_PUBLIC_PATHS: frozenset[str] = frozenset(
    {
        "/",
        "/health",
        "/auth/config",
        "/auth/google",
        "/auth/logout",
    }
)


class GoogleLoginRequest(BaseModel):
    """Google Identity Services credential payload."""

    credential: str = Field(..., min_length=1, description="Google Sign-In ID token.")


class ExpenseSubmissionRequest(BaseModel):
    """Employee/manager expense claim form payload.

    Any ``submitter`` field supplied by the client is ignored; the verified
    Google login email is always used as the submitter.
    """

    model_config = ConfigDict(extra="ignore")

    amount: float = Field(
        ...,
        gt=0,
        le=MAX_CLAIM_AMOUNT,
        description="Expense amount (must be positive).",
    )
    currency: str = Field(
        default="INR", min_length=1, max_length=10, description="Currency code (INR by default)."
    )
    category: str = Field(..., min_length=1, max_length=100)
    shop: str = Field(default="", max_length=150)
    description: str = Field(..., min_length=1, max_length=2000)
    date: str = Field(..., min_length=1, max_length=200)
    expense_id: str | None = Field(default=None, max_length=64)

    @field_validator("*", mode="before")
    @classmethod
    def _trim_text(cls, value: Any) -> Any:
        return value.strip() if isinstance(value, str) else value

    @field_validator("expense_id")
    @classmethod
    def _check_claim_id(cls, value: str | None) -> str | None:
        """Allows only plain claim IDs that private-number hiding will never change.

        An ID shaped like a PAN used to be rewritten to "[REDACTED_PAN]". Two
        different claims then shared one ID, and a small auto-approved claim
        could mark a large waiting claim as approved without any manager.
        """
        if not value:
            return None
        if not _CLAIM_ID_RE.fullmatch(value):
            raise ValueError("Use only letters, numbers, '-' and '_'")
        if scrub_pii(value).redacted_categories:
            raise ValueError(
                "This looks like a PAN, Aadhaar or card number. Please use another ID"
            )
        return value

    @model_validator(mode="after")
    def _round_rupees_to_paise(self) -> ExpenseSubmissionRequest:
        """₹1,999.999 is really ₹2,000.00, so it must not pass as "under ₹2,000"."""
        if self.currency.upper() == "INR":
            self.amount = round(self.amount, 2)
            if self.amount <= 0:
                raise ValueError("The amount must be at least ₹0.01")
        return self


class ActionRequest(BaseModel):
    """Manager approval/rejection payload.

    Reviewer name and email are ALWAYS taken from the verified Google login,
    never from the request body.
    """

    model_config = ConfigDict(extra="forbid")

    interrupt_id: str = Field(
        ..., min_length=1, description="The adk_request_input interrupt ID."
    )
    decision: Literal["approved", "rejected"] = Field(
        ..., description="Final manager decision: 'approved' or 'rejected'."
    )
    notes: str = Field(default="", max_length=1000)
    user_id: str | None = Field(
        default=None,
        description="Optional session owner user_id; verified against the stored session.",
    )


_FIELD_LABELS: dict[str, str] = {
    "amount": "Amount",
    "currency": "Currency",
    "category": "Category",
    "shop": "Shop name",
    "description": "Description",
    "date": "Date",
    "expense_id": "Claim ID",
    "notes": "Manager note",
}


def _plain_error_message(errors: Sequence[Any]) -> str:
    """Turns a list of form errors into sentences that the page can show.

    What the person typed is not repeated, because it may hold a private number.
    """
    sentences: list[str] = []
    for error in errors:
        path = [str(part) for part in error.get("loc") or () if part != "body"]
        message = str(error.get("msg") or "Not valid").removeprefix("Value error, ")
        label = f"{_FIELD_LABELS.get(path[0], path[0])}: " if path else ""
        sentences.append(f"{label}{message}.")
    return " ".join(sentences)


def _get_field(obj: Any, *names: str, default: Any = None) -> Any:
    if obj is None:
        return default
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if hasattr(obj, name):
            val = getattr(obj, name)
            if val is not None:
                return val
    return default


def _to_plain_dict(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {k: _to_plain_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain_dict(item) for item in obj]
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    return str(obj)


def _finished_decision(session: Any) -> dict[str, Any] | None:
    """Returns the manager decision that the workflow has completed, if any."""
    outcome = _get_field(_get_field(session, "state"), "outcome")
    if isinstance(outcome, dict) and outcome.get("status") in ("approved", "rejected"):
        return outcome
    return None


def extract_unresolved_requests(session: Any) -> list[dict[str, Any]]:
    """Identifies unresolved ``adk_request_input`` approval requests in a session.

    A manager's answer counts only once the workflow has finished with it. If
    the app stopped halfway, the request stays open so that a manager can answer
    again. Otherwise the claim would be stuck forever.

    Only requests made by the workflow itself count. A tricked AI can write a call
    with the same name and other claim details in it, but ADK marks only the
    workflow's own request as waiting (``long_running_tool_ids``).
    """
    events = _get_field(session, "events", default=[]) or []
    pending_calls: dict[str, dict[str, Any]] = {}
    resolved_ids: set[str] = set()

    for event in events:
        content = _get_field(event, "content")
        parts = _get_field(content, "parts", default=[]) or []
        event_timestamp = _get_field(event, "timestamp")
        waiting_ids = (
            _get_field(event, "long_running_tool_ids", "longRunningToolIds") or ()
        )

        for part in parts:
            fn_call = _get_field(part, "function_call", "functionCall")
            if fn_call is not None:
                name = _get_field(fn_call, "name")
                if name == REQUEST_INPUT_TOOL_NAME:
                    args = _to_plain_dict(_get_field(fn_call, "args", default={}) or {})
                    call_id = (
                        _get_field(fn_call, "id")
                        or args.get("interruptId")
                        or args.get("interrupt_id")
                    )
                    if not call_id or call_id not in waiting_ids:
                        continue
                    interrupt_id = str(
                        args.get("interruptId") or args.get("interrupt_id") or call_id
                    )
                    payload = args.get("payload")
                    if not isinstance(payload, dict):
                        payload = {}
                    expense = payload.get("expense")
                    if not isinstance(expense, dict):
                        expense = {}

                    pending_calls[str(call_id)] = {
                        "session_id": str(_get_field(session, "id", default="")),
                        "user_id": str(_get_field(session, "user_id", "userId", default="")),
                        "call_id": str(call_id),
                        "interrupt_id": interrupt_id,
                        "message": str(args.get("message") or ""),
                        "alert_id": payload.get("alert_id"),
                        "expense": expense,
                        "threshold": payload.get("threshold"),
                        "risk_review": payload.get("risk_review"),
                        "ai_reviewed": bool(payload.get("ai_reviewed", True)),
                        "ai_review_note": payload.get("ai_review_note"),
                        "review_reason": payload.get("review_reason"),
                        "employee_review_reason": (
                            payload.get("employee_review_reason")
                            or payload.get("review_reason")
                        ),
                        "ai_steps": list(payload.get("ai_steps") or []),
                        "receipt_info": payload.get("receipt_info"),
                        "security_event": bool(payload.get("security_event", False)),
                        "security_report": payload.get("security_report"),
                        "created_at": payload.get("created_at") or event_timestamp,
                        "payload": payload,
                    }

            fn_resp = _get_field(part, "function_response", "functionResponse")
            if fn_resp is not None:
                name = _get_field(fn_resp, "name")
                if name == REQUEST_INPUT_TOOL_NAME:
                    resp_id = _get_field(fn_resp, "id")
                    if resp_id:
                        resolved_ids.add(str(resp_id))
                    resp_body = _to_plain_dict(
                        _get_field(fn_resp, "response", default={}) or {}
                    )
                    if isinstance(resp_body, dict):
                        for key in ("interruptId", "interrupt_id", "id"):
                            if resp_body.get(key):
                                resolved_ids.add(str(resp_body[key]))

    if _finished_decision(session) is None:
        resolved_ids.clear()

    return [
        item
        for call_id, item in pending_calls.items()
        if call_id not in resolved_ids and item["interrupt_id"] not in resolved_ids
    ]


def extract_review_summary(
    events: list[Any],
) -> tuple[str, dict[str, Any] | None]:
    """Extracts human-readable compliance text and structured outcome from events."""
    messages: list[str] = []
    structured_outcome: dict[str, Any] | None = None

    for raw_event in events:
        event = _to_plain_dict(raw_event)
        content = _get_field(event, "content")
        parts = _get_field(content, "parts", default=[]) or []
        for part in parts:
            text = _get_field(part, "text")
            if isinstance(text, str) and text.strip():
                messages.append(text.strip())

        actions = _get_field(event, "actions")
        state_delta = _get_field(actions, "state_delta", "stateDelta")
        if isinstance(state_delta, dict) and isinstance(state_delta.get("outcome"), dict):
            structured_outcome = state_delta["outcome"]

        output = _get_field(event, "output")
        if isinstance(output, dict) and "status" in output:
            structured_outcome = output

    if not messages and structured_outcome and "expense" in structured_outcome:
        expense = structured_outcome.get("expense") or {}
        messages.append(
            f"Expense {expense.get('expense_id', 'N/A')} marked "
            f"{str(structured_outcome.get('status', 'completed')).upper()} "
            f"by {structured_outcome.get('reviewer', 'reviewer')}. "
            f"{structured_outcome.get('reason', '')}".strip()
        )

    summary = "\n\n".join(messages) if messages else "Workflow completed."
    return summary, structured_outcome


def _authenticate_request(
    request: Request,
    *,
    token_verifier: TokenVerifier | None = None,
) -> AuthenticatedUser:
    """Authenticates a request via Authorization Bearer Google ID token or signed cookie."""
    auth_header = (request.headers.get("authorization") or "").strip()
    if auth_header.lower().startswith("bearer "):
        bearer_token = auth_header[7:].strip()
        return authenticate_google_token(bearer_token, verifier=token_verifier)

    cookie_val = request.cookies.get(SESSION_COOKIE_NAME)
    if cookie_val:
        return verify_session_cookie_value(cookie_val)

    raise AuthError("Authentication required. Please sign in with Google.", status_code=401)


def _require_user(request: Request) -> AuthenticatedUser:
    user = getattr(request.state, "user", None)
    if not isinstance(user, AuthenticatedUser):
        raise HTTPException(
            status_code=401,
            detail="Authentication required. Please sign in with Google.",
        )
    return user


def _require_manager(request: Request) -> AuthenticatedUser:
    user = _require_user(request)
    if user.role != "manager":
        raise HTTPException(
            status_code=403,
            detail="Manager access required.",
        )
    return user


def _db_record_to_pending_item(
    record: dict[str, Any], *, manager_email: str
) -> dict[str, Any]:
    submitter_email = str(record.get("submitter") or "").strip().lower()
    session_owner = str(record.get("user_id") or "").strip().lower()
    owner_emails = {e for e in (session_owner, submitter_email) if e}

    return {
        "session_id": record["session_id"],
        "user_id": record["user_id"],
        "call_id": record.get("call_id") or record.get("interrupt_id"),
        "interrupt_id": record.get("interrupt_id"),
        "alert_id": record.get("alert_id"),
        "expense": {
            "expense_id": record["expense_id"],
            "amount": record["amount"],
            "currency": record["currency"],
            "submitter": record["submitter"],
            "category": record["category"],
            "shop": record.get("shop") or "",
            "description": record["description"],
            "date": record["date"],
        },
        "risk_review": record.get("risk_review"),
        "ai_reviewed": bool(record.get("ai_reviewed", True)),
        "ai_review_note": record.get("ai_review_note"),
        "review_reason": record.get("review_reason"),
        "ai_steps": list(record.get("ai_steps") or []),
        "receipt_info": record.get("receipt_info"),
        "security_event": bool(record.get("security_event", False)),
        "security_report": record.get("security_report"),
        "created_at": record.get("created_at"),
        "is_own_claim": manager_email.lower() in owner_emails,
    }


def _employee_receipt_info(receipt_info: dict[str, Any] | None) -> dict[str, Any] | None:
    """Strips security rule names and the server's file path before an employee sees receipt_info."""
    if not isinstance(receipt_info, dict):
        return receipt_info
    hidden = ("matched_injection_rules", "storage_location")
    return {k: v for k, v in receipt_info.items() if k not in hidden}


def _employee_visible_reason(record: dict[str, Any]) -> str | None:
    """Returns a privacy-safe reason for employees (no AI risk level, security rules, or other users' PII)."""
    status = str(record.get("status") or "").strip().lower()
    if status in ("approved", "rejected"):
        decision_label = "Approved" if status == "approved" else "Rejected"
        note = str(record.get("manager_notes") or "").strip()
        if note:
            return f"{decision_label} by manager. Note: {note}"
        return f"{decision_label} by manager."
    if status == "pending_approval":
        if record.get("security_event"):
            return "Sent to a manager for security review."
        return record.get("employee_review_reason") or record.get("review_reason")
    return record.get("reason")


def _db_record_to_my_claim(record: dict[str, Any]) -> dict[str, Any]:
    # Intentionally excludes ai_steps, AI risk notes, security rule names, and other users' details.
    return {
        "session_id": record["session_id"],
        "status": record["status"],
        "expense": {
            "expense_id": record["expense_id"],
            "amount": record["amount"],
            "currency": record["currency"],
            "submitter": record["submitter"],
            "category": record["category"],
            "shop": record.get("shop") or "",
            "description": record["description"],
            "date": record["date"],
        },
        "reviewer": record.get("reviewer"),
        "reason": _employee_visible_reason(record),
        "ai_reviewed": bool(record.get("ai_reviewed", True)),
        "ai_review_note": record.get("ai_review_note"),
        "receipt_info": _employee_receipt_info(record.get("receipt_info")),
        "security_event": bool(record.get("security_event", False)),
        "redacted_pii_categories": list(record.get("redacted_pii_categories") or []),
        "recorded_at": record.get("updated_at") or record.get("created_at"),
    }


def create_app(
    *,
    adk_app: App | None = None,
    db_path: str | Path | None = None,
    expense_store: Any | None = None,
    session_service: Any | None = None,
    artifact_service: Any | None = None,
    receipt_store: Any | None = None,
    receipt_extractor: Any | None = None,
    token_verifier: TokenVerifier | None = None,
    validate_secret_now: bool = True,
) -> FastAPI:
    """Factory that builds the unified expense app with an in-process ADK Runner.

    All raw ADK routes (/run, /run_sse, /apps/*, /a2a/*, /api/reasoning_engine,
    /api/stream_reasoning_engine) are intentionally disabled for everyone.
    Refuses to start if SESSION_SECRET is missing, too short, or still the sample text.
    """
    if validate_secret_now:
        validate_session_secret()

    # Create an isolated temp directory when tests call create_app() with no db_path,
    # while explicit db_path (or production services) persists cleanly across restarts.
    temp_dir_handle: tempfile.TemporaryDirectory[str] | None = None
    if db_path is None and expense_store is None and session_service is None:
        temp_dir_handle = tempfile.TemporaryDirectory(prefix="expense_app_")
        effective_db_path = Path(temp_dir_handle.name) / "expenses.db"
        effective_receipt_dir = Path(temp_dir_handle.name) / "receipts"
    else:
        effective_db_path = Path(db_path) if db_path is not None else None
        effective_receipt_dir = (
            effective_db_path.parent / "receipts"
            if effective_db_path is not None
            else None
        )

    resolved_expense_store = (
        expense_store
        if expense_store is not None
        else SqliteExpenseStore(effective_db_path)
    )
    resolved_session_service = (
        session_service
        if session_service is not None
        else SqliteSessionService(effective_db_path)
    )
    resolved_receipt_store = (
        receipt_store
        if receipt_store is not None
        else LocalReceiptStore(effective_receipt_dir or "data/receipts")
    )
    resolved_artifact_service = (
        artifact_service if artifact_service is not None else InMemoryArtifactService()
    )

    if adk_app is not None:
        resolved_adk_app = adk_app
    else:
        threshold = float(
            os.getenv(
                "AUTO_APPROVE_THRESHOLD",
                str(DEFAULT_CONFIG.auto_approve_threshold),
            )
        )
        wf_config = ExpenseWorkflowConfig(auto_approve_threshold=threshold)
        workflow = build_expense_workflow(
            name="ambient_expense_agent",
            config=wf_config,
            expense_store=resolved_expense_store,
        )
        resolved_adk_app = App(
            name="app",
            root_agent=workflow,
            resumability_config=ResumabilityConfig(is_resumable=True),
        )

    runner = Runner(
        app=resolved_adk_app,
        session_service=resolved_session_service,
        artifact_service=resolved_artifact_service,
        auto_create_session=False,
    )

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        validate_session_secret()
        yield

    fastapi_app = FastAPI(
        title="Expense Approval App",
        description="Unified invite-only Expense Submission & Manager Approval App powered by an in-process ADK 2.0 workflow.",
        version="2.0.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    fastapi_app.state.adk_app = resolved_adk_app
    fastapi_app.state.expense_store = resolved_expense_store
    fastapi_app.state.session_service = resolved_session_service
    fastapi_app.state.receipt_store = resolved_receipt_store
    fastapi_app.state.receipt_extractor = receipt_extractor
    fastapi_app.state.artifact_service = resolved_artifact_service
    fastapi_app.state.runner = runner
    fastapi_app.state.token_verifier = token_verifier
    fastapi_app.state._temp_dir_handle = temp_dir_handle

    # Makes requests about the same person, photo or approval wait for each other.
    # A lock disappears by itself once nobody is using it. Locks live in the memory
    # of one running copy of the app, so run only one copy (see deploy.sh).
    locks: weakref.WeakValueDictionary[str, asyncio.Lock] = (
        weakref.WeakValueDictionary()
    )

    def _get_lock(name: str) -> asyncio.Lock:
        lock = locks.get(name)
        if lock is None:
            lock = locks[name] = asyncio.Lock()
        return lock

    class RequireLoginMiddleware(BaseHTTPMiddleware):
        """Blocks every non-public route (including /run, /apps/*, /a2a/*) unless signed in."""

        async def dispatch(self, request: Request, call_next):
            if request.url.path in _PUBLIC_PATHS:
                return await call_next(request)

            try:
                user = _authenticate_request(
                    request,
                    token_verifier=fastapi_app.state.token_verifier,
                )
            except AuthError as exc:
                return JSONResponse(
                    status_code=exc.status_code,
                    content={"detail": exc.detail},
                )

            request.state.user = user
            return await call_next(request)

    fastapi_app.add_middleware(RequireLoginMiddleware)

    @fastapi_app.exception_handler(RequestValidationError)
    async def show_plain_error(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422, content={"detail": _plain_error_message(exc.errors())}
        )

    @fastapi_app.get("/health")
    async def health() -> dict[str, str]:
        """Liveness probe for Cloud Run Starter Tier."""
        return {"status": "ok"}

    @fastapi_app.get("/", response_class=HTMLResponse)
    async def serve_ui() -> HTMLResponse:
        """Serves the unified Login / Employee Submit / Manager Dashboard HTML."""
        if not UI_HTML_PATH.exists():
            raise HTTPException(status_code=500, detail="Application UI file is missing.")
        return HTMLResponse(content=UI_HTML_PATH.read_text(encoding="utf-8"))

    @fastapi_app.get("/auth/config")
    async def auth_config() -> dict[str, Any]:
        """Public client configuration for Google Sign-In and display formatting."""
        return {
            "google_client_id": get_google_client_id(),
            "currency": DEFAULT_CONFIG.default_currency,
            "auto_approve_threshold": float(
                os.getenv(
                    "AUTO_APPROVE_THRESHOLD",
                    str(DEFAULT_CONFIG.auto_approve_threshold),
                )
            ),
        }

    @fastapi_app.post("/auth/google")
    async def login_with_google(
        body: GoogleLoginRequest,
        response: Response,
    ) -> dict[str, Any]:
        """Verifies a Google Sign-In ID token, enforces invite lists, and sets a signed cookie."""
        try:
            user = authenticate_google_token(
                body.credential,
                verifier=fastapi_app.state.token_verifier,
            )
        except AuthError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

        cookie_val = create_session_cookie_value(user)
        cookie_secure = os.getenv("COOKIE_SECURE", "false").strip().lower() == "true"
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=cookie_val,
            httponly=True,
            samesite="lax",
            secure=cookie_secure,
            path="/",
        )
        return {"status": "signed_in", "user": user.to_dict()}

    @fastapi_app.post("/auth/logout")
    async def logout(response: Response) -> dict[str, str]:
        """Clears the login session cookie."""
        response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        return {"status": "signed_out"}

    @fastapi_app.get("/auth/me")
    async def auth_me(request: Request) -> dict[str, Any]:
        """Returns the signed-in user's verified identity and role."""
        user = _require_user(request)
        return {"user": user.to_dict()}

    @fastapi_app.post("/api/expenses")
    async def submit_expense(request: Request) -> dict[str, Any]:
        """Submits an expense claim (JSON or multipart form with optional receipt photo).

        - Submitter email is ALWAYS taken from the verified Google login.
        - Duplicate ``expense_id`` is handled only once (idempotent).
        - Private numbers (Aadhaar, PAN, SSN, card numbers) are scrubbed BEFORE
          entering the workflow so originals are never stored in session history or logs.
        - Uploaded receipt photos are cross-checked against amount, date, and shop
          treating receipt text strictly as untrusted data.
        """
        user = _require_user(request)
        active_runner: Runner = fastapi_app.state.runner
        active_session_service = fastapi_app.state.session_service
        active_store = fastapi_app.state.expense_store
        active_receipt_store = fastapi_app.state.receipt_store
        app_name = fastapi_app.state.adk_app.name

        content_type = (request.headers.get("content-type") or "").lower()
        receipt_bytes: bytes | None = None
        receipt_mime = ""

        if "multipart/form-data" in content_type:
            form = await request.form()
            raw_fields: dict[str, Any] = {
                "amount": form.get("amount"),
                "currency": form.get("currency") or "INR",
                "category": form.get("category") or "",
                "shop": form.get("shop") or "",
                "description": form.get("description") or "",
                "date": form.get("date") or "",
                "expense_id": form.get("expense_id") or None,
            }
            upload = form.get("receipt")
            if upload is not None and hasattr(upload, "read"):
                data_bytes = await upload.read()
                if data_bytes:
                    receipt_bytes = data_bytes
                    receipt_mime = str(getattr(upload, "content_type", "") or "image/jpeg")
        else:
            try:
                raw_fields = await request.json()
            except Exception as exc:
                raise HTTPException(
                    status_code=422, detail=f"Invalid JSON payload: {exc}"
                ) from exc

        try:
            body = ExpenseSubmissionRequest.model_validate(raw_fields)
        except ValidationError as exc:
            raise HTTPException(
                status_code=422, detail=_plain_error_message(exc.errors())
            ) from exc

        expense_id = body.expense_id or f"EXP-{uuid.uuid4().hex[:8].upper()}"

        def _answer_if_already_saved() -> dict[str, Any] | None:
            existing = active_store.get_by_expense_id(expense_id)
            if existing is None:
                return None
            if existing["submitter"].strip().lower() != user.email.lower():
                raise HTTPException(
                    status_code=409,
                    detail=f"Claim ID '{expense_id}' already exists.",
                )
            return {
                "duplicate": True,
                "status": existing["status"],
                "session_id": existing["session_id"],
                "user_id": existing["user_id"],
                "interrupt_id": existing.get("interrupt_id"),
                "expense": _db_record_to_my_claim(existing)["expense"],
                "ai_reviewed": existing["ai_reviewed"],
                "ai_review_note": existing.get("ai_review_note"),
                "receipt_info": _employee_receipt_info(existing.get("receipt_info")),
                "security_event": existing["security_event"],
                "redacted_pii_categories": existing.get("redacted_pii_categories") or [],
                "message": "Duplicate claim ID ignored — returning the existing claim.",
            }

        # Idempotency: if this exact claim ID already exists, handle it only once.
        if (already_saved := _answer_if_already_saved()) is not None:
            return already_saved

        # Build claim strictly using the signed-in user's verified email as submitter.
        raw_claim: dict[str, Any] = {
            "expense_id": expense_id,
            "amount": body.amount,
            "currency": body.currency.strip().upper(),
            "submitter": user.email,
            "category": body.category.strip(),
            "shop": body.shop.strip(),
            "description": body.description.strip(),
            "date": body.date.strip(),
        }

        # Scrub private numbers BEFORE entering ADK (never altering submitter email).
        sanitized_claim, redacted_categories = sanitize_expense_dict(raw_claim)
        pre_steps: list[str] = []
        if redacted_categories:
            pre_steps.append(
                f"Privacy check: removed private numbers ({', '.join(redacted_categories)}) before saving."
            )

        # Refuse a wrong date now, before the photo is saved and before any AI call.
        # A claim with trick text is not refused: the workflow sends it to a manager.
        if not detect_prompt_injection_in_payload(sanitized_claim).detected:
            try:
                validate_expense_date(sanitized_claim["date"])
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

        # Run receipt shrinking + Gemini Vision reading in a background thread so
        # slow image processing never freezes the event loop for other users.
        receipt_info_dict: dict[str, Any] | None = None
        if receipt_bytes is not None:
            try:
                receipt_check = await run_in_threadpool(
                    check_receipt_against_claim,
                    image_bytes=receipt_bytes,
                    content_type=receipt_mime,
                    claimed_amount=body.amount,
                    claimed_currency=sanitized_claim["currency"],
                    claimed_date=sanitized_claim["date"],
                    claimed_shop=sanitized_claim["shop"],
                    receipt_store=active_receipt_store,
                    extractor=fastapi_app.state.receipt_extractor,
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

            receipt_info_dict = receipt_check.model_dump()
            for cat in receipt_check.redacted_pii_categories:
                if cat not in redacted_categories:
                    redacted_categories.append(cat)
            pre_steps.append(f"Receipt check: {receipt_check.summary}")
            sanitized_claim["_receipt_info"] = receipt_info_dict

        if redacted_categories:
            sanitized_claim["_redacted_pii_categories"] = redacted_categories
        if pre_steps:
            sanitized_claim["_pre_ai_steps"] = pre_steps

        # Serialize claims from the same submitter so two simultaneous submissions
        # cannot both slip past the 7-day ₹2,000 limit or duplicate checks. The same
        # goes for one receipt photo sent by two people at the same moment.
        photo_hash = (receipt_info_dict or {}).get("receipt_hash")
        photo_lock = (
            _get_lock(f"photo:{photo_hash}") if photo_hash else contextlib.nullcontext()
        )
        async with photo_lock, _get_lock(f"person:{user.email.lower()}"):
            # Re-check duplicate expense_id inside the lock in case two identical
            # requests arrived concurrently.
            if (already_saved := _answer_if_already_saved()) is not None:
                return already_saved

            session = await active_session_service.create_session(
                app_name=app_name,
                user_id=user.email,
            )

            async def _discard_session() -> None:
                with contextlib.suppress(Exception):
                    await active_session_service.delete_session(
                        app_name=app_name,
                        user_id=user.email,
                        session_id=session.id,
                    )

            async def _add_new_claim(
                record: dict[str, Any],
            ) -> dict[str, Any] | None:
                """Saves a new claim, or returns the answer for an ID that was just taken."""
                try:
                    active_store.create_claim(record)
                except ClaimAlreadyExistsError as exc:
                    await _discard_session()
                    if (answer := _answer_if_already_saved()) is None:
                        raise HTTPException(
                            status_code=409,
                            detail="This claim could not be saved. Please send it again.",
                        ) from exc
                    return answer
                return None

            envelope_text = json.dumps({"data": sanitized_claim})
            collected_events: list[Any] = []
            async for ev in active_runner.run_async(
                user_id=user.email,
                session_id=session.id,
                new_message=types.Content(
                    role="user",
                    parts=[types.Part(text=envelope_text)],
                ),
                run_config=RunConfig(max_llm_calls=MAX_AI_CALLS_PER_CLAIM),
            ):
                collected_events.append(ev)

            summary_text, structured_outcome = extract_review_summary(collected_events)

            if (
                isinstance(structured_outcome, dict)
                and structured_outcome.get("status") == "invalid_event"
            ):
                await _discard_session()
                raise HTTPException(
                    status_code=422,
                    detail=str(structured_outcome.get("error") or "Invalid expense claim."),
                )

            full_session = await active_session_service.get_session(
                app_name=app_name,
                user_id=user.email,
                session_id=session.id,
            )
            unresolved = (
                extract_unresolved_requests(full_session) if full_session is not None else []
            )

            if unresolved:
                pending_item = unresolved[0]
                exp = pending_item["expense"]
                saved_receipt = pending_item.get("receipt_info") or receipt_info_dict
                employee_reason = (
                    "Sent to a manager for security review."
                    if pending_item["security_event"]
                    else (
                        pending_item.get("employee_review_reason")
                        or pending_item.get("review_reason")
                    )
                )
                record = {
                    "expense_id": expense_id,
                    "session_id": session.id,
                    "user_id": user.email,
                    "submitter": exp["submitter"],
                    "amount": exp["amount"],
                    "currency": exp["currency"],
                    "category": exp["category"],
                    "shop": exp.get("shop") or "",
                    "description": exp["description"],
                    "date": exp["date"],
                    "status": "pending_approval",
                    "reviewer": None,
                    "reviewer_email": "",
                    "reason": pending_item.get("review_reason"),
                    "manager_notes": "",
                    "ai_reviewed": pending_item["ai_reviewed"],
                    "ai_review_note": pending_item["ai_review_note"],
                    "review_reason": pending_item["review_reason"],
                    "employee_review_reason": employee_reason,
                    "security_event": pending_item["security_event"],
                    "redacted_pii_categories": redacted_categories,
                    "risk_review": pending_item.get("risk_review"),
                    "security_report": pending_item.get("security_report"),
                    "receipt_info": saved_receipt,
                    "receipt_hash": (
                        saved_receipt.get("receipt_hash", "")
                        if isinstance(saved_receipt, dict)
                        else ""
                    ),
                    "ai_steps": pending_item.get("ai_steps") or pre_steps,
                    "interrupt_id": pending_item["interrupt_id"],
                    "call_id": pending_item["call_id"],
                    "alert_id": pending_item.get("alert_id"),
                    "created_at": pending_item.get("created_at") or datetime.now(UTC).isoformat(),
                }
                if (already_saved := await _add_new_claim(record)) is not None:
                    return already_saved
                if pending_item["security_event"]:
                    employee_message = "Claim sent to a manager for security review."
                elif pending_item["ai_reviewed"] is False:
                    employee_message = (
                        "Claim sent to a manager for approval (not reviewed by AI)."
                    )
                else:
                    employee_message = "Claim sent to a manager for approval."
                # Note: ai_steps, AI notes, security rules, and other users' details are omitted.
                return {
                    "duplicate": False,
                    "status": "pending_approval",
                    "session_id": session.id,
                    "user_id": user.email,
                    "interrupt_id": pending_item["interrupt_id"],
                    "expense": exp,
                    "ai_reviewed": pending_item["ai_reviewed"],
                    "ai_review_note": pending_item["ai_review_note"],
                    "review_reason": employee_reason,
                    "receipt_info": _employee_receipt_info(record["receipt_info"]),
                    "security_event": pending_item["security_event"],
                    "redacted_pii_categories": redacted_categories,
                    "message": employee_message,
                }

            if (structured_outcome or {}).get("status") != "auto_approved":
                # Approve only if the workflow clearly said so. If it ended early,
                # save nothing: a claim must never be approved by accident.
                await _discard_session()
                raise HTTPException(
                    status_code=500,
                    detail="Your claim could not be checked. Please send it again.",
                )
            outcome_dict = structured_outcome
            exp = outcome_dict.get("expense") or sanitized_claim
            saved_receipt = outcome_dict.get("receipt_info") or receipt_info_dict
            record = {
                "expense_id": expense_id,
                "session_id": session.id,
                "user_id": user.email,
                "submitter": exp["submitter"],
                "amount": exp["amount"],
                "currency": exp["currency"],
                "category": exp["category"],
                "shop": exp.get("shop") or "",
                "description": exp["description"],
                "date": exp["date"],
                "status": outcome_dict["status"],
                "reviewer": outcome_dict.get("reviewer"),
                "reviewer_email": outcome_dict.get("reviewer_email") or "",
                "reason": outcome_dict.get("reason"),
                "ai_reviewed": outcome_dict.get("ai_reviewed", False),
                "ai_review_note": outcome_dict.get("ai_review_note"),
                "review_reason": None,
                "security_event": outcome_dict.get("security_event", False),
                "redacted_pii_categories": redacted_categories,
                "risk_review": outcome_dict.get("risk_review"),
                "security_report": outcome_dict.get("security_report"),
                "receipt_info": saved_receipt,
                "receipt_hash": (
                    saved_receipt.get("receipt_hash", "")
                    if isinstance(saved_receipt, dict)
                    else ""
                ),
                "ai_steps": outcome_dict.get("ai_steps") or pre_steps,
                "interrupt_id": None,
                "call_id": None,
                "alert_id": outcome_dict.get("alert_id"),
                "created_at": outcome_dict.get("recorded_at") or datetime.now(UTC).isoformat(),
            }
            if (already_saved := await _add_new_claim(record)) is not None:
                return already_saved

            # Strip ai_steps from employee-visible outcome as well.
            public_outcome = {
                **{k: v for k, v in outcome_dict.items() if k != "ai_steps"},
                "receipt_info": _employee_receipt_info(saved_receipt),
            }
            return {
                "duplicate": False,
                "status": record["status"],
                "session_id": session.id,
                "user_id": user.email,
                "outcome": public_outcome,
                "receipt_info": _employee_receipt_info(record["receipt_info"]),
                "redacted_pii_categories": redacted_categories,
                "message": record.get("reason") or "Claim auto-approved.",
            }

    @fastapi_app.get("/api/receipts/{expense_id}")
    async def get_receipt_photo(expense_id: str, request: Request) -> Response:
        """Serves an uploaded receipt photo to a manager or the claim's owner."""
        user = _require_user(request)
        record = fastapi_app.state.expense_store.get_by_expense_id(expense_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Claim not found.")

        is_owner = record["submitter"].strip().lower() == user.email.lower()
        if user.role != "manager" and not is_owner:
            raise HTTPException(status_code=403, detail="Access denied.")

        receipt_info = record.get("receipt_info") or {}
        location = receipt_info.get("storage_location")
        if not location:
            raise HTTPException(status_code=404, detail="No receipt photo for this claim.")

        img_bytes = fastapi_app.state.receipt_store.load(location)
        if img_bytes is None:
            raise HTTPException(status_code=404, detail="Receipt photo file not found.")

        return Response(
            content=img_bytes,
            media_type=str(receipt_info.get("content_type") or "image/jpeg"),
        )

    @fastapi_app.get("/api/my-expenses")
    async def list_my_expenses(request: Request) -> dict[str, Any]:
        """Lists claims submitted by the currently signed-in user from persistent storage."""
        user = _require_user(request)
        rows = fastapi_app.state.expense_store.list_by_submitter(user.email, limit=50)
        claims = [_db_record_to_my_claim(r) for r in rows]
        return {"claims": claims, "count": len(claims)}

    @fastapi_app.get("/api/pending")
    async def list_pending_approvals(request: Request) -> dict[str, Any]:
        """Lists all unresolved manager approval requests from persistent storage (managers only)."""
        manager = _require_manager(request)
        active_store = fastapi_app.state.expense_store

        pending_rows = active_store.list_pending()
        pending_items = [
            _db_record_to_pending_item(r, manager_email=manager.email)
            for r in pending_rows
        ]
        recent_rows = active_store.list_recent_decisions(limit=20)
        recent_decisions = [
            {
                "session_id": r["session_id"],
                "user_id": r["user_id"],
                "status": r["status"],
                "reviewer": r.get("reviewer"),
                "reviewer_email": r.get("reviewer_email"),
                "reason": r.get("reason"),
                "ai_reviewed": r.get("ai_reviewed", True),
                "ai_review_note": r.get("ai_review_note"),
                "ai_steps": r.get("ai_steps") or [],
                "expense": _db_record_to_my_claim(r)["expense"],
                "recorded_at": r.get("updated_at"),
            }
            for r in recent_rows
        ]

        return {
            "pending": pending_items,
            "count": len(pending_items),
            "recent_decisions": recent_decisions,
            "manager": manager.to_dict(),
        }

    async def _find_session_for_action(
        session_id: str,
        hinted_user_id: str | None,
    ) -> Any:
        active_session_service = fastapi_app.state.session_service
        app_name = fastapi_app.state.adk_app.name

        if hinted_user_id:
            found = await active_session_service.get_session(
                app_name=app_name,
                user_id=hinted_user_id,
                session_id=session_id,
            )
            if found is not None:
                return found

        db_rec = fastapi_app.state.expense_store.get_by_session_id(session_id)
        if db_rec and db_rec.get("user_id"):
            found = await active_session_service.get_session(
                app_name=app_name,
                user_id=db_rec["user_id"],
                session_id=session_id,
            )
            if found is not None:
                return found

        list_resp = await active_session_service.list_sessions(
            app_name=app_name,
            user_id=None,
        )
        for summary in _get_field(list_resp, "sessions", default=[]) or []:
            if str(_get_field(summary, "id", default="")) == session_id:
                uid = str(_get_field(summary, "user_id", "userId", default=""))
                if uid:
                    return await active_session_service.get_session(
                        app_name=app_name,
                        user_id=uid,
                        session_id=session_id,
                    )
        return None

    @fastapi_app.post("/api/action/{session_id}")
    async def submit_approval_action(
        session_id: str,
        body: ActionRequest,
        request: Request,
    ) -> dict[str, Any]:
        """Resumes a paused in-process ADK workflow with a signed-in manager's decision."""
        manager = _require_manager(request)
        # If two managers press a button at the same moment, the second one waits
        # and is then told what the first one decided.
        async with _get_lock(f"approval:{session_id}"):
            return await _decide_claim(session_id, body, manager)

    def _save_decision(
        session_id: str, owner_email: str, outcome: dict[str, Any]
    ) -> None:
        """Copies a finished decision from the workflow into the claims list."""
        active_store = fastapi_app.state.expense_store
        existing = active_store.get_by_session_id(session_id) or {}
        active_store.save_claim(
            {
                **existing,
                **outcome["expense"],
                "session_id": session_id,
                "user_id": owner_email,
                "status": outcome["status"],
                "reviewer": outcome.get("reviewer"),
                "reviewer_email": outcome.get("reviewer_email") or "",
                "reason": outcome.get("reason") or f"Manager {outcome['status']}.",
                "manager_notes": outcome.get("manager_notes") or "",
                "ai_reviewed": outcome.get(
                    "ai_reviewed", existing.get("ai_reviewed", True)
                ),
                "ai_review_note": outcome.get(
                    "ai_review_note", existing.get("ai_review_note")
                ),
                "ai_steps": outcome.get("ai_steps") or existing.get("ai_steps") or [],
                "receipt_info": outcome.get("receipt_info")
                or existing.get("receipt_info"),
                "security_event": outcome.get(
                    "security_event", existing.get("security_event", False)
                ),
                "redacted_pii_categories": outcome.get(
                    "redacted_pii_categories",
                    existing.get("redacted_pii_categories") or [],
                ),
                "risk_review": outcome.get("risk_review", existing.get("risk_review")),
                "security_report": outcome.get(
                    "security_report", existing.get("security_report")
                ),
                "interrupt_id": None,
                "call_id": None,
                "alert_id": outcome.get("alert_id") or existing.get("alert_id"),
            }
        )

    async def _decide_claim(
        session_id: str, body: ActionRequest, manager: AuthenticatedUser
    ) -> dict[str, Any]:
        active_runner: Runner = fastapi_app.state.runner
        active_store = fastapi_app.state.expense_store

        full_session = await _find_session_for_action(session_id, body.user_id)
        if full_session is None:
            raise HTTPException(
                status_code=404,
                detail=f"Expense session '{session_id}' was not found.",
            )

        session_user_id = str(
            _get_field(full_session, "user_id", "userId", default="")
        )

        earlier = _finished_decision(full_session)
        saved = active_store.get_by_session_id(session_id) or {}
        if saved.get("status") in ("approved", "rejected"):
            earlier = saved
        elif earlier is not None:
            # The app stopped after the decision but before the claims list was
            # updated. Finish that step now.
            _save_decision(session_id, session_user_id, earlier)
        if earlier is not None:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"This claim was already {earlier['status']} by "
                    f"{earlier.get('reviewer') or 'a manager'}."
                ),
            )

        unresolved = extract_unresolved_requests(full_session)
        matching = [
            item
            for item in unresolved
            if item["interrupt_id"] == body.interrupt_id
            or item["call_id"] == body.interrupt_id
        ]
        if not matching:
            raise HTTPException(
                status_code=409,
                detail="This expense claim has no pending approval matching that request ID.",
            )

        pending_item = matching[0]
        expense = pending_item.get("expense") or {}
        submitter_email = str(expense.get("submitter") or "").strip().lower()
        session_owner_email = session_user_id.strip().lower()

        # Self-approval check strictly by email only — compares reviewer against
        # the email that owns the session (and the claim's submitter).
        owner_emails = {e for e in (session_owner_email, submitter_email) if e}
        if manager.email.lower() in owner_emails:
            raise HTTPException(
                status_code=403,
                detail="You cannot approve or reject your own expense claim.",
            )

        # Private numbers are hidden in manager notes too: the employee sees them.
        notes = scrub_pii(body.notes.strip()).scrubbed_text
        resume_response_payload = {
            "decision": body.decision,
            "reviewer": manager.name,
            "reviewer_email": manager.email,
            "notes": notes,
        }

        resume_message = types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=pending_item["call_id"],
                        name=REQUEST_INPUT_TOOL_NAME,
                        response=resume_response_payload,
                    )
                )
            ],
        )

        collected_events: list[Any] = []
        async for ev in active_runner.run_async(
            user_id=session_user_id,
            session_id=session_id,
            new_message=resume_message,
        ):
            collected_events.append(ev)

        review_summary, structured_outcome = extract_review_summary(collected_events)

        if (structured_outcome or {}).get("status") != body.decision:
            # The workflow could not continue, for example because its saved history
            # is damaged. All checks above have passed, so the manager's decision
            # counts. Otherwise nobody could ever decide this claim.
            logger.warning("Workflow gave no answer for session %s.", session_id)
            structured_outcome = {
                "expense": expense,
                "status": body.decision,
                "reviewer": manager.name,
                "reviewer_email": manager.email,
                "reason": notes or f"Manager {body.decision}.",
                "manager_notes": notes,
            }
        # Persist the completed decision to the database so restarts lose nothing.
        _save_decision(session_id, session_user_id, structured_outcome)

        return {
            "status": "completed",
            "session_id": session_id,
            "user_id": session_user_id,
            "interrupt_id": pending_item["interrupt_id"],
            "decision": body.decision,
            "reviewer": manager.name,
            "reviewer_email": manager.email,
            "compliance_review": review_summary,
            "outcome": structured_outcome,
            "events": [_to_plain_dict(ev) for ev in collected_events],
        }

    return fastapi_app


app: FastAPI = create_app(
    expense_store=services.get_expense_store(),
    session_service=services.get_session_service(),
    receipt_store=services.get_receipt_store(),
    artifact_service=services.get_artifact_service(),
    validate_secret_now=False,
)


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run(app, host=host, port=port)
