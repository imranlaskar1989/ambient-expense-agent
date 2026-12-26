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

Security architecture:
  - Runs the form, dashboard, and ADK 2.0 workflow together as ONE app using an
    in-process Runner (zero dependency on paid Vertex AI Agent Runtime).
  - Turns off raw ADK/A2A/reasoning_engine routes (/run, /run_sse, /apps/*,
    /a2a/*, /api/reasoning_engine, /api/stream_reasoning_engine) for EVERYONE,
    including managers, so claims can only be submitted via POST /api/expenses
    and approved/rejected via POST /api/action/{session_id}.
  - Blocks every non-public route for unsigned-in callers (401 Unauthorized).
  - Enforces invite-only Google Sign-In via MANAGER_EMAILS and EMPLOYEE_EMAILS.
  - Takes submitter email and reviewer identity strictly from Google login.
  - Prevents self-approval strictly by email match (403 Forbidden).
  - Scrubs private numbers (Aadhaar, PAN, SSN, credit cards) BEFORE the claim
    enters the ADK workflow so raw private numbers are never saved in session
    history or logs.
"""

from __future__ import annotations

import contextlib
import logging
import os
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from google.adk.apps import App
from google.adk.artifacts import InMemoryArtifactService
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.base import BaseHTTPMiddleware

from app.agent import app as default_adk_app
from app.app_utils import services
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
from expense_agent.config import DEFAULT_CONFIG
from expense_agent.security import sanitize_expense_dict

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("ambient_expense_agent")

REQUEST_INPUT_TOOL_NAME = "adk_request_input"
BASE_DIR = Path(__file__).resolve().parent
UI_HTML_PATH = BASE_DIR / "static" / "index.html"

# Public routes that do not require an active login session.
# Every other route (including /api/*, /auth/me, /run, /run_sse, /apps/*, /a2a/*)
# is blocked with 401 Unauthorized unless signed in.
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

    amount: float = Field(..., gt=0, description="Expense amount (must be positive).")
    currency: str = Field(
        default="INR", min_length=1, max_length=10, description="Currency code (INR by default)."
    )
    category: str = Field(..., min_length=1, max_length=100)
    description: str = Field(..., min_length=1, max_length=2000)
    date: str = Field(..., min_length=1, max_length=200)
    expense_id: str | None = Field(default=None, max_length=64)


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


def extract_unresolved_requests(session: Any) -> list[dict[str, Any]]:
    """Identifies unresolved ``adk_request_input`` approval requests in a session."""
    events = _get_field(session, "events", default=[]) or []
    pending_calls: dict[str, dict[str, Any]] = {}
    resolved_ids: set[str] = set()

    for event in events:
        content = _get_field(event, "content")
        parts = _get_field(content, "parts", default=[]) or []
        event_timestamp = _get_field(event, "timestamp")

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
                    if not call_id:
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


def create_app(
    *,
    adk_app: App | None = None,
    session_service: Any | None = None,
    artifact_service: Any | None = None,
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

    resolved_adk_app = adk_app or default_adk_app
    resolved_session_service = (
        session_service if session_service is not None else InMemorySessionService()
    )
    resolved_artifact_service = (
        artifact_service if artifact_service is not None else InMemoryArtifactService()
    )

    runner = Runner(
        app=resolved_adk_app,
        session_service=resolved_session_service,
        artifact_service=resolved_artifact_service,
        auto_create_session=False,
    )

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # Always refuse to boot the server if SESSION_SECRET is unsafe.
        validate_session_secret()
        yield

    fastapi_app = FastAPI(
        title="Expense Approval App",
        description="Unified invite-only Expense Submission & Manager Approval App powered by an in-process ADK 2.0 workflow.",
        version="1.0.0",
        # Disable interactive OpenAPI docs on the live app so no unauthenticated schema leaks.
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )

    fastapi_app.state.adk_app = resolved_adk_app
    fastapi_app.state.session_service = resolved_session_service
    fastapi_app.state.artifact_service = resolved_artifact_service
    fastapi_app.state.runner = runner
    fastapi_app.state.token_verifier = token_verifier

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
    async def submit_expense(
        request: Request,
        body: ExpenseSubmissionRequest,
    ) -> dict[str, Any]:
        """Submits an expense claim as the signed-in employee or manager.

        - Submitter email is ALWAYS taken from the verified Google login.
        - Private numbers (Aadhaar, PAN, SSN, credit cards) are scrubbed BEFORE
          the claim enters the ADK workflow so originals are never stored in
          session history or logs.
        """
        user = _require_user(request)
        active_runner: Runner = fastapi_app.state.runner
        active_session_service = fastapi_app.state.session_service
        app_name = fastapi_app.state.adk_app.name

        expense_id = (
            body.expense_id.strip()
            if body.expense_id and body.expense_id.strip()
            else f"EXP-{uuid.uuid4().hex[:8].upper()}"
        )

        # Build claim strictly using the signed-in user's verified email as submitter.
        raw_claim: dict[str, Any] = {
            "expense_id": expense_id,
            "amount": body.amount,
            "currency": body.currency.strip().upper(),
            "submitter": user.email,
            "category": body.category.strip(),
            "description": body.description.strip(),
            "date": body.date.strip(),
        }

        # Scrub private numbers BEFORE the claim enters ADK so raw numbers are
        # never saved in ADK session history or logs.
        sanitized_claim, redacted_categories = sanitize_expense_dict(raw_claim)
        if redacted_categories:
            sanitized_claim["_redacted_pii_categories"] = redacted_categories

        session = await active_session_service.create_session(
            app_name=app_name,
            user_id=user.email,
        )

        import json

        envelope_text = json.dumps({"data": sanitized_claim})
        collected_events: list[Any] = []
        async for ev in active_runner.run_async(
            user_id=user.email,
            session_id=session.id,
            new_message=types.Content(
                role="user",
                parts=[types.Part(text=envelope_text)],
            ),
        ):
            collected_events.append(ev)

        summary_text, structured_outcome = extract_review_summary(collected_events)

        if (
            isinstance(structured_outcome, dict)
            and structured_outcome.get("status") == "invalid_event"
        ):
            # Remove the rejected invalid session so it doesn't clutter history.
            try:
                await active_session_service.delete_session(
                    app_name=app_name,
                    user_id=user.email,
                    session_id=session.id,
                )
            except Exception:
                pass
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
            return {
                "status": "pending_approval",
                "session_id": session.id,
                "user_id": user.email,
                "interrupt_id": pending_item["interrupt_id"],
                "expense": pending_item["expense"],
                "ai_reviewed": pending_item["ai_reviewed"],
                "ai_review_note": pending_item["ai_review_note"],
                "review_reason": pending_item["review_reason"],
                "security_event": pending_item["security_event"],
                "redacted_pii_categories": redacted_categories,
                "message": summary_text,
            }

        return {
            "status": (
                structured_outcome.get("status", "completed")
                if isinstance(structured_outcome, dict)
                else "completed"
            ),
            "session_id": session.id,
            "user_id": user.email,
            "outcome": structured_outcome,
            "redacted_pii_categories": redacted_categories,
            "message": summary_text,
        }

    @fastapi_app.get("/api/my-expenses")
    async def list_my_expenses(request: Request) -> dict[str, Any]:
        """Lists claims submitted by the currently signed-in user."""
        user = _require_user(request)
        active_session_service = fastapi_app.state.session_service
        app_name = fastapi_app.state.adk_app.name

        list_resp = await active_session_service.list_sessions(
            app_name=app_name,
            user_id=user.email,
        )
        sessions = _get_field(list_resp, "sessions", default=[]) or []
        claims: list[dict[str, Any]] = []

        for summary in reversed(sessions):
            sess_id = str(_get_field(summary, "id", default=""))
            if not sess_id:
                continue
            full_session = await active_session_service.get_session(
                app_name=app_name,
                user_id=user.email,
                session_id=sess_id,
            )
            if full_session is None:
                continue
            state = _get_field(full_session, "state", default={}) or {}
            outcome = state.get("outcome")
            expense = state.get("expense")
            alert = state.get("alert")
            unresolved = extract_unresolved_requests(full_session)

            if isinstance(outcome, dict) and outcome.get("status") != "invalid_event":
                claims.append(
                    {
                        "session_id": sess_id,
                        "status": outcome.get("status"),
                        "expense": outcome.get("expense") or expense,
                        "reviewer": outcome.get("reviewer"),
                        "reason": outcome.get("reason"),
                        "ai_reviewed": outcome.get("ai_reviewed", True),
                        "ai_review_note": outcome.get("ai_review_note"),
                        "security_event": outcome.get("security_event", False),
                        "redacted_pii_categories": outcome.get(
                            "redacted_pii_categories", []
                        ),
                        "recorded_at": outcome.get("recorded_at"),
                    }
                )
            elif unresolved:
                item = unresolved[0]
                claims.append(
                    {
                        "session_id": sess_id,
                        "status": "pending_approval",
                        "expense": item.get("expense") or expense,
                        "reviewer": None,
                        "reason": item.get("review_reason")
                        or (alert.get("review_reason") if isinstance(alert, dict) else None)
                        or "Waiting for manager review.",
                        "ai_reviewed": item.get("ai_reviewed", True),
                        "ai_review_note": item.get("ai_review_note"),
                        "security_event": item.get("security_event", False),
                        "redacted_pii_categories": (
                            (item.get("security_report") or {}).get(
                                "redacted_categories", []
                            )
                        ),
                        "recorded_at": item.get("created_at"),
                    }
                )

        return {"claims": claims, "count": len(claims)}

    @fastapi_app.get("/api/pending")
    async def list_pending_approvals(request: Request) -> dict[str, Any]:
        """Lists all unresolved manager approval requests across sessions (managers only)."""
        manager = _require_manager(request)
        active_session_service = fastapi_app.state.session_service
        app_name = fastapi_app.state.adk_app.name

        list_resp = await active_session_service.list_sessions(
            app_name=app_name,
            user_id=None,
        )
        sessions = _get_field(list_resp, "sessions", default=[]) or []
        pending_items: list[dict[str, Any]] = []
        recent_decisions: list[dict[str, Any]] = []

        for summary in reversed(sessions):
            sess_id = str(_get_field(summary, "id", default=""))
            sess_user = str(_get_field(summary, "user_id", "userId", default=""))
            if not sess_id or not sess_user:
                continue

            full_session = await active_session_service.get_session(
                app_name=app_name,
                user_id=sess_user,
                session_id=sess_id,
            )
            if full_session is None:
                continue

            unresolved = extract_unresolved_requests(full_session)
            if unresolved:
                for item in unresolved:
                    submitter_email = str(
                        (item.get("expense") or {}).get("submitter") or ""
                    ).strip().lower()
                    owner_emails = {
                        e for e in (sess_user.strip().lower(), submitter_email) if e
                    }
                    item["is_own_claim"] = manager.email.lower() in owner_emails
                    pending_items.append(item)
            else:
                state = _get_field(full_session, "state", default={}) or {}
                outcome = state.get("outcome")
                if isinstance(outcome, dict) and outcome.get("status") in {
                    "auto_approved",
                    "approved",
                    "rejected",
                }:
                    recent_decisions.append(
                        {
                            "session_id": sess_id,
                            "user_id": sess_user,
                            **outcome,
                        }
                    )

        return {
            "pending": pending_items,
            "count": len(pending_items),
            "recent_decisions": recent_decisions[:20],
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
        """Resumes a paused in-process ADK workflow with a signed-in manager's decision.

        - Only signed-in managers may call this route.
        - Sends ``{"decision": "approved" | "rejected", "reviewer": ..., "reviewer_email": ..., "notes": ...}``
          matching the workflow's ``HumanDecision`` schema.
        - Uses the session's REAL ``user_id`` (never hardcoded ``default-user``).
        - Takes reviewer's name and email strictly from the verified Google login.
        - Blocks self-approval strictly by email match (403 Forbidden).
        """
        manager = _require_manager(request)
        active_runner: Runner = fastapi_app.state.runner

        full_session = await _find_session_for_action(session_id, body.user_id)
        if full_session is None:
            raise HTTPException(
                status_code=404,
                detail=f"Expense session '{session_id}' was not found.",
            )

        session_user_id = str(
            _get_field(full_session, "user_id", "userId", default="")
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
                detail="This expense claim has no pending approval matching that request ID (it may already be resolved).",
            )

        pending_item = matching[0]
        expense = pending_item.get("expense") or {}
        submitter_email = str(expense.get("submitter") or "").strip().lower()
        session_owner_email = session_user_id.strip().lower()

        # Self-approval check strictly by email only — compares the reviewer
        # against the email that owns the session (and the claim's submitter).
        owner_emails = {e for e in (session_owner_email, submitter_email) if e}
        if manager.email.lower() in owner_emails:
            raise HTTPException(
                status_code=403,
                detail="You cannot approve or reject your own expense claim.",
            )

        resume_response_payload = {
            "decision": body.decision,
            "reviewer": manager.name,
            "reviewer_email": manager.email,
            "notes": body.notes.strip(),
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
    session_service=services.get_session_service(),
    artifact_service=services.get_artifact_service(),
    validate_secret_now=False,
)


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run(app, host=host, port=port)
