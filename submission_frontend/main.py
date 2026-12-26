"""Standalone FastAPI Manager Dashboard for Agent Runtime human-in-the-loop approvals.

Endpoints:
  - GET /                       : Serves the interactive glassmorphism Manager Dashboard UI.
  - GET /api/pending            : Queries ADK VertexAiSessionService across sessions and returns
                                  unresolved `adk_request_input` expense approval requests.
  - POST /api/action/{session_id}: Resumes a paused Agent Runtime session with the manager's
                                  approve/reject decision and returns the final compliance review.
"""

from __future__ import annotations

import inspect
import logging
import os
import re
from pathlib import Path
from typing import Any

import vertexai
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from google.adk.sessions import VertexAiSessionService
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from vertexai import agent_engines

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("manager_dashboard")

BASE_DIR = Path(__file__).resolve().parent
DASHBOARD_HTML_PATH = BASE_DIR / "static" / "index.html"

# Strict user ID enforced on resume to prevent session ownership mismatch errors.
STRICT_RESUME_USER_ID = "default-user"
REQUEST_INPUT_TOOL_NAME = "adk_request_input"

_RESOURCE_NAME_RE = re.compile(
    r"^projects/(?P<project>[^/]+)/locations/(?P<location>[^/]+)/reasoningEngines/(?P<engine_id>[^/]+)$"
)


class RuntimeConfig(BaseModel):
    """Resolved Google Cloud and Agent Runtime identifiers from environment variables."""

    project: str
    location: str
    engine_id: str
    resource_name: str


class ActionRequest(BaseModel):
    """Manager approval/rejection action payload."""

    interrupt_id: str = Field(..., min_length=1, description="The adk_request_input interrupt ID.")
    approved: bool = Field(..., description="True to approve the expense, False to reject it.")
    reviewer: str = Field(default="manager_dashboard", max_length=120)
    notes: str = Field(default="", max_length=1000)


def load_runtime_config() -> RuntimeConfig:
    """Reads GCP project, location, and AGENT_RUNTIME_ID from environment variables."""
    raw_runtime_id = (
        os.getenv("AGENT_RUNTIME_ID")
        or os.getenv("GOOGLE_CLOUD_AGENT_ENGINE_ID")
        or ""
    ).strip()
    env_project = (
        os.getenv("GOOGLE_CLOUD_PROJECT")
        or os.getenv("GCP_PROJECT")
        or os.getenv("PROJECT_ID")
        or ""
    ).strip()
    env_location = (
        os.getenv("GOOGLE_CLOUD_LOCATION")
        or os.getenv("GCP_LOCATION")
        or os.getenv("LOCATION")
        or "us-east1"
    ).strip()

    if not raw_runtime_id:
        raise HTTPException(
            status_code=503,
            detail=(
                "AGENT_RUNTIME_ID environment variable is not set. "
                "Configure AGENT_RUNTIME_ID and GOOGLE_CLOUD_PROJECT to connect to Agent Runtime."
            ),
        )

    match = _RESOURCE_NAME_RE.match(raw_runtime_id)
    if match:
        project = env_project or match.group("project")
        location = match.group("location")
        engine_id = match.group("engine_id")
        resource_name = raw_runtime_id
    else:
        if not env_project:
            raise HTTPException(
                status_code=503,
                detail=(
                    "GOOGLE_CLOUD_PROJECT environment variable is not set. "
                    "Provide GOOGLE_CLOUD_PROJECT or a full AGENT_RUNTIME_ID resource name."
                ),
            )
        project = env_project
        location = env_location
        engine_id = raw_runtime_id
        resource_name = (
            f"projects/{project}/locations/{location}/reasoningEngines/{engine_id}"
        )

    return RuntimeConfig(
        project=project,
        location=location,
        engine_id=engine_id,
        resource_name=resource_name,
    )


def get_session_service(cfg: RuntimeConfig) -> VertexAiSessionService:
    """Instantiates ADK's VertexAiSessionService for the configured Agent Runtime."""
    return VertexAiSessionService(
        project=cfg.project,
        location=cfg.location,
        agent_engine_id=cfg.engine_id,
    )


def get_remote_agent(cfg: RuntimeConfig) -> Any:
    """Initializes Vertex AI and fetches the remote Agent Runtime handle."""
    vertexai.init(project=cfg.project, location=cfg.location)
    return agent_engines.get(cfg.resource_name)


def _get_field(obj: Any, *names: str, default: Any = None) -> Any:
    """Reads an attribute or dict key across snake_case and camelCase variants."""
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
    """Converts Pydantic / protobuf-like objects to JSON-serializable primitives."""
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
    """Identifies unresolved `adk_request_input` function calls in a session's event history."""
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
                        "user_id": str(_get_field(session, "user_id", "userId", default=STRICT_RESUME_USER_ID)),
                        "call_id": str(call_id),
                        "interrupt_id": interrupt_id,
                        "message": str(args.get("message") or ""),
                        "alert_id": payload.get("alert_id"),
                        "expense": expense,
                        "threshold": payload.get("threshold"),
                        "risk_review": payload.get("risk_review"),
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
                    resp_body = _to_plain_dict(_get_field(fn_resp, "response", default={}) or {})
                    if isinstance(resp_body, dict):
                        for key in ("interruptId", "interrupt_id", "id"):
                            if resp_body.get(key):
                                resolved_ids.add(str(resp_body[key]))

    unresolved: list[dict[str, Any]] = []
    for call_id, item in pending_calls.items():
        if call_id not in resolved_ids and item["interrupt_id"] not in resolved_ids:
            unresolved.append(item)
    return unresolved


def extract_review_summary(events: list[dict[str, Any]]) -> tuple[str, dict[str, Any] | None]:
    """Extracts human-readable compliance review text and structured outcome from resume events."""
    messages: list[str] = []
    structured_outcome: dict[str, Any] | None = None

    for event in events:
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
        if isinstance(output, dict) and "status" in output and "expense" in output:
            structured_outcome = output

    if not messages and structured_outcome:
        expense = structured_outcome.get("expense") or {}
        messages.append(
            f"Expense {expense.get('expense_id', 'N/A')} marked "
            f"{str(structured_outcome.get('status', 'completed')).upper()} "
            f"by {structured_outcome.get('reviewer', 'reviewer')}. "
            f"{structured_outcome.get('reason', '')}".strip()
        )

    summary = "\n\n".join(messages) if messages else "Workflow resumed and completed on Agent Runtime."
    return summary, structured_outcome


app = FastAPI(
    title="Expense Approval Manager Dashboard",
    description="Standalone HITL Manager Dashboard backed by Vertex AI Agent Runtime and ADK VertexAiSessionService.",
    version="0.1.0",
)


@app.get("/health")
async def health() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard() -> HTMLResponse:
    """Serves the interactive glassmorphism Manager Dashboard HTML page."""
    if not DASHBOARD_HTML_PATH.exists():
        raise HTTPException(status_code=500, detail="Dashboard UI file is missing.")
    return HTMLResponse(content=DASHBOARD_HTML_PATH.read_text(encoding="utf-8"))


@app.get("/api/pending")
async def list_pending_approvals() -> dict[str, Any]:
    """Lists all unresolved `adk_request_input` approval requests across Agent Runtime sessions."""
    cfg = load_runtime_config()
    session_service = get_session_service(cfg)

    try:
        list_resp = await session_service.list_sessions(
            app_name=cfg.engine_id,
            user_id=None,
        )
    except Exception as exc:
        logger.exception("Failed to list sessions from VertexAiSessionService")
        raise HTTPException(
            status_code=502,
            detail=f"Failed to list Agent Runtime sessions: {exc}",
        ) from exc

    sessions = _get_field(list_resp, "sessions", default=[]) or []
    pending_items: list[dict[str, Any]] = []

    for summary in sessions:
        sess_id = str(_get_field(summary, "id", default=""))
        sess_user = str(
            _get_field(summary, "user_id", "userId", default=STRICT_RESUME_USER_ID)
        )
        if not sess_id:
            continue

        try:
            full_session = await session_service.get_session(
                app_name=cfg.engine_id,
                user_id=sess_user,
                session_id=sess_id,
            )
        except Exception as exc:
            logger.warning("Skipping session %s due to fetch error: %s", sess_id, exc)
            continue

        if full_session is not None:
            pending_items.extend(extract_unresolved_requests(full_session))

    return {
        "pending": pending_items,
        "count": len(pending_items),
        "project": cfg.project,
        "location": cfg.location,
        "agent_runtime_id": cfg.resource_name,
    }


@app.post("/api/action/{session_id}")
async def submit_approval_action(
    session_id: str,
    body: ActionRequest,
) -> dict[str, Any]:
    """Resumes a paused Agent Runtime session with the manager's approval or rejection.

    Passes the ADK `function_response` dict directly as the `message` argument to avoid
    duplicate parameter errors on the ADK runner, and enforces `user_id="default-user"`.
    """
    cfg = load_runtime_config()

    response_data: dict[str, Any] = {"approved": body.approved}
    if body.reviewer.strip():
        response_data["reviewer"] = body.reviewer.strip()
    if body.notes.strip():
        response_data["notes"] = body.notes.strip()

    resume_payload: dict[str, Any] = {
        "role": "user",
        "parts": [
            {
                "function_response": {
                    "id": body.interrupt_id,
                    "name": REQUEST_INPUT_TOOL_NAME,
                    "response": response_data,
                }
            }
        ],
    }

    try:
        remote_agent = await run_in_threadpool(get_remote_agent, cfg)
        collected_events: list[dict[str, Any]] = []

        if hasattr(remote_agent, "async_stream_query"):
            stream = remote_agent.async_stream_query(
                user_id=STRICT_RESUME_USER_ID,
                session_id=session_id,
                message=resume_payload,
            )
            if inspect.isawaitable(stream):
                stream = await stream
            async for event in stream:
                collected_events.append(_to_plain_dict(event))
        elif hasattr(remote_agent, "stream_query"):
            def _collect_sync() -> list[dict[str, Any]]:
                return [
                    _to_plain_dict(ev)
                    for ev in remote_agent.stream_query(
                        user_id=STRICT_RESUME_USER_ID,
                        session_id=session_id,
                        message=resume_payload,
                    )
                ]

            collected_events = await run_in_threadpool(_collect_sync)
        else:
            raise RuntimeError(
                "Remote Agent Runtime handle exposes neither async_stream_query nor stream_query."
            )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to resume session %s on Agent Runtime", session_id)
        raise HTTPException(
            status_code=502,
            detail=f"Failed to resume Agent Runtime session '{session_id}': {exc}",
        ) from exc

    review_summary, structured_outcome = extract_review_summary(collected_events)

    return {
        "status": "completed",
        "session_id": session_id,
        "user_id": STRICT_RESUME_USER_ID,
        "interrupt_id": body.interrupt_id,
        "decision": "approved" if body.approved else "rejected",
        "compliance_review": review_summary,
        "outcome": structured_outcome,
        "events": collected_events,
    }


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8081"))
    uvicorn.run(app, host=host, port=port)
