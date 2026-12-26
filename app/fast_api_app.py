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

"""Ambient event-driven FastAPI service for the expense-approval workflow.

Exposes ADK's Pub/Sub push trigger endpoint (``POST /apps/{app_name}/trigger/pubsub``)
on port 8080 with chat Web UI disabled (``web=False``), cloud telemetry disabled
(``otel_to_cloud=False``), standard Python console logging, and automatic
normalization of fully-qualified Pub/Sub subscription paths into short names so
session records stay clean and readable.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
from collections.abc import AsyncIterator
from typing import Any

from a2a.server.tasks import InMemoryTaskStore
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from google.adk.cli.fast_api import get_fast_api_app
from google.adk.cli.trigger_routes import GoogleOidcVerifier
from google.adk.runners import Runner
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.app_utils import services
from app.app_utils.a2a import attach_a2a_routes
from app.app_utils.reasoning_engine_adapter import attach_reasoning_engine_routes

load_dotenv()

# Standard Python console logging (developer checklist).
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("ambient_expense_agent")

allow_origins = (
    os.getenv("ALLOW_ORIGINS", "").split(",") if os.getenv("ALLOW_ORIGINS") else None
)
# Local ambient mode: disable Cloud Trace / Cloud Logging OTel export.
otel_to_cloud = False

AGENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def normalize_subscription_name(subscription: str | None) -> str | None:
    """Normalizes a full Pub/Sub subscription path to its short subscription name.

    Example:
        ``"projects/my-project/subscriptions/expense-reports-sub"``
        -> ``"expense-reports-sub"``
    """
    if not subscription:
        return subscription
    cleaned = subscription.strip().strip("/")
    if not cleaned:
        return subscription
    return cleaned.rsplit("/", 1)[-1]


class PubSubSubscriptionNormalizerMiddleware:
    """Pure ASGI middleware that shortens Pub/Sub subscription paths before routing.

    Pub/Sub push deliveries include a fully-qualified path such as
    ``projects/<project>/subscriptions/<name>``. ADK's trigger handler derives
    the session ``user_id`` directly from ``subscription``, so normalizing it
    here keeps session records readable (e.g. ``expense-reports-sub`` instead
    of ``projects--<project>--subscriptions--expense-reports-sub``).
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or not scope.get("path", "").endswith("/trigger/pubsub")
        ):
            await self.app(scope, receive, send)
            return

        chunks: list[bytes] = []
        while True:
            message = await receive()
            if message["type"] == "http.request":
                chunks.append(message.get("body", b""))
                if not message.get("more_body", False):
                    break
            elif message["type"] == "http.disconnect":
                break

        raw_body = b"".join(chunks)
        updated_body = raw_body

        try:
            payload: Any = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            payload = None

        if isinstance(payload, dict) and isinstance(payload.get("subscription"), str):
            raw_sub = payload["subscription"]
            short_sub = normalize_subscription_name(raw_sub)
            if short_sub and short_sub != raw_sub:
                payload["subscription"] = short_sub
                updated_body = json.dumps(payload).encode("utf-8")
                logger.info(
                    "Normalized Pub/Sub subscription '%s' -> '%s'",
                    raw_sub,
                    short_sub,
                )

        # Update Content-Length header when the body length changed.
        if updated_body != raw_body:
            headers = [
                (k, v)
                for k, v in scope.get("headers", [])
                if k.lower() != b"content-length"
            ]
            headers.append((b"content-length", str(len(updated_body)).encode("ascii")))
            scope = {**scope, "headers": headers}

        body_sent = False

        async def normalized_receive() -> Message:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {
                    "type": "http.request",
                    "body": updated_body,
                    "more_body": False,
                }
            return {"type": "http.request", "body": b"", "more_body": False}

        await self.app(scope, normalized_receive, send)


def _build_trigger_auth_verifier():
    """Returns OIDC verifier when TRIGGER_OIDC_AUDIENCE is set, else local dev pass-through."""
    audience = os.getenv("TRIGGER_OIDC_AUDIENCE")
    if audience:
        allowed_raw = os.getenv("TRIGGER_OIDC_SERVICE_ACCOUNTS", "")
        allowed = [s.strip() for s in allowed_raw.split(",") if s.strip()] or None
        logger.info("Pub/Sub trigger auth enabled via Google OIDC (audience=%s)", audience)
        return GoogleOidcVerifier(audience=audience, allowed_emails=allowed)

    async def _allow_local_trigger(request: Request) -> None:
        logger.debug("Accepting local Pub/Sub trigger request on %s", request.url.path)

    logger.info(
        "Pub/Sub trigger running in local mode (set TRIGGER_OIDC_AUDIENCE for OIDC auth)."
    )
    return _allow_local_trigger


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    from app.agent import app as adk_app
    from app.agent import root_agent

    runner = Runner(
        app=adk_app,
        session_service=services.get_session_service(),
        artifact_service=services.get_artifact_service(),
        auto_create_session=True,
    )
    app.state.runner = runner
    app.state.agent_app_name = adk_app.name
    await attach_a2a_routes(
        app,
        agent=root_agent,
        runner=runner,
        task_store=InMemoryTaskStore(),
        rpc_path=f"/a2a/{adk_app.name}",
    )
    logger.info("Ambient expense-approval service ready for Pub/Sub triggers.")
    yield


app: FastAPI = get_fast_api_app(
    agents_dir=AGENT_DIR,
    web=False,
    artifact_service_uri=services.ARTIFACT_SERVICE_URI,
    allow_origins=allow_origins,
    session_service_uri=services.SESSION_SERVICE_URI,
    otel_to_cloud=otel_to_cloud,
    trigger_sources=["pubsub"],
    trigger_auth_verifier=_build_trigger_auth_verifier(),
    lifespan=lifespan,
)
app.add_middleware(PubSubSubscriptionNormalizerMiddleware)
attach_reasoning_engine_routes(app)
app.title = "ambient-expense-agent"
app.description = "Ambient Pub/Sub event-driven service for the expense-approval workflow"


@app.get("/")
async def service_info() -> dict[str, Any]:
    """Root health and discovery endpoint for Cloud Run / container hosts."""
    return {
        "service": app.title,
        "status": "ok",
        "endpoints": {
            "health": "/health",
            "docs": "/docs",
            "pubsub_trigger": "/apps/app/trigger/pubsub",
            "adk_sse": "/run_sse",
            "a2a_card": "/a2a/app/.well-known/agent-card.json",
        },
    }


# Main execution
if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run(app, host=host, port=port)
