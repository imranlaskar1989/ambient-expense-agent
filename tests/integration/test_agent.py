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

"""Integration test for the in-process ADK workflow stream (no paid Gemini call)."""

from __future__ import annotations

import json

from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from app.agent import root_agent
from made_up_dates import days_ago


def test_agent_stream_with_made_up_inr_claim() -> None:
    """Runs the real root_agent in-process on a made-up under-limit INR claim."""
    session_service = InMemorySessionService()
    session = session_service.create_session_sync(
        user_id="ananya@example.com", app_name="test"
    )
    runner = Runner(
        agent=root_agent, session_service=session_service, app_name="test"
    )

    claim = {
        "data": {
            "expense_id": "EXP-STREAM-1",
            "amount": 450.0,
            "currency": "INR",
            "submitter": "ananya@example.com",
            "category": "meals",
            "description": "Team snacks in Bengaluru",
            "date": days_ago(7),
        }
    }
    message = types.Content(
        role="user", parts=[types.Part.from_text(text=json.dumps(claim))]
    )

    events = list(
        runner.run(
            new_message=message,
            user_id="ananya@example.com",
            session_id=session.id,
            run_config=RunConfig(streaming_mode=StreamingMode.SSE),
        )
    )
    assert len(events) > 0, "Expected at least one event"
    texts = [
        part.text
        for event in events
        if event.content and event.content.parts
        for part in event.content.parts
        if part.text
    ]
    assert any("AUTO-APPROVED" in t and "₹450.00" in t for t in texts)
