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

"""Local ADK 2.0 workflow trace generator with automated HITL resume.

Runs each scenario in an eval dataset through the local ``InMemoryRunner`` for
``expense_agent``, intercepts any ``RequestInput`` human-in-the-loop pause,
automates the human decision (approves clean requests, rejects prompt-injection
security events), and writes ``EvaluationDataset`` traces compatible with
``agents-cli eval grade``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google.adk.events.event import Event
from google.adk.runners import InMemoryRunner
from google.adk.workflow.utils._workflow_hitl_utils import (
    create_request_input_response,
)
from google.genai import types

from expense_agent.agent import RISK_REVIEW_INSTRUCTION
from expense_agent.agent import app as expense_app

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("eval.generate_traces")

DEFAULT_DATASET = Path("tests/eval/datasets/basic-dataset.json")
DEFAULT_OUTPUT = Path("artifacts/traces/generated_traces.json")


def _extract_interrupt(events: list[Event]) -> tuple[str | None, dict[str, Any] | None]:
    """Finds the first ``adk_request_input`` function call in a batch of events."""
    for ev in events:
        if ev.content and ev.content.parts:
            for part in ev.content.parts:
                if part.function_call and part.function_call.name == "adk_request_input":
                    return part.function_call.id, dict(part.function_call.args or {})
    return None, None


def _serialize_part(part: types.Part) -> dict[str, Any] | None:
    """Converts a google-genai Part into an EvaluationDataset-compatible dict."""
    if part.text:
        return {"text": part.text}
    if part.function_call:
        fc: dict[str, Any] = {
            "name": part.function_call.name,
            "args": dict(part.function_call.args or {}),
        }
        if part.function_call.id:
            fc["id"] = part.function_call.id
        return {"function_call": fc}
    if part.function_response:
        fr: dict[str, Any] = {
            "name": part.function_response.name,
            "response": dict(part.function_response.response or {}),
        }
        if part.function_response.id:
            fr["id"] = part.function_response.id
        return {"function_response": fr}
    return None


def _node_label(ev: Event) -> str:
    """Returns a concise node label from ADK's event metadata."""
    node_info = getattr(ev, "node_info", None)
    if node_info and getattr(node_info, "path", None):
        return str(node_info.path)
    return ev.author or "expense_agent"


def _serialize_adk_event(ev: Event) -> dict[str, Any] | None:
    """Serializes an ADK workflow Event into an EvaluationDataset AgentEvent dict.

    Ensures every significant node transition (routing, security checkpoint,
    LLM review, alert, HITL RequestInput, final outcome) carries a ``content``
    object so ``agents-cli eval grade`` preserves the full workflow trace for
    the LLM judges.
    """
    author = ev.author or "expense_agent"
    node_path = _node_label(ev)
    parts: list[dict[str, Any]] = []

    if ev.content and ev.content.parts:
        for part in ev.content.parts:
            serialized = _serialize_part(part)
            if serialized:
                parts.append(serialized)

    route = getattr(ev.actions, "route", None) if ev.actions else None
    state_delta = dict(ev.actions.state_delta) if (ev.actions and ev.actions.state_delta) else {}

    # Capture structured workflow node outputs, routes, and state updates even
    # when the function node emitted no user-facing text message.
    if not parts and (ev.output is not None or route is not None):
        node_record: dict[str, Any] = {"node": node_path}
        if route is not None:
            node_record["route"] = route
        if ev.output is not None:
            node_record["output"] = ev.output
        if state_delta:
            node_record["state_keys_updated"] = sorted(state_delta.keys())
            if "security_report" in state_delta:
                node_record["security_report"] = state_delta["security_report"]
        parts.append({"text": json.dumps(node_record)})

    if not parts:
        return None

    role = "user" if author == "user" else "model"
    return {
        "author": author,
        "content": {
            "role": role,
            "parts": parts,
        },
    }


def _extract_final_text(events: list[Event]) -> str:
    """Extracts the last user-facing text message (or serialized output) from events."""
    for ev in reversed(events):
        if ev.content and ev.content.parts:
            texts = [p.text for p in ev.content.parts if p.text]
            if texts:
                return "\n".join(texts)
    for ev in reversed(events):
        if ev.output is not None:
            return json.dumps(ev.output)
    return ""


async def _run_single_case(
    runner: InMemoryRunner, case: dict[str, Any]
) -> dict[str, Any]:
    """Runs one eval case through the local workflow runner, automating HITL if paused."""
    case_id = case["eval_case_id"]
    prompt = case["prompt"]
    prompt_text = "\n".join(
        p["text"] for p in (prompt.get("parts") or []) if "text" in p
    )

    session = await runner.session_service.create_session(
        app_name=expense_app.name,
        user_id=f"eval-{case_id}",
    )

    # Turn 0: initial expense event.
    user_content = types.Content(
        role="user", parts=[types.Part.from_text(text=prompt_text)]
    )
    run1_events = [
        ev
        async for ev in runner.run_async(
            user_id=session.user_id,
            session_id=session.id,
            new_message=user_content,
        )
    ]

    turn0_events: list[dict[str, Any]] = [
        {
            "author": "user",
            "content": {
                "role": "user",
                "parts": [{"text": prompt_text}],
            },
        }
    ]
    for ev in run1_events:
        serialized = _serialize_adk_event(ev)
        if serialized:
            turn0_events.append(serialized)

    turns: list[dict[str, Any]] = [
        {
            "turn_index": 0,
            "turn_id": "turn_0",
            "events": turn0_events,
        }
    ]

    # Check if the workflow paused at RequestInput for human-in-the-loop approval.
    interrupt_id, interrupt_args = _extract_interrupt(run1_events)
    all_events = list(run1_events)

    if interrupt_id is not None:
        payload = (interrupt_args or {}).get("payload") or {}
        is_security_event = bool(payload.get("security_event"))
        if is_security_event:
            automated_decision = {
                "decision": "rejected",
                "reviewer": "eval-security-reviewer@company.com",
                "notes": (
                    "Automated eval decision: rejected due to flagged prompt-injection "
                    "security event."
                ),
            }
        else:
            automated_decision = {
                "decision": "approved",
                "reviewer": "eval-finance-reviewer@company.com",
                "notes": (
                    "Automated eval decision: approved clean high-value expense after "
                    "reviewing alert and risk assessment."
                ),
            }

        logger.info(
            "[%s] Intercepted HITL RequestInput (%s, security_event=%s) -> %s",
            case_id,
            interrupt_id,
            is_security_event,
            automated_decision["decision"],
        )

        resume_part = create_request_input_response(interrupt_id, automated_decision)
        run2_events = [
            ev
            async for ev in runner.run_async(
                user_id=session.user_id,
                session_id=session.id,
                new_message=types.Content(role="user", parts=[resume_part]),
            )
        ]
        all_events.extend(run2_events)

        turn1_events: list[dict[str, Any]] = [
            {
                "author": "user",
                "content": {
                    "role": "user",
                    "parts": [
                        {
                            "function_response": {
                                "id": interrupt_id,
                                "name": "adk_request_input",
                                "response": automated_decision,
                            }
                        }
                    ],
                },
            }
        ]
        for ev in run2_events:
            serialized = _serialize_adk_event(ev)
            if serialized:
                turn1_events.append(serialized)

        turns.append(
            {
                "turn_index": 1,
                "turn_id": "turn_1",
                "events": turn1_events,
            }
        )
    else:
        logger.info("[%s] Completed in single turn without HITL pause.", case_id)

    final_text = _extract_final_text(all_events)

    return {
        "eval_case_id": case_id,
        "prompt": prompt,
        "responses": [
            {
                "response": {
                    "role": "model",
                    "parts": [{"text": final_text}],
                }
            }
        ],
        "agent_data": {
            "agents": {
                "expense_agent": {
                    "agent_id": "expense_agent",
                    "agent_type": "Workflow",
                    "description": (
                        "ADK 2.0 graph workflow for ambient expense approval with "
                        "Python threshold routing, PII scrubbing, prompt-injection "
                        "defense, LLM risk review, and RequestInput HITL."
                    ),
                },
                "risk_reviewer": {
                    "agent_id": "risk_reviewer",
                    "agent_type": "LlmAgent",
                    "instruction": RISK_REVIEW_INSTRUCTION,
                },
            },
            "turns": turns,
        },
    }


async def generate_traces(dataset_path: Path, output_path: Path) -> Path:
    """Runs all scenarios in ``dataset_path`` and writes traces to ``output_path``."""
    load_dotenv()

    raw_dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    eval_cases = raw_dataset.get("eval_cases") or []
    if not eval_cases:
        raise ValueError(f"No eval_cases found in {dataset_path}")

    runner = InMemoryRunner(app=expense_app)
    populated_cases: list[dict[str, Any]] = []
    for case in eval_cases:
        logger.info("Running eval case: %s", case["eval_case_id"])
        populated = await _run_single_case(runner, case)
        populated_cases.append(populated)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    trace_dataset = {"eval_cases": populated_cases}
    output_path.write_text(
        json.dumps(trace_dataset, indent=2) + "\n", encoding="utf-8"
    )
    logger.info(
        "Wrote %d populated trace(s) to %s", len(populated_cases), output_path
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate local ADK 2.0 workflow traces with automated HITL."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to the input eval dataset JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Path to write the generated traces JSON.",
    )
    args = parser.parse_args()
    asyncio.run(generate_traces(args.dataset, args.output))


if __name__ == "__main__":
    main()
