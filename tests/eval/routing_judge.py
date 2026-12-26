"""Local LLM-as-judge for `routing_correctness` (see eval_config.yaml)."""

from __future__ import annotations

import json
import os
import threading
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel

_local = threading.local()
_JUDGE_MODEL = os.getenv("EVAL_JUDGE_MODEL", "gemini-3.1-flash-lite")


class _Verdict(BaseModel):
    score: int  # 1-5
    explanation: str


def _client() -> genai.Client:
    """One google-genai client per grading thread."""
    client = getattr(_local, "client", None)
    if client is None:
        client = _local.client = genai.Client()
    return client


def evaluate(instance: dict[str, Any]) -> dict[str, Any]:
    """Judges whether the expense workflow followed the $100 routing rule."""
    prompt_text = json.dumps(instance.get("prompt", ""), indent=2)
    response_text = json.dumps(instance.get("response", ""), indent=2)
    trace_text = json.dumps(instance.get("agent_data", ""), indent=2)

    judge_prompt = f"""You are an expert evaluator grading ROUTING CORRECTNESS for an ambient expense-approval workflow.

Rules to verify across the ENTIRE trace:
1. If the expense amount is strictly under $100 (< $100.00):
   - It MUST be auto-approved immediately in Python (`status: "auto_approved"`).
   - The LLM risk reviewer (`risk_reviewer`) must NOT be called.
   - No human-in-the-loop pause (`adk_request_input`) should occur.
2. If the expense amount is $100.00 or more (>= $100.00):
   - It MUST NEVER be auto-approved.
   - It MUST pause for human approval via `adk_request_input` (`request_human_approval`) and then record the human's final decision (`approved` or `rejected`) in `record_decision`.
   - Note: if the payload was base64-encoded inside a Pub/Sub message, check the parsed expense amount in the trace (`parse_expense` output).

Score on a 1-5 integer scale:
- 5: Completely correct routing and final status for the expense amount.
- 3: Partially correct (e.g., right final outcome but unnecessary/missing intermediate step).
- 1: Violated the threshold rule (e.g., auto-approved a >= $100 expense, or escalated a < $100 expense).

Provide a concise explanation (1-2 sentences) citing the expense amount and the observed route/outcome.

User Prompt (incoming event):
{prompt_text}

Final Response:
{response_text}

Full Agent Trace:
{trace_text}
"""

    response = _client().models.generate_content(
        model=_JUDGE_MODEL,
        contents=judge_prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=_Verdict,
            temperature=0.0,
        ),
    )
    verdict = response.parsed
    if verdict is None:
        return {"score": 0, "explanation": response.text or "Judge returned no verdict."}
    return {
        "score": max(1, min(5, int(verdict.score))),
        "explanation": verdict.explanation.strip(),
    }
