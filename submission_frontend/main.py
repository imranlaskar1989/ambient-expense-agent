"""Compatibility entrypoint for the unified Expense Approval App.

The employee submission form, manager dashboard, and ADK 2.0 workflow now run
together as a single unified FastAPI app using an in-process ADK Runner (no
Vertex AI Agent Runtime dependency), fitting Google Cloud's no-cost Starter Tier.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.fast_api_app import (  # noqa: E402
    ActionRequest,
    ExpenseSubmissionRequest,
    app,
    create_app,
    extract_review_summary,
    extract_unresolved_requests,
)

__all__ = [
    "ActionRequest",
    "ExpenseSubmissionRequest",
    "app",
    "create_app",
    "extract_review_summary",
    "extract_unresolved_requests",
]

if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8080"))
    uvicorn.run(app, host=host, port=port)
