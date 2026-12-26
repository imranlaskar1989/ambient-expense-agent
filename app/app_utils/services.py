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

"""Process-wide persistent services for the unified in-process Expense Approval App.

Defaults to local SQLite (``data/expenses.db``) and local receipt storage
(``data/receipts/``) so restarts lose nothing and local use costs ₹0.
Supports Google Cloud Firestore + Cloud Storage on Starter Tier when configured.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

from google.adk.artifacts import GcsArtifactService, InMemoryArtifactService

from expense_agent.receipts import create_receipt_store
from expense_agent.storage import (
    DEFAULT_DB_PATH,
    SqliteSessionService,
    create_expense_store,
)


def _resolved_db_path() -> Path:
    return Path(os.getenv("EXPENSE_DB_PATH", str(DEFAULT_DB_PATH)))


@functools.cache
def get_session_service():
    """Process-wide persistent SQLite ADK session service (waiting approvals survive restarts)."""
    return SqliteSessionService(db_path=_resolved_db_path())


@functools.cache
def get_expense_store():
    """Process-wide persistent expense ledger (SQLite locally, Firestore optionally)."""
    return create_expense_store(
        db_path=None
        if (os.getenv("EXPENSE_STORE_BACKEND") or "").strip().lower() == "firestore"
        else _resolved_db_path()
    )


@functools.cache
def get_receipt_store():
    """Process-wide receipt photo store (local data/receipts/ or GCS bucket)."""
    return create_receipt_store()


@functools.cache
def get_artifact_service():
    """Process-wide artifact service: GCS when a bucket is set, else in-memory."""
    if bucket := os.environ.get("LOGS_BUCKET_NAME"):
        return GcsArtifactService(bucket_name=bucket)
    return InMemoryArtifactService()
