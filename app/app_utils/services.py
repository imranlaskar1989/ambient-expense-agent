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
When ``EXPENSE_STORE_BACKEND=firestore`` (Google Cloud's free Starter Tier),
saves claims, shrunken receipt photos (< 1 MB), AND waiting ADK approvals
(via ADK's built-in ``FirestoreSessionService``) in Firestore with zero Cloud
Storage dependency.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

from google.adk.artifacts import InMemoryArtifactService

from expense_agent.receipts import create_receipt_store
from expense_agent.storage import (
    DEFAULT_DB_PATH,
    SqliteSessionService,
    create_expense_store,
)


def _use_firestore() -> bool:
    return (os.getenv("EXPENSE_STORE_BACKEND") or "sqlite").strip().lower() == "firestore"


def _resolved_db_path() -> Path:
    return Path(os.getenv("EXPENSE_DB_PATH", str(DEFAULT_DB_PATH)))


@functools.cache
def get_session_service():
    """Process-wide persistent ADK session service (SQLite locally, ADK FirestoreSessionService online)."""
    if _use_firestore():
        from google.adk.integrations.firestore.firestore_session_service import (
            FirestoreSessionService,
        )
        from google.cloud import firestore

        project = (os.getenv("GOOGLE_CLOUD_PROJECT") or "").strip() or None
        client = firestore.AsyncClient(project=project) if project else None
        return FirestoreSessionService(client=client)
    return SqliteSessionService(db_path=_resolved_db_path())


@functools.cache
def get_expense_store():
    """Process-wide persistent expense ledger (SQLite locally, Firestore online)."""
    return create_expense_store(db_path=None if _use_firestore() else _resolved_db_path())


@functools.cache
def get_receipt_store():
    """Process-wide receipt photo store (local data/receipts/ or Firestore receipts collection)."""
    return create_receipt_store()


@functools.cache
def get_artifact_service():
    """Process-wide in-memory artifact service (receipts live in local disk or Firestore)."""
    return InMemoryArtifactService()
