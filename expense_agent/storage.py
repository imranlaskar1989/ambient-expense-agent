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

"""Persistent Starter-Tier storage for expenses, decisions, and waiting ADK approvals.

Defaults to local SQLite (``data/expenses.db`` — 100% free, zero setup, survives
restarts). Also supports Google Cloud Firestore Native mode (Always Free tier:
1 GiB storage + 50,000 reads and 20,000 writes/day) when
``EXPENSE_STORE_BACKEND=firestore``.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import sqlite3
import threading
import time
import uuid
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from google.adk.events.event import Event
from google.adk.sessions.base_session_service import (
    BaseSessionService,
    GetSessionConfig,
    ListSessionsResponse,
)
from google.adk.sessions.session import Session

from .shops import could_be_same_shop

logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
DEFAULT_DB_PATH = Path(os.getenv("EXPENSE_DB_PATH", "data/expenses.db"))


def _parse_submission_ist_date(created_at: str | None) -> date | None:
    """Converts an ISO-8601 UTC/offset timestamp string into its calendar date in IST."""
    if not created_at:
        return None
    try:
        dt = datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.astimezone(IST).date()
    except ValueError:
        return None


class ClaimAlreadyExistsError(Exception):
    """A new claim used an ID that is already saved. The saved claim is left alone."""


def _compute_7_day_totals(
    rows: list[dict[str, Any]],
    *,
    reference_bill_date: str,
    reference_submission_date: date | None,
    threshold: float,
    exclude_expense_id: str | None,
) -> dict[str, Any]:
    """Computes 7-day rolling small-claim totals by BOTH bill date AND submission day."""
    try:
        ref_bill = date.fromisoformat(reference_bill_date.strip())
    except ValueError:
        ref_bill = None

    ref_sub = reference_submission_date or datetime.now(IST).date()

    bill_total = 0.0
    bill_matches: list[dict[str, Any]] = []
    sub_total = 0.0
    sub_matches: list[dict[str, Any]] = []

    for row in rows:
        if exclude_expense_id and row.get("expense_id") == exclude_expense_id:
            continue
        if row.get("status") == "rejected":
            continue
        if str(row.get("currency", "")).upper() != "INR":
            continue
        amount = float(row.get("amount", 0.0))
        if amount >= threshold:
            continue

        # 1) Count by bill date (7 inclusive days: within 6 days of claim bill date)
        if ref_bill is not None:
            try:
                claim_bill_dt = date.fromisoformat(str(row.get("date") or ""))
                if abs((ref_bill - claim_bill_dt).days) <= 6:
                    bill_total += amount
                    bill_matches.append(row)
            except ValueError:
                pass

        # 2) Count by submission day (7 inclusive days ending on reference_submission_date)
        sub_dt = _parse_submission_ist_date(row.get("created_at"))
        if sub_dt is not None and abs((ref_sub - sub_dt).days) <= 6:
            sub_total += amount
            sub_matches.append(row)

    return {
        "bill_date_total": round(bill_total, 2),
        "bill_date_claims": bill_matches,
        "submission_date_total": round(sub_total, 2),
        "submission_date_claims": sub_matches,
    }


_UPDATE_SAVED_CLAIM_SQL = """
    ON CONFLICT(expense_id) DO UPDATE SET
        status=excluded.status,
        reviewer=excluded.reviewer,
        reviewer_email=excluded.reviewer_email,
        reason=excluded.reason,
        manager_notes=excluded.manager_notes,
        ai_reviewed=excluded.ai_reviewed,
        ai_review_note=excluded.ai_review_note,
        review_reason=excluded.review_reason,
        employee_review_reason=excluded.employee_review_reason,
        security_event=excluded.security_event,
        redacted_pii_categories=excluded.redacted_pii_categories,
        risk_review=excluded.risk_review,
        security_report=excluded.security_report,
        receipt_info=excluded.receipt_info,
        receipt_hash=excluded.receipt_hash,
        ai_steps=excluded.ai_steps,
        interrupt_id=excluded.interrupt_id,
        call_id=excluded.call_id,
        alert_id=excluded.alert_id,
        updated_at=excluded.updated_at
"""


class SqliteExpenseStore:
    """Durable SQLite store for claims, decisions, AI steps, dedup, and 7-day totals."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS expenses (
                    expense_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    submitter TEXT NOT NULL,
                    amount REAL NOT NULL,
                    currency TEXT NOT NULL,
                    category TEXT NOT NULL,
                    shop TEXT NOT NULL DEFAULT '',
                    description TEXT NOT NULL,
                    date TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reviewer TEXT,
                    reviewer_email TEXT DEFAULT '',
                    reason TEXT,
                    manager_notes TEXT NOT NULL DEFAULT '',
                    ai_reviewed INTEGER NOT NULL DEFAULT 1,
                    ai_review_note TEXT,
                    review_reason TEXT,
                    employee_review_reason TEXT,
                    security_event INTEGER NOT NULL DEFAULT 0,
                    redacted_pii_categories TEXT NOT NULL DEFAULT '[]',
                    risk_review TEXT,
                    security_report TEXT,
                    receipt_info TEXT,
                    receipt_hash TEXT NOT NULL DEFAULT '',
                    ai_steps TEXT NOT NULL DEFAULT '[]',
                    interrupt_id TEXT,
                    call_id TEXT,
                    alert_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            # Safe migration if upgrading an earlier local SQLite file.
            cols = {
                r["name"]
                for r in conn.execute("PRAGMA table_info(expenses)").fetchall()
            }
            if "receipt_hash" not in cols:
                conn.execute(
                    "ALTER TABLE expenses ADD COLUMN receipt_hash TEXT NOT NULL DEFAULT ''"
                )
            if "employee_review_reason" not in cols:
                conn.execute(
                    "ALTER TABLE expenses ADD COLUMN employee_review_reason TEXT"
                )
            if "manager_notes" not in cols:
                conn.execute(
                    "ALTER TABLE expenses ADD COLUMN manager_notes TEXT NOT NULL DEFAULT ''"
                )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_expenses_submitter_date ON expenses(submitter, date)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_expenses_status ON expenses(status)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_expenses_session_id ON expenses(session_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_expenses_receipt_hash ON expenses(receipt_hash)"
            )

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "expense_id": row["expense_id"],
            "session_id": row["session_id"],
            "user_id": row["user_id"],
            "submitter": row["submitter"],
            "amount": float(row["amount"]),
            "currency": row["currency"],
            "category": row["category"],
            "shop": row["shop"] or "",
            "description": row["description"],
            "date": row["date"],
            "status": row["status"],
            "reviewer": row["reviewer"],
            "reviewer_email": row["reviewer_email"] or "",
            "reason": row["reason"],
            "manager_notes": row["manager_notes"] or "",
            "ai_reviewed": bool(row["ai_reviewed"]),
            "ai_review_note": row["ai_review_note"],
            "review_reason": row["review_reason"],
            "employee_review_reason": row["employee_review_reason"],
            "security_event": bool(row["security_event"]),
            "redacted_pii_categories": json.loads(row["redacted_pii_categories"] or "[]"),
            "risk_review": json.loads(row["risk_review"]) if row["risk_review"] else None,
            "security_report": (
                json.loads(row["security_report"]) if row["security_report"] else None
            ),
            "receipt_info": (
                json.loads(row["receipt_info"]) if row["receipt_info"] else None
            ),
            "receipt_hash": row["receipt_hash"] or "",
            "ai_steps": json.loads(row["ai_steps"] or "[]"),
            "interrupt_id": row["interrupt_id"],
            "call_id": row["call_id"],
            "alert_id": row["alert_id"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get_by_expense_id(self, expense_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM expenses WHERE expense_id = ?",
                (expense_id.strip(),),
            ).fetchone()
            return self._row_to_dict(row) if row else None

    def get_by_session_id(self, session_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM expenses WHERE session_id = ?",
                (session_id.strip(),),
            ).fetchone()
            return self._row_to_dict(row) if row else None

    def find_duplicate_bill(
        self,
        *,
        submitter_email: str,
        amount: float,
        bill_date: str,
        shop: str,
        exclude_expense_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Finds an earlier claim (including rejected ones) by the same person with the same amount, date, and shop."""
        rows = self.list_by_submitter(submitter_email, limit=None)
        matches: list[dict[str, Any]] = []
        for row in rows:
            if exclude_expense_id and row["expense_id"] == exclude_expense_id:
                continue
            if row["date"].strip() != bill_date.strip():
                continue
            if abs(float(row["amount"]) - float(amount)) > 0.01:
                continue
            if could_be_same_shop(row.get("shop"), shop):
                matches.append(row)
        if not matches:
            return None
        for match in matches:
            if match.get("status") == "rejected":
                return match
        return matches[0]

    def find_duplicate_receipt_hash(
        self,
        receipt_hash: str,
        *,
        exclude_expense_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Finds ANY earlier claim (including rejected ones) from ANY user with the same receipt photo hash."""
        cleaned = (receipt_hash or "").strip()
        if not cleaned:
            return None
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM expenses
                WHERE receipt_hash = ?
                ORDER BY created_at ASC
                """,
                (cleaned,),
            ).fetchall()
            matches: list[dict[str, Any]] = []
            for r in rows:
                d = self._row_to_dict(r)
                if exclude_expense_id and d["expense_id"] == exclude_expense_id:
                    continue
                matches.append(d)
        if not matches:
            return None
        for match in matches:
            if match.get("status") == "rejected":
                return match
        return matches[0]

    def create_claim(self, record: dict[str, Any]) -> None:
        """Adds a NEW claim. Never changes a claim that is already saved.

        Without this rule, a second claim that ends up with the same ID could
        turn someone's waiting claim into an approved one.
        """
        try:
            self._write_claim(record, update_existing=False)
        except sqlite3.IntegrityError as exc:
            if exc.sqlite_errorcode == sqlite3.SQLITE_CONSTRAINT_PRIMARYKEY:
                raise ClaimAlreadyExistsError(record["expense_id"]) from exc
            raise

    def save_claim(self, record: dict[str, Any]) -> None:
        """Saves the latest state of a claim (for example, a manager's decision)."""
        self._write_claim(record, update_existing=True)

    def _write_claim(self, record: dict[str, Any], *, update_existing: bool) -> None:
        now = datetime.now(UTC).isoformat()
        created_at = record.get("created_at") or now
        # Always "now": this is the time the manager's list shows for a decision.
        updated_at = now
        receipt_info = record.get("receipt_info")
        receipt_hash = record.get("receipt_hash") or (
            receipt_info.get("receipt_hash", "")
            if isinstance(receipt_info, dict)
            else ""
        )
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO expenses (
                    expense_id, session_id, user_id, submitter, amount, currency,
                    category, shop, description, date, status, reviewer, reviewer_email,
                    reason, manager_notes, ai_reviewed, ai_review_note, review_reason,
                    employee_review_reason, security_event,
                    redacted_pii_categories, risk_review, security_report, receipt_info,
                    receipt_hash, ai_steps, interrupt_id, call_id, alert_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """
                + (_UPDATE_SAVED_CLAIM_SQL if update_existing else ""),
                (
                    record["expense_id"],
                    record["session_id"],
                    record["user_id"],
                    record["submitter"],
                    float(record["amount"]),
                    record["currency"],
                    record["category"],
                    record.get("shop") or "",
                    record["description"],
                    record["date"],
                    record["status"],
                    record.get("reviewer"),
                    record.get("reviewer_email") or "",
                    record.get("reason"),
                    record.get("manager_notes") or "",
                    1 if record.get("ai_reviewed", True) else 0,
                    record.get("ai_review_note"),
                    record.get("review_reason"),
                    record.get("employee_review_reason"),
                    1 if record.get("security_event", False) else 0,
                    json.dumps(record.get("redacted_pii_categories") or []),
                    (
                        json.dumps(record["risk_review"])
                        if record.get("risk_review") is not None
                        else None
                    ),
                    (
                        json.dumps(record["security_report"])
                        if record.get("security_report") is not None
                        else None
                    ),
                    (
                        json.dumps(receipt_info)
                        if receipt_info is not None
                        else None
                    ),
                    receipt_hash,
                    json.dumps(record.get("ai_steps") or []),
                    record.get("interrupt_id"),
                    record.get("call_id"),
                    record.get("alert_id"),
                    created_at,
                    updated_at,
                ),
            )

    def list_by_submitter(
        self, submitter_email: str, *, limit: int | None = 50
    ) -> list[dict[str, Any]]:
        """Returns the person's claims, newest first. ``limit=None`` returns all of them.

        The money checks need all of them: with a limit, many tiny claims could
        push the older ones out of sight and start a fresh ₹2,000.
        """
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM expenses
                WHERE LOWER(submitter) = LOWER(?)
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (submitter_email.strip(), -1 if limit is None else limit),
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def list_recent_by_submitter(
        self,
        submitter_email: str,
        *,
        days: int = 30,
        limit: int = 20,
        exclude_expense_id: str | None = None,
    ) -> list[dict[str, Any]]:
        all_rows = self.list_by_submitter(submitter_email, limit=200)
        cutoff = date.today() - timedelta(days=max(1, days))
        results: list[dict[str, Any]] = []
        for row in all_rows:
            if exclude_expense_id and row["expense_id"] == exclude_expense_id:
                continue
            try:
                parsed = date.fromisoformat(row["date"])
            except ValueError:
                parsed = None
            if parsed is None or parsed >= cutoff:
                results.append(row)
            if len(results) >= limit:
                break
        return results

    def sum_small_inr_claims_within_7_days(
        self,
        submitter_email: str,
        *,
        reference_date: str,
        submission_date: date | None = None,
        threshold: float = 2000.0,
        exclude_expense_id: str | None = None,
    ) -> dict[str, Any]:
        """Sums small (< threshold) INR claims within 7 days by BOTH bill date and submission day."""
        rows = self.list_by_submitter(submitter_email, limit=None)
        return _compute_7_day_totals(
            rows,
            reference_bill_date=reference_date,
            reference_submission_date=submission_date,
            threshold=threshold,
            exclude_expense_id=exclude_expense_id,
        )

    def list_pending(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM expenses
                WHERE status = 'pending_approval'
                ORDER BY created_at DESC
                """
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def list_recent_decisions(self, *, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM expenses
                WHERE status IN ('auto_approved', 'approved', 'rejected')
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]


class SqliteSessionService(BaseSessionService):
    """Zero-dependency SQLite ADK SessionService so paused approvals survive restarts."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS adk_sessions (
                    app_name TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    last_update_time REAL NOT NULL,
                    session_json TEXT NOT NULL,
                    PRIMARY KEY (app_name, user_id, session_id)
                )
                """
            )

    def _save_session(self, session: Session) -> None:
        payload = session.model_dump_json()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO adk_sessions (app_name, user_id, session_id, last_update_time, session_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(app_name, user_id, session_id) DO UPDATE SET
                    last_update_time=excluded.last_update_time,
                    session_json=excluded.session_json
                """,
                (
                    session.app_name,
                    session.user_id,
                    session.id,
                    float(session.last_update_time or time.time()),
                    payload,
                ),
            )

    async def create_session(
        self,
        *,
        app_name: str,
        user_id: str,
        state: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> Session:
        sid = session_id.strip() if session_id else str(uuid.uuid4())
        session = Session(
            id=sid,
            app_name=app_name,
            user_id=user_id,
            state=copy.deepcopy(state) if state else {},
            events=[],
            last_update_time=time.time(),
        )
        self._save_session(session)
        return Session.model_validate_json(session.model_dump_json())

    async def get_session(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
        config: GetSessionConfig | None = None,
    ) -> Session | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT session_json FROM adk_sessions
                WHERE app_name = ? AND user_id = ? AND session_id = ?
                """,
                (app_name, user_id, session_id.strip()),
            ).fetchone()
            if not row:
                return None
            session = Session.model_validate_json(row["session_json"])

        if config:
            events = session.events
            if config.after_timestamp is not None:
                events = [e for e in events if e.timestamp >= config.after_timestamp]
            if config.num_recent_events is not None:
                events = (
                    events[-config.num_recent_events :]
                    if config.num_recent_events > 0
                    else []
                )
            session = session.model_copy(update={"events": events})
        return session

    async def list_sessions(
        self, *, app_name: str, user_id: str | None = None
    ) -> ListSessionsResponse:
        with self._lock, self._connect() as conn:
            if user_id is None:
                rows = conn.execute(
                    """
                    SELECT session_json FROM adk_sessions
                    WHERE app_name = ?
                    ORDER BY last_update_time ASC
                    """,
                    (app_name,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT session_json FROM adk_sessions
                    WHERE app_name = ? AND user_id = ?
                    ORDER BY last_update_time ASC
                    """,
                    (app_name, user_id),
                ).fetchall()

        sessions = [
            Session.model_validate_json(r["session_json"]).model_copy(update={"events": []})
            for r in rows
        ]
        return ListSessionsResponse(sessions=sessions)

    async def delete_session(
        self, *, app_name: str, user_id: str, session_id: str
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                DELETE FROM adk_sessions
                WHERE app_name = ? AND user_id = ? AND session_id = ?
                """,
                (app_name, user_id, session_id.strip()),
            )

    async def append_event(self, session: Session, event: Event) -> Event:
        if event.partial:
            return event
        committed = await super().append_event(session, event)
        session.last_update_time = event.timestamp or time.time()
        self._save_session(session)
        return committed


class FirestoreExpenseStore:
    """Google Cloud Firestore Native mode store (fits Always Free Starter Tier: 1 GB + 50k reads/day)."""

    def __init__(
        self,
        *,
        collection_name: str = "expenses",
        client: Any | None = None,
    ) -> None:
        if client is not None:
            self._client = client
        else:
            from google.cloud import firestore

            project = (os.getenv("GOOGLE_CLOUD_PROJECT") or "").strip() or None
            self._client = firestore.Client(project=project)
        self._col = self._client.collection(collection_name)

    def get_by_expense_id(self, expense_id: str) -> dict[str, Any] | None:
        doc = self._col.document(expense_id.strip()).get()
        return doc.to_dict() if doc.exists else None

    def get_by_session_id(self, session_id: str) -> dict[str, Any] | None:
        docs = self._col.where("session_id", "==", session_id.strip()).limit(1).stream()
        for d in docs:
            return d.to_dict()
        return None

    def find_duplicate_bill(
        self,
        *,
        submitter_email: str,
        amount: float,
        bill_date: str,
        shop: str,
        exclude_expense_id: str | None = None,
    ) -> dict[str, Any] | None:
        matches: list[dict[str, Any]] = []
        for row in self.list_by_submitter(submitter_email, limit=None):
            if exclude_expense_id and row.get("expense_id") == exclude_expense_id:
                continue
            if str(row.get("date") or "").strip() != bill_date.strip():
                continue
            if abs(float(row.get("amount", 0.0)) - float(amount)) > 0.01:
                continue
            if could_be_same_shop(row.get("shop"), shop):
                matches.append(row)
        if not matches:
            return None
        for match in matches:
            if match.get("status") == "rejected":
                return match
        return matches[0]

    def find_duplicate_receipt_hash(
        self,
        receipt_hash: str,
        *,
        exclude_expense_id: str | None = None,
    ) -> dict[str, Any] | None:
        cleaned = (receipt_hash or "").strip()
        if not cleaned:
            return None
        matches: list[dict[str, Any]] = []
        for d in self._col.where("receipt_hash", "==", cleaned).stream():
            row = d.to_dict()
            if exclude_expense_id and row.get("expense_id") == exclude_expense_id:
                continue
            matches.append(row)
        if not matches:
            return None
        for match in matches:
            if match.get("status") == "rejected":
                return match
        return matches[0]

    @staticmethod
    def _to_document(record: dict[str, Any]) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat()
        receipt_info = record.get("receipt_info")
        receipt_hash = record.get("receipt_hash") or (
            receipt_info.get("receipt_hash", "")
            if isinstance(receipt_info, dict)
            else ""
        )
        payload = {**record, "receipt_hash": receipt_hash, "updated_at": now}
        payload.setdefault("created_at", now)
        return payload

    def create_claim(self, record: dict[str, Any]) -> None:
        """Adds a NEW claim. Never changes a claim that is already saved."""
        from google.api_core.exceptions import AlreadyExists

        expense_id = record["expense_id"]
        try:
            self._col.document(expense_id).create(self._to_document(record))
        except AlreadyExists as exc:
            # A save can be retried after a network hiccup even though it had
            # worked. If the saved claim is this very one, all is well.
            saved = self.get_by_expense_id(expense_id)
            if saved is not None and saved.get("session_id") == record["session_id"]:
                return
            raise ClaimAlreadyExistsError(expense_id) from exc

    def save_claim(self, record: dict[str, Any]) -> None:
        """Saves the latest state of a claim (for example, a manager's decision)."""
        self._col.document(record["expense_id"]).set(
            self._to_document(record), merge=True
        )

    def list_by_submitter(
        self, submitter_email: str, *, limit: int | None = 50
    ) -> list[dict[str, Any]]:
        """Returns the person's claims, newest first. ``limit=None`` returns all of them."""
        docs = self._col.where("submitter", "==", submitter_email.strip().lower()).stream()
        items = [d.to_dict() for d in docs]
        items.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
        return items[:limit]

    def list_recent_by_submitter(
        self,
        submitter_email: str,
        *,
        days: int = 30,
        limit: int = 20,
        exclude_expense_id: str | None = None,
    ) -> list[dict[str, Any]]:
        all_rows = self.list_by_submitter(submitter_email, limit=200)
        cutoff = date.today() - timedelta(days=max(1, days))
        results: list[dict[str, Any]] = []
        for row in all_rows:
            if exclude_expense_id and row.get("expense_id") == exclude_expense_id:
                continue
            try:
                parsed = date.fromisoformat(str(row.get("date") or ""))
            except ValueError:
                parsed = None
            if parsed is None or parsed >= cutoff:
                results.append(row)
            if len(results) >= limit:
                break
        return results

    def sum_small_inr_claims_within_7_days(
        self,
        submitter_email: str,
        *,
        reference_date: str,
        submission_date: date | None = None,
        threshold: float = 2000.0,
        exclude_expense_id: str | None = None,
    ) -> dict[str, Any]:
        rows = self.list_by_submitter(submitter_email, limit=None)
        return _compute_7_day_totals(
            rows,
            reference_bill_date=reference_date,
            reference_submission_date=submission_date,
            threshold=threshold,
            exclude_expense_id=exclude_expense_id,
        )

    def list_pending(self) -> list[dict[str, Any]]:
        docs = self._col.where("status", "==", "pending_approval").stream()
        items = [d.to_dict() for d in docs]
        items.sort(key=lambda x: str(x.get("created_at") or ""), reverse=True)
        return items

    def list_recent_decisions(self, *, limit: int = 20) -> list[dict[str, Any]]:
        docs = self._col.where(
            "status", "in", ["auto_approved", "approved", "rejected"]
        ).stream()
        items = [d.to_dict() for d in docs]
        items.sort(key=lambda x: str(x.get("updated_at") or ""), reverse=True)
        return items[:limit]


def create_expense_store(
    db_path: str | Path | None = None,
) -> SqliteExpenseStore | FirestoreExpenseStore:
    """Creates the configured Starter-Tier expense store (SQLite by default, Firestore optional)."""
    backend = (os.getenv("EXPENSE_STORE_BACKEND") or "sqlite").strip().lower()
    if backend == "firestore" and db_path is None:
        return FirestoreExpenseStore()
    return SqliteExpenseStore(db_path or Path(os.getenv("EXPENSE_DB_PATH", "data/expenses.db")))
