"""Local MCP server for the fictional MaintiDoc maintenance service."""

import argparse
import hashlib
import hmac
import json
import secrets
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from time import time
from uuid import UUID

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from typing_extensions import TypedDict

from app.config import DEMO_DATABASE, MANUAL_EQUIPMENT, OTHER_EQUIPMENT
from app.security import DEMO_ACCESS


class Ticket(TypedDict):
    ticket_id: str
    equipment_id: str
    title: str
    description: str
    status: str
    created_at: str


class HistoryEvent(TypedDict):
    record_id: str
    event_date: str
    summary: str


class HistoryResult(TypedDict):
    equipment_id: str
    history: list[HistoryEvent]


class OpenTicketsResult(TypedDict):
    equipment_id: str
    tickets: list[Ticket]


class CreateTicketResult(TypedDict):
    ticket: Ticket
    created: bool


def check_access(actor, equipment_id, *, write=False):
    permission = DEMO_ACCESS.get(actor)
    if not permission or permission[0] != equipment_id or (write and not permission[1]):
        raise ToolError("Access denied for this equipment or operation.")


def ticket_draft(equipment_id, title, description):
    if not isinstance(title, str) or not title.strip() or len(title) > 120:
        raise ValueError("Provide a ticket title between 1 and 120 characters.")
    if not isinstance(description, str) or not description.strip() or len(description) > 2000:
        raise ValueError("Provide a description between 1 and 2000 characters.")
    return {"equipment_id": equipment_id, "title": title, "description": description}


@contextmanager
def database_connection(database):
    connection = sqlite3.connect(database, timeout=5)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database(database):
    database.parent.mkdir(parents=True, exist_ok=True)
    with database_connection(database) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS settings (
                name TEXT PRIMARY KEY, value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS maintenance_history (
                record_id TEXT PRIMARY KEY, equipment_id TEXT NOT NULL,
                event_date TEXT NOT NULL, summary TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS approvals (
                request_id TEXT PRIMARY KEY, actor TEXT NOT NULL,
                draft_hash TEXT NOT NULL, expires_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS tickets (
                ticket_id TEXT PRIMARY KEY, equipment_id TEXT NOT NULL,
                title TEXT NOT NULL, description TEXT NOT NULL, status TEXT NOT NULL,
                created_by TEXT NOT NULL, created_at TEXT NOT NULL,
                approval_id TEXT UNIQUE REFERENCES approvals(request_id)
            );
            CREATE TABLE IF NOT EXISTS tool_audit (
                event_id INTEGER PRIMARY KEY, occurred_at TEXT DEFAULT CURRENT_TIMESTAMP,
                actor TEXT NOT NULL, tool TEXT NOT NULL, outcome TEXT NOT NULL
            );
        """)
        db.execute("INSERT OR IGNORE INTO settings VALUES ('approval_key', ?)", (secrets.token_hex(32),))
        db.executemany(
            "INSERT OR IGNORE INTO maintenance_history VALUES (?, ?, ?, ?)",
            [
                ("HIST-001", MANUAL_EQUIPMENT, "2026-10-12", "Fictional capacity review recorded."),
                ("HIST-002", MANUAL_EQUIPMENT, "2026-10-20", "Fictional Fibre Channel path inspection recorded."),
                ("HIST-003", OTHER_EQUIPMENT, "2026-10-21", "Fictional routine inspection for another team."),
            ],
        )
        db.executemany(
            """INSERT OR IGNORE INTO tickets
               VALUES (?, ?, ?, ?, ?, 'fixture', '2026-10-22T09:00:00Z', NULL)""",
            [
                ("TKT-DEMO-001", MANUAL_EQUIPMENT, "Review capacity trend",
                 "Fictional open ticket from the Stage 4 seed data.", "open"),
                ("TKT-DEMO-002", MANUAL_EQUIPMENT, "Review older path alert",
                 "Fictional historical ticket.", "closed"),
                ("TKT-DEMO-003", OTHER_EQUIPMENT, "Review disk alert",
                 "Fictional open ticket for another team.", "open"),
            ],
        )


def draft_fingerprint(draft):
    payload = json.dumps(draft, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def approval_signature(db, request_id, actor, draft_hash):
    key = bytes.fromhex(db.execute("SELECT value FROM settings WHERE name = 'approval_key'").fetchone()[0])
    message = json.dumps([request_id, actor, draft_hash], separators=(",", ":")).encode("utf-8")
    return hmac.new(key, message, hashlib.sha256).hexdigest()


def record_human_approval(database, actor, draft, request_id, decision):
    """Trusted host entry point. Call after displaying the draft and receiving approval."""
    if decision != "approve":
        raise ValueError("Explicit approval is required.")
    check_access(actor, draft["equipment_id"], write=True)
    if UUID(request_id).hex != request_id:
        raise ValueError("The request ID must be a canonical UUID.")
    draft_hash = draft_fingerprint(draft)
    with database_connection(database) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "INSERT OR IGNORE INTO approvals VALUES (?, ?, ?, ?)",
            (request_id, actor, draft_hash, int(time()) + 600),
        )
        row = db.execute("SELECT * FROM approvals WHERE request_id = ?", (request_id,)).fetchone()
        if row["actor"] != actor or row["draft_hash"] != draft_hash:
            raise ToolError("The draft changed. Start a new request and approve it again.")
        return f"{request_id}.{approval_signature(db, request_id, actor, draft_hash)}"


def insert_approved_ticket(database, actor, draft, token):
    request_id, _, signature = token.partition(".")
    with database_connection(database) as db:
        # La transaction regroupe la vérification et l’écriture pour éviter les doublons.
        db.execute("BEGIN IMMEDIATE")
        approval = db.execute("SELECT * FROM approvals WHERE request_id = ?", (request_id,)).fetchone()
        draft_hash = draft_fingerprint(draft)
        if (
            approval is None or approval["actor"] != actor or approval["draft_hash"] != draft_hash
            or not signature.isascii()
            or not hmac.compare_digest(signature, approval_signature(db, request_id, actor, draft_hash))
        ):
            raise ToolError("Approval is missing or does not match this user and draft.")
        ticket_id = f"TKT-{request_id.upper()}"
        existing = db.execute(
            "SELECT * FROM tickets WHERE approval_id = ?", (request_id,)
        ).fetchone()
        if existing:
            return {"ticket": public_ticket(existing), "created": False}
        if approval["expires_at"] <= time():
            raise ToolError("Approval expired. Review and approve a new draft.")
        db.execute(
            """INSERT INTO tickets
               VALUES (?, ?, ?, ?, 'open', ?, strftime('%Y-%m-%dT%H:%M:%SZ', 'now'), ?)""",
            (ticket_id, draft["equipment_id"], draft["title"], draft["description"], actor, request_id),
        )
        ticket = db.execute("SELECT * FROM tickets WHERE ticket_id = ?", (ticket_id,)).fetchone()
        return {"ticket": public_ticket(ticket), "created": True}


def public_ticket(row):
    return {field: row[field] for field in (
        "ticket_id", "equipment_id", "title", "description", "status", "created_at"
    )}


@contextmanager
def audited_tool(database, actor, equipment_id, tool, *, write=False):
    outcome = "success"
    try:
        check_access(actor, equipment_id, write=write)
        yield
    except Exception:
        outcome = "rejected"
        raise
    finally:
        with database_connection(database) as db:
            db.execute(
                "INSERT INTO tool_audit (actor, tool, outcome) VALUES (?, ?, ?)",
                (actor, tool, outcome),
            )


def build_server(database, actor):
    """Exposer les trois outils MCP pour le rôle indiqué par le client local."""
    initialize_database(database)
    mcp = FastMCP("MaintiDoc SAN maintenance demo", log_level="ERROR")

    @mcp.tool()
    def get_equipment_history(equipment_id: str) -> HistoryResult:
        """Read fictional maintenance events for an authorized equipment ID."""
        with audited_tool(database, actor, equipment_id, "get_equipment_history"):
            with database_connection(database) as db:
                rows = db.execute(
                    """SELECT record_id, event_date, summary FROM maintenance_history
                       WHERE equipment_id = ? ORDER BY event_date DESC, record_id""",
                    (equipment_id,),
                ).fetchall()
            return {"equipment_id": equipment_id, "history": [dict(row) for row in rows]}

    @mcp.tool()
    def get_open_tickets(equipment_id: str) -> OpenTicketsResult:
        """Read open fictional maintenance tickets for an authorized equipment ID."""
        with audited_tool(database, actor, equipment_id, "get_open_tickets"):
            with database_connection(database) as db:
                rows = db.execute(
                    """SELECT * FROM tickets WHERE equipment_id = ? AND status = 'open'
                       ORDER BY created_at DESC, ticket_id""",
                    (equipment_id,),
                ).fetchall()
            return {"equipment_id": equipment_id, "tickets": [public_ticket(row) for row in rows]}

    @mcp.tool()
    def create_ticket(equipment_id: str, title: str, description: str, approval_token: str) -> CreateTicketResult:
        """Create the exact locally approved draft. Retries return the same ticket."""
        with audited_tool(database, actor, equipment_id, "create_ticket", write=True):
            try:
                draft = ticket_draft(equipment_id, title, description)
            except ValueError as error:
                raise ToolError(str(error)) from error
            return insert_approved_ticket(database, actor, draft, approval_token)

    return mcp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEMO_DATABASE)
    parser.add_argument("--actor", choices=DEMO_ACCESS, required=True)
    args = parser.parse_args()
    build_server(args.database.resolve(), args.actor).run(transport="stdio")


if __name__ == "__main__":
    main()
