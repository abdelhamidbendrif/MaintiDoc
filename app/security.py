"""Local demo identities, document permissions and minimal audit events."""

import argparse
import hashlib
import hmac
import secrets
import sqlite3
from contextlib import closing, contextmanager
from getpass import getpass
from pathlib import Path

from app.config import DEMO_DATABASE, DOC_ID, MANUAL, MANUAL_EQUIPMENT, OTHER_EQUIPMENT, fingerprint


DEMO_ACCESS = {
    "technician": (MANUAL_EQUIPMENT, True),
    "second-technician": (MANUAL_EQUIPMENT, True),
    "observer": (MANUAL_EQUIPMENT, False),
    "other-team": (OTHER_EQUIPMENT, True),
}
GOVERNANCE_DATABASE = DEMO_DATABASE.with_name("governance.sqlite3")
PASSWORD_ITERATIONS = 600_000


def allowed_documents(actor):
    equipment, _ = DEMO_ACCESS.get(actor, (None, False))
    return {DOC_ID} if equipment == MANUAL_EQUIPMENT else set()


def authorize_reference(actor, source_id):
    if not isinstance(source_id, str) or source_id.split(":", 1)[0] not in allowed_documents(actor):
        raise PermissionError("Access denied for this document.")


def restrict_retrieval(actor, source):
    """Allow only the assigned manual and its current version into the graph."""
    def retrieve(modality, question, visual_hint):
        documents = allowed_documents(actor)
        if not documents:
            raise PermissionError("Access denied for this document.")
        data = source(modality, question, visual_hint)
        document_hash = fingerprint(MANUAL)
        field = "text_hits" if modality == "text" else "image_hits"
        hits = [
            hit for hit in data[field]
            if hit.get("document_id") in documents
            and hit.get("document_sha256") == document_hash
            and hit.get("source_id") == f"{hit['document_id']}:p{hit['page']}:{hit['element_id']}"
        ]
        result = {field: hits}
        if modality == "images":
            result["ocr"] = {hit["figure_id"]: data["ocr"][hit["figure_id"]] for hit in hits}
        return result

    return retrieve


@contextmanager
def governance_connection(database):
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database, timeout=5)) as connection, connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (
                actor TEXT PRIMARY KEY, salt BLOB NOT NULL, password_hash BLOB NOT NULL
            )
        """)
        connection.execute("""
            CREATE TABLE IF NOT EXISTS security_events (
                event_id INTEGER PRIMARY KEY,
                occurred_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                actor TEXT, event TEXT NOT NULL, outcome TEXT NOT NULL
            )
        """)
        yield connection


def password_hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PASSWORD_ITERATIONS)


def enroll(database, actor, password):
    """Register a preset account once, through the trusted local operator."""
    if actor not in DEMO_ACCESS:
        raise ValueError("Choose a preset demo account.")
    if not 8 <= len(password) <= 128:
        raise ValueError("Enter a password with 8 to 128 characters.")
    salt = secrets.token_bytes(16)
    with governance_connection(database) as db:
        cursor = db.execute(
            "INSERT OR IGNORE INTO users VALUES (?, ?, ?)",
            (actor, salt, password_hash(password, salt)),
        )
        if not cursor.rowcount:
            raise ValueError("This local account is already registered.")


def record_event(db, actor, event, outcome):
    db.execute(
        "INSERT INTO security_events (actor, event, outcome) VALUES (?, ?, ?)",
        (actor if actor in DEMO_ACCESS else None, event, outcome),
    )


def authenticate(database, actor, password):
    """Return an authenticated user name. Write the outcome without credentials."""
    with governance_connection(database) as db:
        row = db.execute("SELECT salt, password_hash FROM users WHERE actor = ?", (actor,)).fetchone()
        salt, expected = row if row else (bytes(16), bytes(32))
        candidate = password_hash(password[:128], salt)
        valid = hmac.compare_digest(candidate, expected)
        accepted = actor in DEMO_ACCESS and row is not None and len(password) <= 128 and valid
        record_event(db, actor, "login", "allowed" if accepted else "denied")
    if not accepted:
        raise PermissionError("Invalid user name or password.")
    return actor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("enroll",))
    parser.add_argument("actor", choices=DEMO_ACCESS)
    parser.add_argument("--database", type=Path, default=GOVERNANCE_DATABASE)
    args = parser.parse_args()
    password = getpass("New demo password: ")
    if password != getpass("Confirm demo password: "):
        parser.error("The passwords differ.")
    try:
        enroll(args.database, args.actor, password)
    except ValueError as error:
        parser.error(str(error))
    print(f"Registered local account: {args.actor}")


if __name__ == "__main__":
    main()
