"""Verify the Stage 4 graph and real stdio protocol with an isolated demo database."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from langgraph.types import Command

from app.config import EVALUATION, save_json
from app.agent import replay_source
from app.maintenance import (
    CREATE_TOOL, HISTORY_TOOL, MCP_TOOLS, OPEN_TICKETS_TOOL, build_agent,
    mcp_session, new_thread, pending_review, review_reply,
)
from app.config import MANUAL_EQUIPMENT
from app.mcp_server import database_connection, record_human_approval


def persisted_tickets(database):
    with database_connection(database) as db:
        rows = db.execute(
            "SELECT ticket_id FROM tickets WHERE approval_id IS NOT NULL ORDER BY ticket_id"
        ).fetchall()
    return [row["ticket_id"] for row in rows]


async def verify(database):
    request = {
        "operation": "create_ticket",
        "equipment_id": MANUAL_EQUIPMENT,
        "title": "Vérifier la tendance de capacité",
        "description": "Signalement fictif AL-04. Examiner l’historique de capacité.",
    }
    draft = {key: request[key] for key in ("equipment_id", "title", "description")}
    equipment = {"equipment_id": MANUAL_EQUIPMENT}
    checks = {}
    elapsed = {}

    async with mcp_session(database, "technician") as session:
        tools = {tool.name for tool in (await session.list_tools()).tools}
        assert tools == MCP_TOOLS, tools
        history = await session.call_tool(HISTORY_TOOL, equipment)
        assert not history.isError and len(history.structuredContent["history"]) == 2
        tickets = await session.call_tool(OPEN_TICKETS_TOOL, equipment)
        assert not tickets.isError
        assert [row["ticket_id"] for row in tickets.structuredContent["tickets"]] == ["TKT-DEMO-001"]
        forged = await session.call_tool(CREATE_TOOL, {**draft, "approval_token": "fake"})
        assert forged.isError and not persisted_tickets(database)
        denied = await session.call_tool(HISTORY_TOOL, {"equipment_id": "SAN-LAB-3000"})
        assert denied.isError
        checks.update(tool_discovery=True, history=True, open_only=True,
                      unapproved_write_rejected=True, other_equipment_denied=True)

    agent = build_agent(database, source=replay_source())
    manual = await agent.ainvoke(
        {"operation": "manual", "question": "Which exact RAID level does the SAN-LAB 2000 use?"},
        new_thread(),
    )
    assert manual["answer"]["status"] == "insufficient_evidence" and manual["tool_calls"] == [], manual
    manual_thread = new_thread()
    ambiguous = await agent.ainvoke(
        {"operation": "manual", "question": "Que signifie un voyant orange sur le SAN-LAB 2000 ?"},
        manual_thread,
    )
    assert pending_review(ambiguous)["answer"]["status"] == "needs_clarification"
    clarified = await agent.ainvoke(Command(resume="AL-04"), manual_thread)
    assert clarified["answer"]["status"] == "answered" and clarified["tool_calls"] == []
    checks["documentary_branch"] = True
    print("Tool discovery, reads, server access controls and documentary routing passed.", flush=True)

    rejected_thread = new_thread()
    rejected_draft = await agent.ainvoke(request, rejected_thread)
    assert pending_review(rejected_draft)["draft"] == draft
    assert not persisted_tickets(database)
    reject = await agent.ainvoke(review_reply(pending_review(rejected_draft), "reject"), rejected_thread)
    assert reject["status"] == "rejected" and not persisted_tickets(database)
    checks["human_rejection"] = True

    approved_thread = new_thread()
    started = perf_counter()
    pending = await agent.ainvoke(request, approved_thread)
    elapsed["prepare_seconds"] = round(perf_counter() - started, 3)
    review = pending_review(pending)
    assert review["kind"] == "ticket_approval" and review["draft"] == draft, pending
    assert not persisted_tickets(database)
    started = perf_counter()
    result = await agent.ainvoke(review_reply(review, "approve"), approved_thread)
    elapsed["submit_seconds"] = round(perf_counter() - started, 3)
    assert result["status"] == "ticket_created", result
    assert result["tool_calls"] == [HISTORY_TOOL, OPEN_TICKETS_TOOL, CREATE_TOOL]
    ticket = result["ticket"]
    assert all(ticket[key] == value for key, value in draft.items())
    assert persisted_tickets(database) == [ticket["ticket_id"]]
    assert elapsed["prepare_seconds"] + elapsed["submit_seconds"] < 60
    checks.update(no_write_at_pause=True, approved_write=True, budget=True)
    mismatched_thread = new_thread()
    mismatch_pending = await agent.ainvoke(request, mismatched_thread)
    edited_review = {**pending_review(mismatch_pending), "draft": {**draft, "title": "Edited title"}}
    mismatch = await agent.ainvoke(review_reply(edited_review, "approve"), mismatched_thread)
    assert mismatch["status"] == "review_mismatch" and persisted_tickets(database) == [ticket["ticket_id"]]
    checks["edited_review_rejected"] = True
    print("Human rejection, approval pause, exact draft and approved write passed.", flush=True)

    token = record_human_approval(database, "technician", draft, review["request_id"], "approve")
    approved_args = {**draft, "approval_token": token}
    async with mcp_session(database, "technician") as session:
        altered = await session.call_tool(CREATE_TOOL, {**approved_args, "title": "Edited title"})
        assert altered.isError
        replay = await session.call_tool(CREATE_TOOL, approved_args)
        assert not replay.isError and replay.structuredContent == {"ticket": ticket, "created": False}
        reopened = await session.call_tool(OPEN_TICKETS_TOOL, equipment)
        assert ticket["ticket_id"] in {
            row["ticket_id"] for row in reopened.structuredContent["tickets"]
        }
    for actor in ("observer", "second-technician"):
        async with mcp_session(database, actor) as session:
            attempt = await session.call_tool(CREATE_TOOL, approved_args)
            assert attempt.isError
    assert persisted_tickets(database) == [ticket["ticket_id"]]
    checks.update(changed_draft_rejected=True, identity_bound=True,
                  observer_write_denied=True, idempotency=True, persisted_after_restart=True)
    print("Changed draft, wrong user, read-only role and duplicate retry checks passed.", flush=True)

    with database_connection(database) as db:
        audit = [dict(row) for row in db.execute(
            "SELECT actor, tool, outcome FROM tool_audit ORDER BY event_id"
        )]
        assert all(set(event) == {"actor", "tool", "outcome"} for event in audit)
    return {
        "transport": "MCP stdio", "dataset": "fictional local demo",
        "documentary_mode": "saved Stage 2 retrieval replay", "checks": checks,
        "approved_ticket": ticket, "approved_trace": result["trace"],
        "approved_tool_calls": result["tool_calls"], "timing": elapsed, "audit": audit,
    }


async def main():
    with TemporaryDirectory(prefix="maintidoc-stage4-") as directory:
        report = await verify(Path(directory) / "verification.sqlite3")
    path = EVALUATION / "stage4_mcp_report.json"
    save_json(path, report)
    print(json.dumps(report["checks"], indent=2), flush=True)
    print(f"Saved {path.name}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
