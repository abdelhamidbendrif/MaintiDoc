"""Route documentary and maintenance requests through one LangGraph workflow."""

import asyncio
import sqlite3
import sys
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import TypedDict
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.server.fastmcp.exceptions import ToolError

from app.config import DEFAULT_PROVIDER, DEMO_DATABASE, MANUAL_EQUIPMENT, ROOT
from app.agent import AgentState, build_workflow, graph_step, live_source
from app.mcp_server import check_access, record_human_approval, ticket_draft
from app.security import DEMO_ACCESS, restrict_retrieval


HISTORY_TOOL = "get_equipment_history"
OPEN_TICKETS_TOOL = "get_open_tickets"
CREATE_TOOL = "create_ticket"
MCP_TOOLS = frozenset({HISTORY_TOOL, OPEN_TICKETS_TOOL, CREATE_TOOL})
READ_PLANS = {
    "history": (HISTORY_TOOL,),
    "open_tickets": (OPEN_TICKETS_TOOL,),
    "equipment_context": (HISTORY_TOOL, OPEN_TICKETS_TOOL),
    "create_ticket": (HISTORY_TOOL, OPEN_TICKETS_TOOL),
}


class MaintenanceRequest(TypedDict, total=False):
    operation: str
    equipment_id: str
    title: str
    description: str
    question: str
    visual_hint: str


class MaintenanceState(AgentState, MaintenanceRequest, total=False):
    status: str
    request_id: str
    draft: dict
    decision: str
    records: dict
    ticket: dict
    tool_calls: list[str]
    message: str


class MaintenanceError(RuntimeError):
    """A tool or transport failure suitable for display in the local notebook."""


@asynccontextmanager
async def mcp_session(database, actor):
    """Start a local MCP subprocess and negotiate the connection over stdio."""
    if actor not in DEMO_ACCESS:
        raise ValueError("Choose a known demo identity.")
    server = StdioServerParameters(
        command=sys.executable,
        args=["-B", "-X", "utf8", "-m", "app.mcp_server",
              "--database", str(database.resolve()), "--actor", actor],
        cwd=ROOT,
    )
    async with asyncio.timeout(22):
        async with stdio_client(server) as (reader, writer):
            async with ClientSession(reader, writer, read_timeout_seconds=timedelta(seconds=10)) as session:
                await session.initialize()
                yield session


async def call_tools(database, actor, requests):
    """Appeler les outils autorisés par le client MCP et retourner leurs résultats structurés."""
    if len(requests) > 3 or any(name not in MCP_TOOLS for name, _ in requests):
        raise ValueError("A request exceeds the maintenance tool limit or names an unknown tool.")
    results = {}
    # Signaler le refus après fermeture pour conserver le message de l’outil.
    rejected = None
    async with mcp_session(database, actor) as session:
        for name, arguments in requests:
            result = await session.call_tool(name, arguments)
            if result.isError:
                rejected = next(
                    (entry.text for entry in result.content if entry.type == "text"),
                    "The maintenance tool rejected the request.",
                )
                break
            if not isinstance(result.structuredContent, dict):
                rejected = "The maintenance tool returned an invalid response."
                break
            results[name] = result.structuredContent
    if rejected:
        raise MaintenanceError(rejected)
    return results


def build_agent(database=DEMO_DATABASE, actor="technician", source=live_source, generate=None, *,
                provider=DEFAULT_PROVIDER):
    """Compile Stage 3 as a documentary branch, with a separate MCP branch."""
    database = database.resolve()
    if actor not in DEMO_ACCESS:
        raise ValueError("Choose a known demo identity.")

    def route_request(state):
        operation = state.get("operation", "manual")
        equipment = state.get("equipment_id", MANUAL_EQUIPMENT)
        if not isinstance(equipment, str):
            return graph_step(state, "route_request", status="invalid_input", message="Enter an equipment ID.")
        equipment = equipment.strip().upper()
        if operation not in READ_PLANS and operation != "manual":
            return graph_step(state, "route_request", status="invalid_input", message="Unknown operation.")
        try:
            check_access(actor, equipment, write=operation == "create_ticket")
            if operation == "manual" and equipment != MANUAL_EQUIPMENT:
                raise ToolError("Access denied for this document.")
        except ToolError as error:
            return graph_step(state, "route_request", status="access_denied", message=str(error))
        draft = {}
        if operation == "create_ticket":
            try:
                draft = ticket_draft(equipment, state.get("title"), state.get("description"))
            except ValueError as error:
                return graph_step(state, "route_request", status="invalid_input", message=str(error))
        return graph_step(
            state, "route_request", operation=operation, equipment_id=equipment,
            status="ready", draft=draft, tool_calls=[],
        )

    async def read_maintenance(state):
        names = READ_PLANS[state["operation"]]
        arguments = {"equipment_id": state["equipment_id"]}
        try:
            results = await call_tools(database, actor, [(name, arguments) for name in names])
        except MaintenanceError as error:
            return graph_step(state, "read_maintenance", status="tool_rejected", message=str(error))
        except (OSError, ExceptionGroup):
            return graph_step(state, "read_maintenance", status="tool_unavailable",
                              message="The local MCP service did not complete the read.")
        return graph_step(
            state, "read_maintenance", status="read_complete", tool_calls=list(names),
            records=results,
        )

    def prepare_ticket(state):
        return graph_step(state, "prepare_ticket", request_id=uuid4().hex)

    def ask_approval(state):
        # La décision doit concerner exactement le brouillon affiché dans cette session.
        reply = interrupt({
            "kind": "ticket_approval",
            "message": "Review the exact draft. Reply approve or reject.",
            "draft": state["draft"],
            "request_id": state["request_id"],
        })
        if not isinstance(reply, dict) or reply.get("decision") != "approve":
            return graph_step(state, "ask_approval", status="rejected", message="No ticket was created.")
        if reply.get("request_id") != state["request_id"] or reply.get("draft") != state["draft"]:
            return graph_step(
                state, "ask_approval", status="review_mismatch",
                message="The displayed draft differs from the pending draft. Start a new review.",
            )
        return graph_step(state, "ask_approval", status="approved", decision="approve")

    async def submit_ticket(state):
        if len(state["tool_calls"]) >= 3:
            return graph_step(state, "submit_ticket", status="tool_limit_reached")
        draft = state["draft"]
        try:
            token = await asyncio.to_thread(
                record_human_approval, database, actor, draft, state["request_id"], state["decision"],
            )
            result = await call_tools(database, actor, [(CREATE_TOOL, {**draft, "approval_token": token})])
        except (MaintenanceError, ToolError, ValueError) as error:
            return graph_step(state, "submit_ticket", status="tool_rejected", message=str(error))
        except (OSError, sqlite3.Error, ExceptionGroup):
            return graph_step(
                state, "submit_ticket", status="write_unconfirmed",
                message="The reply was not received. Check open tickets before submitting again.",
            )
        return graph_step(
            state, "submit_ticket", status="ticket_created",
            ticket=result[CREATE_TOOL]["ticket"], tool_calls=[*state["tool_calls"], CREATE_TOOL],
        )

    def route_after_check(state):
        if state["status"] != "ready":
            return END
        return "manual" if state["operation"] == "manual" else "read_maintenance"

    graph = StateGraph(MaintenanceState, input_schema=MaintenanceRequest)
    graph.add_node("route_request", route_request)
    document_source = restrict_retrieval(actor, source)
    graph.add_node("manual", build_workflow(document_source, generate, provider=provider).compile())
    graph.add_node("read_maintenance", read_maintenance)
    graph.add_node("prepare_ticket", prepare_ticket)
    graph.add_node("ask_approval", ask_approval)
    graph.add_node("submit_ticket", submit_ticket)
    graph.add_edge(START, "route_request")
    graph.add_conditional_edges("route_request", route_after_check, ["manual", "read_maintenance", END])
    graph.add_edge("manual", END)
    graph.add_conditional_edges(
        "read_maintenance",
        lambda state: "prepare_ticket" if (
            state["status"] == "read_complete" and state["operation"] == "create_ticket"
        ) else END,
        ["prepare_ticket", END],
    )
    graph.add_edge("prepare_ticket", "ask_approval")
    graph.add_conditional_edges(
        "ask_approval", lambda state: "submit_ticket" if state["status"] == "approved" else END,
        ["submit_ticket", END],
    )
    graph.add_edge("submit_ticket", END)
    return graph.compile(checkpointer=InMemorySaver())


def new_thread():
    return {"configurable": {"thread_id": uuid4().hex}}


def pending_review(state):
    pending = state.get("__interrupt__", ())
    return pending[0].value if pending else None


def review_reply(review, decision):
    """Resume with the same draft and request ID the human saw."""
    return Command(resume={
        "decision": decision, "request_id": review["request_id"], "draft": review["draft"],
    })


async def invoke_agent(agent, request, thread):
    """Use a subprocess-capable loop when the Windows kernel uses a selector."""
    if sys.platform == "win32" and not isinstance(asyncio.get_running_loop(), asyncio.ProactorEventLoop):
        def invoke_with_stdio():
            with asyncio.Runner(loop_factory=asyncio.ProactorEventLoop) as runner:
                return runner.run(agent.ainvoke(request, thread))

        return await asyncio.to_thread(invoke_with_stdio)
    return await agent.ainvoke(request, thread)
