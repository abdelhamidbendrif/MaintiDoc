"""Session authentifiée commune au web, au bot et aux notebooks."""

import asyncio
from functools import partial
from mimetypes import guess_type

from langgraph.types import Command

from app.config import DEMO_DATABASE, EXTRACTION, MANUAL, diagram_file, fingerprint, load_json, source_id
from app.maintenance import (
    READ_PLANS, MaintenanceRequest, build_agent, new_thread, invoke_agent,
    pending_review, review_reply,
)
from time import perf_counter
from app import answers, config, conversation
from app.agent import live_source, greeting_reply, build_workflow, outcome
from app.document_evidence import explicit_pages
from app.photo import describe_photo, read_figure_label
from app.security import (
    GOVERNANCE_DATABASE, allowed_documents, authenticate, authorize_reference, governance_connection, record_event,
)


class SecuritySession:
    """Use a verified identity for every request and approval in this session."""

    def __init__(self, actor, make_agent, governance, *, provider):
        self._actor = actor
        self.provider = provider
        self.chat = conversation.Conversation()
        self._make_agent = make_agent
        self._agent = make_agent(provider=provider)
        self._governance = governance
        self._pending = None
        self._lock = asyncio.Lock()
        self.document = None

    async def set_document(self, document):
        async with self._lock:
            if self._pending:
                raise ValueError("Terminez la clarification ou le brouillon avant de changer de document.")
            if document is not self.document:
                self.chat.context.clear()
                self.document = document

    @property
    def actor(self):
        return self._actor

    async def switch_provider(self, provider):
        """Use the new provider for future requests on the authenticated session."""
        async with self._lock:
            if self._pending:
                raise ValueError("Terminez la clarification ou le brouillon avant de changer de modèle.")
            self._agent = self._make_agent(provider=provider)
            self.provider = provider

    async def reset(self, cancel_ticket=False):
        async with self._lock:
            if self._pending:
                review, thread, operation = self._pending
                if review.get("kind") == "ticket_approval" and not cancel_ticket:
                    raise ValueError("Confirmez l’abandon du brouillon.")
                self._audit(operation, "cancelled")
                self._agent.checkpointer.delete_thread(thread["configurable"]["thread_id"])
                self._pending = None
            self.chat = conversation.Conversation()
            self.document = None

    def _audit(self, event, outcome):
        with governance_connection(self._governance) as db:
            record_event(db, self.actor, event, outcome)

    async def ask_photo(self, payload, photo, reader=describe_photo):
        if self.document is None and not allowed_documents(self.actor):
            return await self.request(payload)
        question = payload["question"]
        if self.document is None and conversation.location_question(question):
            explicit = {ref for ref in conversation.identifiers(question) if ref.startswith("FIG-")}
            if len(explicit) == 1:
                return await self.request({**payload, "visual_hint": ""})
            label = await asyncio.to_thread(read_figure_label, photo) if not explicit else None
            if label:
                return await self.request({**payload, "question": f"{question[:1975]} (figure {label})", "visual_hint": ""})
            return self._clarify(question, "Je ne peux pas lire le numéro de la figure sur cette photo. Indiquez le code FIG affiché pour que je vérifie la page.", "ambiguous", perf_counter())
        observation = await asyncio.to_thread(reader, photo, config.standard_provider(self.provider))
        hint = payload.get("visual_hint", "")
        result = await self.request({**payload, "visual_hint": f"{hint[:180]} {observation}".strip()[:400]})
        result["photo_observation"] = observation
        result.setdefault("diagnostics", {})["llm"] = True
        if self.chat.history and self.chat.history[-1]["question"] == payload["question"]:
            self.chat.history[-1]["result"]["photo_observation"] = observation
        if self.document and self.chat.context and result["status"] in {"answered", "partial"}:
            pages = {int(claim["source_id"].split(":")[1][1:]) for claim in result["answer"]["claims"]}
            if len(pages) == 1:
                self.chat.context[-1]["visual_page"] = next(iter(pages))
        return result

    async def request(self, request):
        """Valider la demande de la session, puis lancer un nouveau fil du graphe."""
        operation = request.get("operation", "manual")
        if not isinstance(operation, str) or (operation != "manual" and operation not in READ_PLANS):
            raise ValueError("Choose a supported operation.")
        if request.keys() - MaintenanceRequest.__annotations__.keys():
            raise ValueError("Use only the request's supported fields.")
        for field, limit in (("question", 2000), ("visual_hint", 400)):
            value = request.get(field, "")
            if not isinstance(value, str) or len(value) > limit:
                raise ValueError(f"Enter at most {limit} characters for {field}.")
        async with self._lock:
            if self._pending:
                raise ValueError("Finish the pending clarification or approval first.")
            started = perf_counter()
            original = request.get("question", "")
            rewritten = None
            resolution = None
            figure = None
            visual_page = None
            requested_pages = explicit_pages(original) if self.document is not None else ()
            if operation == "manual" and not request.get("visual_hint") and conversation.location_question(original):
                if len(requested_pages) == 1 and conversation.figure_display(original):
                    page = requested_pages[0]
                    if 1 <= page <= self.document.info["pages"]:
                        visual = await asyncio.to_thread(self.document.source_on_page, page, "images", original, "")
                        figure = next(iter(visual["image_hits"]), None)
                elif not requested_pages:
                    figure = conversation.figure_context(original, self.chat.context)
                if figure:
                    try:
                        reference = figure["source_id"]
                        source = self.document.citation(reference) if self.document else self.open_citation(reference)
                    except (PermissionError, ValueError, OSError):
                        return self._clarify(original, "La figure demandée est indisponible.", "ambiguous", started)
                    page = source["page"]
                    label = source.get("figure") or figure["figure_id"]
                    state = {"answer": {**outcome("answered"), "message": f"{label} · page {page}"},
                             "method": "figure metadata", "selected_pages": [page],
                             "selected_image": {**figure, "page": page, "document_id": reference.split(":", 1)[0]}}
                    return self._response(state, None, operation, original, started, resolution="figure",
                                          document=self.document)
            contextual = (operation == "manual" and (self.document is not None or allowed_documents(self.actor))
                          and not requested_pages
                          and conversation.follow_up(original)
                          and not request.get("visual_hint")
                          and not greeting_reply(original)
                          and (self.document is not None or not conversation.metadata(original)))
            if contextual and not self.chat.context:
                return self._clarify(original, "Précisez le composant ou le code dont vous parlez.", "ambiguous", started)
            if contextual:
                figure = conversation.figure_context(original, self.chat.context)
                if self.document and conversation.FIGURE_REFERENCE.search(conversation.normalize(original)):
                    for topic in reversed(self.chat.context):
                        if topic.get("figure") or topic.get("visual_page"):
                            visual_page = topic["figure"]["page"] if topic.get("figure") else topic["visual_page"]
                            break
                rewritten = (f"{original.rstrip(' ?.')} (page {visual_page} du PDF) ?" if visual_page else
                             conversation.resolve_identifier(original, self.chat.context))
                resolution = "identifier" if rewritten else "llm"
                if not rewritten:
                    try:
                        rewritten = await asyncio.to_thread(
                            conversation.rewrite, original, self.chat.context, config.standard_provider(self.provider),
                        )
                    except (RuntimeError, ValueError, OSError) as error:
                        kind = answers.error_kind(error)
                        return self._clarify(original, answers.ERROR_MESSAGES[kind], kind, started, called=True)
                if not rewritten:
                    return self._clarify(original, "Précisez le composant ou le code dont vous parlez.",
                                         "ambiguous", started, called=True)
                request = {**request, "question": rewritten}
            thread = new_thread()
            if operation == "manual" and self.document is not None:
                document = self.document
                page = visual_page or (figure["page"] if figure else None)
                source = partial(document.source_on_page, page) if page else document.source
                graph = build_workflow(source, provider=self.provider, document=document).compile()
                state = await graph.ainvoke(request)
                return self._response(state, None, operation, original, started, rewritten, resolution, document)
            state = await invoke_agent(self._agent, request, thread)
            return self._response(state, thread, operation, original, started, rewritten, resolution)

    def _clarify(self, question, message, kind, started, called=False):
        self._audit("manual", kind)
        status = "ambiguous" if kind == "ambiguous" else "runtime_error"
        response = {
            "status": status,
            "answer": {"status": status, "message": message, "claims": [], "clarification_question": None},
            "diagnostics": {"provider": self.provider, "method": "rewrite", "error": kind,
                            "model": config.ANSWER_MODELS[config.standard_provider(self.provider)], "llm": called,
                            "total_ms": round((perf_counter() - started) * 1000)},
        }
        self.chat.remember(question, response)
        return response

    async def resume(self, value):
        """Reprendre uniquement la clarification ou la décision en attente de cette session."""
        async with self._lock:
            if self._pending is None:
                raise ValueError("There is no pending clarification or ticket review.")
            review, thread, operation = self._pending
            if not isinstance(value, str):
                raise ValueError("Enter a text reply.")
            if review.get("kind") == "ticket_approval":
                if value not in {"approve", "reject"}:
                    raise ValueError("Enter approve or reject after reviewing the draft.")
                command = review_reply(review, value)
            else:
                command = Command(resume=value)
            started = perf_counter()
            state = await invoke_agent(self._agent, command, thread)
            return self._response(state, thread, operation, value, started)

    def _response(self, state, thread, operation, original, started, rewritten=None, resolution=None, document=None):
        review = pending_review(state) if thread else None
        # En pause, la réponse du sous-graphe se trouve dans la demande de clarification.
        answer = state.get("answer") or (review.get("answer") if review else None)
        diagram = state.get("selected_image")
        self._pending = (review, thread, operation) if review else None
        if answer:
            try:
                for claim in answer["claims"]:
                    if document is None:
                        authorize_reference(self.actor, claim["source_id"])
                    elif claim["source_id"].split(":", 1)[0] != document.info["document_id"]:
                        raise PermissionError("Citation does not belong to the active document.")
                if diagram:
                    if document is None:
                        authorize_reference(self.actor, diagram["source_id"])
                    elif diagram["document_id"] != document.info["document_id"]:
                        raise PermissionError("Diagram does not belong to the active document.")
            except PermissionError:
                self._pending = None
                self._audit(operation, "access_denied")
                return {"status": "access_denied"}

        status = answer["status"] if answer else state["status"]
        response = {"status": status}
        if answer:
            response.update(answer=answer, method=state.get("method"))
        cited_pages = {claim["source_id"].split(":")[1] for claim in answer["claims"]} if answer else set()
        if diagram and status in {"answered", "partial"} and (
            document is None or f"p{diagram['page']}" in cited_pages or state.get("method") == "figure metadata"
        ):
            response["diagram"] = {"source_id": diagram["source_id"], "figure_id": diagram["figure_id"], "page": diagram["page"]}
        if document is not None:
            response["document"] = document.public()
        if review and review.get("kind") == "ticket_approval":
            response.update(status="awaiting_approval", draft=dict(review["draft"]))
        for field in ("records", "ticket"):
            if field in state:
                response[field] = state[field]
        if thread and not review:
            self._agent.checkpointer.delete_thread(thread["configurable"]["thread_id"])
        if review and review.get("kind") == "ticket_approval":
            response["review_id"] = review["request_id"]
        if answer:
            info = review or state
            method = info.get("method")
            response["method"] = method
            kind = state.get("error_kind")
            if status == "citation_rejected":
                kind = "citation"
                answer["message"] = answers.ERROR_MESSAGES[kind]
            if status == "table_error":
                kind = "table"
            response["diagnostics"] = {
                "provider": self.provider, "model": config.ANSWER_MODELS.get(method, config.ANSWER_MODELS[self.provider]),
                "method": method, "route": info.get("route"), "query": rewritten, "resolution": resolution,
                "pages": info.get("selected_pages", []),
                "sources": info.get("sources", list(state.get("evidence", {}))),
                "retrieval_ms": info.get("retrieval_ms", 0), "generation_ms": info.get("generation_ms", 0),
                "total_ms": round((perf_counter() - started) * 1000),
                "llm": resolution == "llm" or method in config.ANSWER_MODELS or method in {"verified table fallback", "verified purpose"},
                "citations": "rejected" if kind == "citation" else "checked" if answer["claims"] else "n/a",
                "error": kind,
            }
            self.chat.remember(original, response, rewritten)
        self._audit(operation, response["status"])
        return response

    def open_citation(self, reference):
        """Open the authorized PDF page, or the diagram for an image citation."""
        try:
            authorize_reference(self.actor, reference)
        except PermissionError:
            self._audit("open_citation", "access_denied")
            raise
        for filename in ("texts.json", "tables.json", "images.json"):
            for record in load_json(EXTRACTION / filename):
                if source_id(record) != reference:
                    continue
                page = record["page"]
                if filename == "images.json":
                    path = diagram_file(record["image_path"])
                    if fingerprint(path) != record["image_sha256"]:
                        raise ValueError("The diagram changed after extraction.")
                    media_type, _ = guess_type(path.name)
                    if media_type not in {"image/png", "image/jpeg", "image/webp"}:
                        raise ValueError("This diagram format is unsupported.")
                    result = {"page": page, "figure": record["figure_id"],
                              "image": path.read_bytes(), "media_type": media_type}
                else:
                    pages = load_json(EXTRACTION / "texts.json")
                    text = next((item for item in pages if item["page"] == page), None)
                    current_hash = fingerprint(MANUAL)
                    if (text is None or text["document_sha256"] != current_hash
                            or record["document_sha256"] != current_hash):
                        raise ValueError("The extracted page does not match the current manual.")
                    result = {"page": page, "text": text["text"], "source_text": record["text"]}
                self._audit("open_citation", "allowed")
                return result
        self._audit("open_citation", "not_found")
        raise ValueError("This citation does not name a source in the manual.")

    def audit_events(self):
        with governance_connection(self._governance) as db:
            return db.execute(
                "SELECT occurred_at, event, outcome FROM security_events WHERE actor = ? ORDER BY event_id",
                (self.actor,),
            ).fetchall()


def sign_in(actor, password, *, governance=GOVERNANCE_DATABASE, database=DEMO_DATABASE,
            provider="ollama", source=live_source, generate=None):
    """Verify the password before assigning a role or opening any protected workflow."""
    actor = authenticate(governance, actor, password)
    make_agent = partial(build_agent, database, actor=actor, source=source, generate=generate)
    return SecuritySession(actor, make_agent, governance, provider=provider)
