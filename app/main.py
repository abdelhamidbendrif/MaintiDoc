"""Serve the authenticated MaintiDoc web demo and its local JSON API."""

import argparse
import asyncio
import hashlib
import logging
import os
import secrets
import shutil
from collections import Counter, deque
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter
from typing import Literal
from urllib.parse import unquote
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from app.config import DOC_ID, MANUAL, ROOT, fingerprint, load_json, save_json
from app import documents, groq_budget
from app.retrieval import cases
from app.agent import greeting_reply, live_source, replay_source
from app.security import DEMO_ACCESS, allowed_documents
from app.session import sign_in
from app.photo import describe_photo, prepare_photo
from app.answers import ERROR_MESSAGES, error_kind
from app.conversation import metadata


WEB = ROOT / "web"
COOKIE = "maintidoc_session"
SESSION_SECONDS = 3600
LOGGER = logging.getLogger("uvicorn.error")
POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob:; "
    "object-src 'none'; frame-ancestors 'none'; form-action 'self'; base-uri 'none'"
)


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid")


Provider = Literal["ollama", "groq", "qlora"]


class Login(Payload):
    username: str = Field(min_length=1, max_length=32)
    password: str = Field(min_length=1, max_length=128, repr=False)
    provider: Provider = "groq"
    mode: Literal["live", "replay"] | None = None


class ModelSelection(Payload):
    provider: Provider


class Question(Payload):
    question: str = Field(min_length=1, max_length=2000)
    visual_hint: str = Field(default="", max_length=400)
    photo: str | None = Field(default=None, max_length=2_796_204, repr=False)
    photo_name: str | None = Field(default=None, max_length=200)


class DocumentSelection(Payload):
    document_id: str | None = None


class Maintenance(Payload):
    operation: Literal["equipment_context", "create_ticket"]
    equipment_id: str = Field(min_length=1, max_length=32)
    title: str | None = Field(default=None, max_length=120)
    description: str | None = Field(default=None, max_length=2000)


class FollowUp(Payload):
    reply: str = Field(min_length=1, max_length=2000)
    review_id: str | None = None


class NewChat(Payload):
    conversation_id: str
    review_id: str | None = None


@dataclass
class BrowserSession:
    workflow: object
    provider: str
    mode: str
    expires: float
    pending: dict | None = None
    files: TemporaryDirectory | None = None
    documents: dict = field(default_factory=dict)
    photos: dict = field(default_factory=dict)
    upload: dict = field(default_factory=lambda: {"stage": "idle"})


class Monitoring:
    def __init__(self):
        self.counts = Counter()
        self.timings = deque(maxlen=256)

    def record(self, action, status, elapsed_ms):
        self.counts[status] += 1
        self.timings.append(elapsed_ms)
        LOGGER.info("MaintiDoc %s status=%s elapsed_ms=%.1f", action, status, elapsed_ms)

    def snapshot(self):
        samples = sorted(self.timings)
        return {
            "requests": sum(self.counts.values()),
            "denied": self.counts[401] + self.counts[403],
            "errors": sum(count for status, count in self.counts.items() if status >= 500),
            "p95_ms": round(samples[ceil(len(samples) * 0.95) - 1]) if samples else 0,
            "latency_samples": len(samples),
        }


def check_origin(request):
    expected_origin = f"{request.scope['scheme']}://{request.headers['host']}"
    if request.headers.get("origin") != expected_origin:
        raise HTTPException(403, "Send requests from the MaintiDoc page.")


async def read_body(request, limit):
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise HTTPException(413, "The request is too large.")
        body.extend(chunk)
    return body


async def read_payload(request, model, limit=16_384):
    check_origin(request)
    if request.headers.get("content-type", "").split(";", 1)[0] != "application/json":
        raise HTTPException(415, "Send JSON.")
    body = await read_body(request, limit)
    try:
        return model.model_validate_json(body)
    except ValidationError:
        raise HTTPException(422, "Check the form fields and try again.") from None


def create_app(*, session_factory=sign_in, photo_reader=describe_photo, replay_only=False):
    """Construire les routes web, les sessions et les contrôles utilisés par Uvicorn et les tests."""
    sessions = {}
    monitoring = Monitoring()
    operation_lock = asyncio.Lock()
    login_attempts = deque(maxlen=8)
    upload_stages = {"uploading", "extracting", "indexing"}

    def remove_expired():
        now = monotonic()
        for token, entry in list(sessions.items()):
            if entry.expires <= now and entry.upload["stage"] not in upload_stages:
                sessions.pop(token)

    @asynccontextmanager
    async def lifespan(_app):
        async def cleanup():
            while True:
                await asyncio.sleep(60)
                remove_expired()

        task = asyncio.create_task(cleanup())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
            sessions.clear()

    def current(request):
        token = request.cookies.get(COOKIE)
        entry = sessions.get(token)
        if not entry or entry.expires <= monotonic():
            if entry and entry.upload["stage"] in upload_stages:
                raise HTTPException(401, "Sign in to continue.")
            sessions.pop(token, None)
            raise HTTPException(401, "Sign in to continue.")
        if request.headers.get("x-conversation-id", entry.workflow.chat.id) != entry.workflow.chat.id:
            raise HTTPException(409, "Discussion modifiée. Rechargez la page.")
        return entry

    def account(entry):
        equipment, can_write = DEMO_ACCESS[entry.workflow.actor]
        examples = [
            {"question": item["question"], "visual_hint": item.get("visual_query", "")}
            for item in cases() if item["id"] in {"Q1", "Q3", "Q4"}
        ]
        document = entry.workflow.document
        return {
            "actor": entry.workflow.actor, "provider": entry.provider, "mode": entry.mode,
            "equipment": equipment, "can_write": can_write, "examples": examples,
            "pending": entry.pending, "conversation_id": entry.workflow.chat.id,
            "history": list(entry.workflow.chat.history),
            "document": document.public() if document is not None else None,
        }

    async def start(request):
        return FileResponse(WEB / "index.html")

    async def health(request):
        return JSONResponse({"status": "ok", "live_enabled": not replay_only,
                             "pdf_max_bytes": documents.MAX_BYTES, "pdf_max_pages": documents.MAX_PAGES})

    async def login(request):
        data = await read_payload(request, Login)
        now = monotonic()
        if len(login_attempts) == login_attempts.maxlen and now - login_attempts[0] < 60:
            raise HTTPException(429, "Wait a minute before trying to sign in again.")
        login_attempts.append(now)
        mode = data.mode or ("replay" if replay_only else "live")
        if replay_only and mode == "live":
            raise HTTPException(422, "This container supports saved examples. Use Windows for live retrieval.")
        try:
            if mode == "replay":
                source = replay_source()
            else:
                source = live_source
            workflow = await asyncio.to_thread(
                session_factory, data.username, data.password, provider=data.provider, source=source,
            )
        except PermissionError:
            raise HTTPException(401, "Invalid user name or password.") from None
        except (OSError, ValueError):
            raise HTTPException(503, "The demo data is unavailable. Run the setup steps.") from None
        remove_expired()
        sessions.pop(request.cookies.get(COOKIE), None)
        if len(sessions) >= 16:
            raise HTTPException(503, "The local demo has too many active sessions.")
        entry = BrowserSession(workflow, data.provider, mode, now + SESSION_SECONDS)
        token = secrets.token_urlsafe(32)
        sessions[token] = entry
        response = JSONResponse(account(entry))
        response.set_cookie(
            COOKIE, token, max_age=SESSION_SECONDS, httponly=True, samesite="strict",
            secure=request.scope["scheme"] == "https",
        )
        return response

    async def logout(request):
        await read_payload(request, Payload)
        sessions.pop(request.cookies.get(COOKIE), None)
        response = JSONResponse({"status": "signed_out"})
        response.delete_cookie(COOKIE)
        return response

    async def upload_pdf(request):
        check_origin(request)
        entry = current(request)
        if entry.mode != "live":
            raise HTTPException(422, "Passez en mode Direct pour joindre un PDF.")
        if entry.pending or entry.upload["stage"] in upload_stages:
            raise HTTPException(409, "Terminez l’opération en cours avant de joindre un PDF.")
        conversation_id = entry.workflow.chat.id
        content_type = request.headers.get("content-type", "").split(";", 1)[0]
        name = unquote(request.headers.get("x-document-name", ""))
        if (content_type not in {"application/pdf", "application/octet-stream"} or not name.lower().endswith(".pdf")
                or not 5 <= len(name) <= 180 or any(char in "/\\:" or not char.isprintable() for char in name)):
            raise HTTPException(415, "Choisissez un fichier PDF avec une extension .pdf.")
        entry.upload = {"stage": "uploading"}
        folder = None
        published = False
        try:
            raw = await asyncio.wait_for(read_body(request, documents.MAX_BYTES), timeout=30)
            if not raw.startswith(b"%PDF-"):
                raise HTTPException(415, "Ce fichier ne possède pas une signature PDF valide.")
            if current(request) is not entry or conversation_id != entry.workflow.chat.id or entry.pending:
                raise HTTPException(409, "La discussion a changé. Joignez à nouveau le document.")
            if operation_lock.locked():
                raise HTTPException(429, "Une recherche ou une indexation est en cours. Réessayez ensuite.")
            async with operation_lock:
                digest = hashlib.sha256(raw).hexdigest()
                cached = next((doc for doc in entry.documents.values()
                               if doc.info["document_sha256"] == digest and doc.info["name"] == name), None)
                if cached is None:
                    if len(entry.documents) >= 3:
                        raise HTTPException(409, "Cette session contient déjà trois PDF. Reconnectez-vous pour libérer le cache.")
                    if entry.files is None:
                        entry.files = TemporaryDirectory(prefix="maintidoc-pdf-")
                    document_id = "PDF-" + uuid4().hex
                    folder = Path(entry.files.name) / document_id
                    (folder / "visuals").mkdir(parents=True)
                    (folder / "original.pdf").write_bytes(raw)
                    save_json(folder / "document.json", {
                        "document_id": document_id, "document_sha256": digest, "name": name,
                        "size": len(raw), "owner": entry.workflow.actor,
                    })
                    del raw
                    started = perf_counter()
                    entry.upload = {"stage": "extracting"}
                    await asyncio.to_thread(documents.child, folder, "extract", timeout=90)
                    entry.upload = {"stage": "indexing"}
                    await asyncio.to_thread(documents.child, folder, "index_texts")
                    if load_json(folder / "document.json")["figures"]:
                        await asyncio.to_thread(documents.child, folder, "index_images")
                    manifest = load_json(folder / "document.json")
                    if "coverage" in manifest:
                        manifest["coverage"]["ingestion_ms"] = round((perf_counter() - started) * 1000)
                        save_json(folder / "document.json", manifest)
                    cached = documents.UploadedDocument(folder, entry.workflow.actor)
                await entry.workflow.set_document(cached)
                entry.documents[cached.info["document_id"]] = cached
                published = True
            entry.upload = {"stage": "ready"}
            return JSONResponse({"document": cached.public()})
        except documents.DocumentError as error:
            entry.upload = {"stage": "error", "message": str(error)}
            code = 504 if error.code == "timeout" else 503 if error.code == "index" else 422
            raise HTTPException(code, str(error)) from None
        except TimeoutError:
            entry.upload = {"stage": "error", "message": "Le téléversement a dépassé le délai."}
            raise HTTPException(408, entry.upload["message"]) from None
        except HTTPException as error:
            message = "Le fichier PDF dépasse la taille autorisée." if error.status_code == 413 else error.detail
            entry.upload = {"stage": "error", "message": message}
            raise HTTPException(error.status_code, message) from None
        except OSError:
            entry.upload = {"stage": "error", "message": documents.ERRORS["index"]}
            raise HTTPException(503, entry.upload["message"]) from None
        finally:
            if folder is not None and not published:
                shutil.rmtree(folder, ignore_errors=True)

    async def pdf_status(request):
        return JSONResponse(current(request).upload)

    async def clear_pdf(request):
        await read_payload(request, Payload)
        entry = current(request)
        if (operation_lock.locked() or entry.pending
                or entry.upload["stage"] in upload_stages):
            raise HTTPException(409, "Terminez l’opération en cours avant de retirer le PDF.")
        async with operation_lock:
            await entry.workflow.set_document(None)
            entry.upload = {"stage": "idle"}
        return JSONResponse({"document": None})

    async def library(request):
        entry = current(request)
        return JSONResponse({
            "san": DOC_ID in allowed_documents(entry.workflow.actor),
            "documents": [document.public() for document in entry.documents.values()],
            "photos": [{"id": key, "name": name} for key, (name, _) in entry.photos.items()],
        })

    async def library_photo(request):
        entry = current(request)
        stored = entry.photos.get(request.path_params["photo_id"])
        if stored is None:
            raise HTTPException(404, "Image indisponible.")
        return Response(stored[1], media_type="image/jpeg")

    async def activate_pdf(request):
        data = await read_payload(request, DocumentSelection)
        entry = current(request)
        if entry.mode != "live" or operation_lock.locked() or entry.pending or entry.upload["stage"] in upload_stages:
            raise HTTPException(409, "Le document actif ne peut pas être changé pendant cette opération.")
        document = uploaded(entry, data.document_id) if data.document_id is not None else None
        if document is None and DOC_ID not in allowed_documents(entry.workflow.actor):
            raise HTTPException(403, "Accès au manuel refusé.")
        async with operation_lock:
            await entry.workflow.set_document(document)
        return JSONResponse({"document": document.public() if document else None})

    async def me(request):
        try:
            async with operation_lock:
                entry = current(request)
        except HTTPException as error:
            if error.status_code == 401 and request.query_params.get("optional") == "1":
                return JSONResponse(None)
            raise
        return JSONResponse(account(entry))

    async def new_chat(request):
        data = await read_payload(request, NewChat)
        entry = current(request)
        review_id = (entry.pending or {}).get("review_id")
        if data.conversation_id != entry.workflow.chat.id or review_id != data.review_id:
            raise HTTPException(409, "Discussion modifiée. Rechargez la page.")
        if operation_lock.locked() or entry.upload["stage"] in upload_stages:
            raise HTTPException(429, "Attendez la fin de la requête en cours.")
        async with operation_lock:
            await entry.workflow.reset(cancel_ticket=bool(review_id))
            entry.pending = None
            entry.upload = {"stage": "idle"}
            return JSONResponse(account(entry))

    async def select_model(request):
        data = await read_payload(request, ModelSelection)
        entry = current(request)
        if data.provider == entry.provider:
            return JSONResponse({"provider": entry.provider})
        if operation_lock.locked():
            raise HTTPException(429, "Attendez la fin de la requête avant de changer de modèle.")
        try:
            async with operation_lock:
                await entry.workflow.switch_provider(data.provider)
                entry.provider = data.provider
        except ValueError as error:
            raise HTTPException(409, str(error)) from None
        return JSONResponse({"provider": entry.provider})

    async def run_operation(entry, command):
        if operation_lock.locked():
            raise HTTPException(429, "The local assistant is busy. Try again when it finishes.")
        try:
            started = perf_counter()
            with groq_budget.trace_question() as provider_calls:
                async with operation_lock:
                    result = await command()
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        except (OSError, RuntimeError) as error:
            kind = error_kind(error)
            return JSONResponse({"message": ERROR_MESSAGES[kind], "diagnostics": {"error": kind,
                                 "groq": groq_budget.metrics(provider_calls)}},
                                status_code=429 if kind == "rate_limit" else 503)
        status = result["status"]
        if details := result.get("diagnostics"):
            details["total_ms"] = round((perf_counter() - started) * 1000)
            details["llm_usage"] = groq_budget.metrics(provider_calls)
            if entry.provider == "groq":
                details["groq"] = details["llm_usage"]
                if provider_calls:
                    details["model"] = provider_calls[-1]["model"]
                    LOGGER.info("groq_usage calls=%s", details["groq"])
            LOGGER.info("method=%s error=%s", details.get("method"), details.get("error"))
        entry.pending = result if status in {"needs_clarification", "awaiting_approval"} else None
        if status == "access_denied":
            return JSONResponse(result, status_code=403)
        if status in {"runtime_error", "tool_unavailable", "write_unconfirmed"}:
            result["message"] = {
                "runtime_error": result.get("answer", {}).get("message", ERROR_MESSAGES["internal"]),
                "tool_unavailable": "The MCP service did not complete the request.",
                "write_unconfirmed": "Check open tickets before submitting another draft.",
            }[status]
        if result.get("diagnostics", {}).get("error") == "rate_limit":
            models = {call["model"] for call in provider_calls}
            models.add(groq_budget.selected_model())
            wait = ceil(max(groq_budget.remaining_wait(model) for model in models))
            headers = {}
            if wait:
                headers["Retry-After"] = str(wait)
                result["message"] = result["answer"]["message"] = (
                    f"Groq demande d’attendre encore environ {wait} s. Votre question reste prête à être renvoyée."
                )
                result["diagnostics"]["groq"]["retry_after_seconds"] = wait
            return JSONResponse(result, status_code=429, headers=headers)
        return JSONResponse(result, status_code=503 if "message" in result else 200)

    async def ask(request):
        data = await read_payload(request, Question, limit=2_850_000)
        entry = current(request)
        payload = {"question": data.question.strip(), "visual_hint": data.visual_hint.strip()}
        if entry.upload["stage"] in upload_stages:
            raise HTTPException(409, "Attendez que le PDF soit prêt avant de poser une question.")
        if entry.pending:
            raise HTTPException(409, "Resolve the pending clarification or approval first.")
        if entry.workflow.document is None and not allowed_documents(entry.workflow.actor):
            return await run_operation(entry, lambda: entry.workflow.request(payload))
        if entry.mode == "replay":
            if data.photo:
                raise HTTPException(422, "Select live retrieval to use a photo.")
            match = next((item for item in cases() if item["question"] == payload["question"]), None)
            if match:
                payload["visual_hint"] = match.get("visual_query", "")
            elif not greeting_reply(payload["question"], payload["visual_hint"]) and not metadata(payload["question"]):
                raise HTTPException(422, "Choisissez un exemple ou connectez-vous en recherche en direct.")

        async def ask_with_photo():
            if data.photo:
                image = await asyncio.to_thread(prepare_photo, data.photo)
                key = hashlib.sha256(image).hexdigest()
                if key not in entry.photos:
                    if len(entry.photos) >= 12:
                        entry.photos.pop(next(iter(entry.photos)))
                    entry.photos[key] = (data.photo_name or "Image jointe", image)
                return await entry.workflow.ask_photo(payload, data.photo, photo_reader)
            return await entry.workflow.request(payload)

        return await run_operation(entry, ask_with_photo)

    async def maintenance(request):
        data = await read_payload(request, Maintenance)
        entry = current(request)
        return await run_operation(entry, lambda: entry.workflow.request(data.model_dump(exclude_none=True)))

    async def resume(request):
        """Reprendre uniquement la clarification ou la décision en attente de cette session."""
        data = await read_payload(request, FollowUp)
        entry = current(request)
        if (entry.pending or {}).get("review_id") != data.review_id:
            raise HTTPException(409, "Ce brouillon a changé. Rechargez la page.")
        return await run_operation(entry, lambda: entry.workflow.resume(data.reply.strip()))

    async def citation(request):
        entry = current(request)
        reference = request.query_params.get("ref", "")
        if not reference or len(reference) > 100:
            raise HTTPException(422, "Choose a citation to open.")
        try:
            if reference.startswith("PDF-"):
                document = uploaded(entry, reference.split(":", 1)[0])
                source = await asyncio.to_thread(document.citation, reference)
            else:
                source = await asyncio.to_thread(entry.workflow.open_citation, reference)
        except PermissionError:
            raise HTTPException(403, "Access denied for this document.") from None
        except (ValueError, OSError):
            raise HTTPException(404, "This citation is unavailable.") from None
        if "image" in source:
            return Response(source["image"], media_type=source["media_type"])
        return JSONResponse(source)

    def uploaded(entry, document_id):
        document = entry.documents.get(document_id)
        if document is None or document.info["owner"] != entry.workflow.actor:
            raise HTTPException(403, "Accès au document refusé.")
        return document

    async def manual(request):
        """Servir uniquement le manuel accessible à la session courante."""
        entry = current(request)
        if document_id := request.query_params.get("doc"):
            document = uploaded(entry, document_id)
            if request.url.path.endswith(".pdf"):
                raise HTTPException(404, "Ouvrez les pages du PDF dans MaintiDoc.")
            if (value := request.query_params.get("page")) is None:
                return JSONResponse(document.public())
            if not value.isascii() or not value.isdigit() or len(value) > 5 or not 1 <= int(value) <= document.info["pages"]:
                raise HTTPException(404, "Page indisponible.")
            if operation_lock.locked():
                raise HTTPException(429, "Attendez la fin du traitement en cours pour ouvrir la page.")
            try:
                async with operation_lock:
                    content = await asyncio.to_thread(document.page, int(value))
            except (OSError, RuntimeError, documents.DocumentError):
                raise HTTPException(422, "Impossible d’afficher cette page du PDF.") from None
            return Response(content, media_type="image/png")
        if DOC_ID not in allowed_documents(entry.workflow.actor):
            raise HTTPException(403, "Accès au manuel refusé.")
        if not MANUAL.is_file():
            raise HTTPException(404, "Manuel indisponible.")
        if request.url.path.endswith(".pdf"):
            return FileResponse(MANUAL, media_type="application/pdf")
        import pymupdf

        with pymupdf.open(MANUAL) as document:
            if "page" not in request.query_params:
                return JSONResponse({
                    "id": DOC_ID, "version": fingerprint(MANUAL)[:12], "pages": len(document),
                })
            value = request.query_params["page"]
            if not value.isascii() or not value.isdigit() or len(value) > 5 or not 1 <= int(value) <= len(document):
                raise HTTPException(404, "Page indisponible.")
            page = document[int(value) - 1]
            return Response(page.get_pixmap(dpi=144).tobytes("png"), media_type="image/png")

    async def metrics(request):
        current(request)
        return JSONResponse(monitoring.snapshot())

    async def error_response(request, error):
        return JSONResponse({"message": error.detail}, status_code=error.status_code)

    app = Starlette(routes=[
        Route("/", start, name="home"),
        Mount("/assets", StaticFiles(directory=WEB), name="assets"),
        Route("/healthz", health, name="health"),
        Route("/api/login", login, methods=["POST"], name="login"),
        Route("/api/logout", logout, methods=["POST"], name="logout"),
        Route("/api/me", me, name="session"),
        Route("/api/new", new_chat, methods=["POST"], name="new"),
        Route("/api/model", select_model, methods=["POST"], name="model"),
        Route("/api/ask", ask, methods=["POST"], name="ask"),
        Route("/api/pdf", upload_pdf, methods=["POST"]),
        Route("/api/pdf", pdf_status, methods=["GET"]),
        Route("/api/pdf/remove", clear_pdf, methods=["POST"]),
        Route("/api/library", library),
        Route("/api/library/photos/{photo_id}", library_photo),
        Route("/api/library/activate", activate_pdf, methods=["POST"]),
        Route("/api/maintenance", maintenance, methods=["POST"], name="maintenance"),
        Route("/api/resume", resume, methods=["POST"], name="resume"),
        Route("/api/citation", citation, name="citation"),
        Route("/api/manual", manual),
        Route("/api/manual.pdf", manual),
        Route("/api/metrics", metrics, name="metrics"),
    ], exception_handlers={HTTPException: error_response}, lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    async def observe(request, call_next):
        started = perf_counter()
        try:
            response = await call_next(request)
        except Exception as error:
            LOGGER.error("Internal request failure %s", type(error).__name__)
            response = JSONResponse({"message": "The local application could not complete this request."}, status_code=500)
        response.headers.update({
            "Content-Security-Policy": POLICY,
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Cache-Control": "no-store",
        })
        path = request.scope["path"]
        if path.startswith("/api/"):
            labels = {"login", "logout", "me", "model", "ask", "maintenance", "resume", "citation", "metrics", "pdf"}
            action = path.removeprefix("/api/")
            monitoring.record(action if action in labels else "unknown",
                              response.status_code, (perf_counter() - started) * 1000)
        return response

    app.add_middleware(BaseHTTPMiddleware, dispatch=observe)
    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    container = os.environ.get("MAINTIDOC_REPLAY_ONLY") == "1"
    host = "0.0.0.0" if container else "127.0.0.1"
    uvicorn.run(create_app(replay_only=container), host=host, port=args.port,
                access_log=False, proxy_headers=False)


if __name__ == "__main__":
    main()
