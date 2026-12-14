"""Test the final web application without hosted model or Telegram credentials."""

import asyncio
import secrets
from base64 import b64encode
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

import httpx
import pymupdf

from app import documents
from app.config import DATA, EVALUATION, EXTRACTION, load_json, save_json
from app.answers import supported_answer
from app.agent import replay_source
from app.retrieval import lookup_figure, identifiers
from tests.mcp import persisted_tickets
from app.security import enroll
from app.session import sign_in
from app.main import create_app
from app.photo import MAX_DESCRIPTION_LENGTH, Observation, prepare_photo
from app.telegram import TelegramReader, download_photo


ORIGIN = "http://127.0.0.1"
ORANGE = "Que signifie un voyant orange sur le SAN-LAB 2000 ?"
FIGURE = "Which figure shows the two independent Fibre Channel paths?"
CONTROLLERS = "Quels contrôleurs possède le SAN-LAB 2000 ?"


async def verify(directory):
    governance, database = directory / "auth.sqlite3", directory / "tickets.sqlite3"
    passwords = {actor: secrets.token_urlsafe(18) for actor in ("technician", "observer", "other-team")}
    for actor, password in passwords.items():
        enroll(governance, actor, password)

    def factory(actor, password, *, provider, source):
        def fictional_answer(question, evidence, image):
            quote = "deux controleurs (A et B)"
            reference = next(ref for ref, text in evidence.items() if quote in text)
            return supported_answer("answered", "Deux contrôleurs, A et B.", reference, quote)

        replay = replay_source()

        def fixture_source(modality, question, visual_hint):
            if "controllers and disk enclosures" in visual_hint:
                return lookup_figure(modality, "FIG-03")
            if any(ref.startswith("FIG-") for ref in identifiers(question)):
                return lookup_figure(modality, question)
            return replay(modality, question, visual_hint)

        return sign_in(actor, password, governance=governance, database=database,
                       provider=provider, source=fixture_source, generate=fictional_answer)

    photo_calls = []
    long_observation = Observation(description="AL-02, orange. " + "Panel label. " * 40)
    assert len(long_observation.description) <= MAX_DESCRIPTION_LENGTH
    assert long_observation.description.startswith("AL-02, orange.")

    def observation(encoded, provider):
        assert prepare_photo(encoded).startswith(b"\xff\xd8")
        photo_calls.append(provider)
        return "controllers and disk enclosures" if encoded == fig03 else (
            "two independent Fibre Channel paths multipathing network switches")

    fig03 = b64encode((EXTRACTION / "images/p04_image_01.png").read_bytes()).decode("ascii")

    app = create_app(session_factory=factory, photo_reader=observation)

    def browser():
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=ORIGIN,
                                 headers={"Origin": ORIGIN})

    async def login(client, actor, mode="replay"):
        response = await client.post("/api/login", json={
            "username": actor, "password": passwords[actor], "mode": mode, "provider": "groq",
        })
        assert response.status_code == 200, response.text
        cookie = response.headers["set-cookie"]
        assert "HttpOnly" in cookie and "SameSite=strict" in cookie
        return response.json()

    async with browser() as technician, browser() as observer, browser() as outsider:
        home = await technician.get("/")
        assert home.status_code == 200 and "Assistant documentaire" in home.text
        assert 'value="qlora"' in home.text and 'value="qlora" selected' not in home.text
        assert "frame-ancestors 'none'" in home.headers["content-security-policy"]
        assert (await technician.get("/assets/app.js")).status_code == 200
        assert (await technician.get("/api/me")).status_code == 401
        assert (await technician.post("/api/model", json={"provider": "groq"})).status_code == 401
        assert (await technician.get("/api/manual.pdf")).status_code == 401
        wrong = await technician.post("/api/login", json={"username": "technician", "password": "wrong"})
        assert wrong.status_code == 401
        cross_site = await technician.post("/api/login", headers={"Origin": "https://example.invalid"}, json={})
        assert cross_site.status_code == 403
        assert (await technician.get("/healthz", headers={"Host": "example.invalid"})).status_code == 400

        tech = await login(technician, "technician")
        assert (await technician.get("/api/manual.pdf")).content.startswith(b"%PDF")
        assert (await technician.get("/api/manual")).json()["version"]
        assert (await technician.get("/api/manual?page=5")).headers["content-type"] == "image/png"
        assert (await technician.get("/api/manual?page=0")).status_code == 404
        assert tech["can_write"] and tech["provider"] == "groq"
        assert (await technician.post("/api/model", json={"provider": "unknown"})).status_code == 422
        change = await technician.post("/api/model", json={"provider": "ollama"})
        assert change.status_code == 200 and "set-cookie" not in change.headers
        current = (await technician.get("/api/me")).json()
        assert current["provider"] == "ollama" and current["actor"] == "technician"
        assert current["mode"] == tech["mode"] and current["can_write"]
        answer = await technician.post("/api/ask", json={"question": CONTROLLERS})
        assert answer.status_code == 200 and answer.json()["method"] == "ollama", answer.text
        hello = await technician.post("/api/ask", json={"question": "Hi!"})
        assert hello.status_code == 200 and hello.json()["status"] == "greeting", hello.text
        assert hello.json()["answer"]["message"].startswith("Hi!") and not hello.json()["answer"]["claims"]
        asked = await technician.post("/api/ask", json={"question": ORANGE})
        assert asked.json()["status"] == "needs_clarification", asked.text
        assert (await technician.get("/api/me")).json()["pending"]["status"] == "needs_clarification"
        assert (await technician.post("/api/model", json={"provider": "groq"})).status_code == 409
        follow = await technician.post("/api/resume", json={"reply": "AL-04"})
        ref = follow.json()["answer"]["claims"][0]["source_id"]
        page = await technician.get("/api/citation", params={"ref": ref})
        assert follow.json()["status"] == "answered" and page.json()["page"] == 5
        assert (await technician.post("/api/model", json={"provider": "groq"})).json()["provider"] == "groq"
        answer = await technician.post("/api/ask", json={"question": CONTROLLERS})
        assert answer.status_code == 200 and answer.json()["method"] == "groq", answer.text
        before = (await technician.get("/api/me")).json()
        switched = await technician.post("/api/model", json={"provider": "qlora"})
        assert switched.json()["provider"] == "qlora"
        after = (await technician.get("/api/me")).json()
        assert after["conversation_id"] == before["conversation_id"] and after["history"] == before["history"]
        answer = await technician.post("/api/ask", json={"question": CONTROLLERS})
        assert answer.status_code == 200 and answer.json()["method"] == "qlora", answer.text

        visual = await technician.post("/api/ask", json={"question": FIGURE})
        diagram = visual.json()["diagram"]
        source = await technician.get("/api/citation", params={"ref": diagram["source_id"]})
        assert source.headers["content-type"] == "image/png" and diagram["figure_id"] == "FIG-02"

        read = {"operation": "equipment_context", "equipment_id": "SAN-LAB-2000"}
        records = await technician.post("/api/maintenance", json=read)
        assert records.json()["status"] == "read_complete"
        assert len(records.json()["records"]["get_equipment_history"]["history"]) == 2
        payload = {**read, "operation": "create_ticket", "title": "Temporary test",
                   "description": "Fictional Stage 7 demonstration."}
        draft = await technician.post("/api/maintenance", json=payload)
        assert draft.json()["draft"]["title"] == payload["title"] and not persisted_tickets(database)
        review = draft.json()["review_id"]
        reset = {"conversation_id": tech["conversation_id"]}
        assert (await technician.post("/api/new", json=reset)).status_code == 409
        fresh = (await technician.post("/api/new", json={**reset, "review_id": review})).json()
        assert not fresh["history"] and fresh["conversation_id"] != tech["conversation_id"]
        assert not persisted_tickets(database)
        assert (await technician.post("/api/new", json=reset)).status_code == 409
        draft = await technician.post("/api/maintenance", json=payload)
        stale = await technician.post("/api/resume", json={"reply":"approve","review_id":review})
        assert stale.status_code == 409 and not persisted_tickets(database)
        approved = await technician.post("/api/resume", json={"reply": "approve", "review_id":draft.json()["review_id"]})
        assert approved.json()["status"] == "ticket_created" and len(persisted_tickets(database)) == 1

        assert not (await login(observer, "observer", mode="live"))["can_write"]
        denied = await observer.post("/api/maintenance", json=payload)
        assert denied.status_code == 403
        image = load_json(EXTRACTION / "images.json")[2]
        encoded = b64encode((DATA / image["image_path"]).read_bytes()).decode("ascii")
        visual = await observer.post("/api/ask", json={"question": FIGURE, "photo": encoded})
        assert visual.json()["photo_observation"] and photo_calls == ["groq"]
        assert (await observer.post("/api/model", json={"provider": "qlora"})).status_code == 200
        visual = await observer.post("/api/ask", json={"question": FIGURE, "photo": encoded})
        assert visual.json()["photo_observation"] and photo_calls == ["groq", "ollama"]

        await login(outsider, "other-team", mode="live")
        assert (await outsider.post("/api/ask", json={"question": ORANGE, "photo": encoded})).status_code == 403
        assert (await outsider.get("/api/citation", params={"ref": ref})).status_code == 403
        assert (await outsider.get("/api/manual.pdf")).status_code == 403
        assert photo_calls == ["groq", "ollama"]
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((72, 72), "Test document for the library.")
            fixture = pdf.tobytes()
        with patch("app.documents.child", side_effect=lambda folder, action, **kwargs:
                   documents.extract(folder) if action == "extract" else None):
            uploaded = await observer.post("/api/pdf", content=fixture, headers={
                "Content-Type": "application/pdf", "X-Document-Name": "Library.pdf",
            })
        assert uploaded.status_code == 200, uploaded.text
        doc = uploaded.json()["document"]
        library = (await observer.get("/api/library")).json()
        assert library["san"] and library["documents"] == [doc]
        assert len(library["photos"]) == 1
        photo_url = "/api/library/photos/" + library["photos"][0]["id"]
        assert (await observer.get(photo_url)).headers["content-type"] == "image/jpeg"
        assert (await outsider.get(photo_url)).status_code == 404
        assert (await outsider.get("/api/library")).json() == {"san": False, "documents": [], "photos": []}
        assert (await outsider.post("/api/library/activate", json={"document_id": doc["document_id"]})).status_code == 403
        previous = (await observer.get("/api/me")).json()["conversation_id"]
        reset_observer = await observer.post("/api/new", json={"conversation_id": previous})
        assert reset_observer.json()["document"] is None
        assert (await observer.get("/api/library")).json() == library
        selected = await observer.post("/api/library/activate", json={"document_id": doc["document_id"]})
        assert selected.json()["document"] == doc
        assert (await observer.post("/api/library/activate", json={"document_id": None})).json()["document"] is None
        await technician.post("/api/ask", json={"question": ORANGE})
        me = (await technician.get("/api/me")).json()
        assert me["history"][-1]["question"] == ORANGE and me["pending"]
        for _ in range(2):
            me = (await technician.post("/api/new", json={"conversation_id":me["conversation_id"]})).json()
            assert not me["history"] and not me["pending"]
        snapshot = (await technician.get("/api/metrics")).json()
        assert snapshot["requests"] >= 15 and snapshot["denied"] >= 5 and snapshot["p95_ms"] > 0
        await technician.post("/api/logout", json={})
        assert (await technician.get("/api/me")).status_code == 401

    reader = TelegramReader(factory("observer", passwords["observer"], provider="ollama", source=replay_source()), 42)
    message = {"from": {"id": 42}, "chat": {"type": "private", "id": 42}, "text": ORANGE}
    assert await reader.answer({"message": {**message, "from": {"id": 99}}}) is None
    assert await reader.answer({"message": {**message, "chat": {"type": "group", "id": 42}}}) is None
    assert (await reader.answer({"message": {**message, "text": "Bonjour !"}})).startswith("Bonjour !")
    assert "AL-04" in await reader.answer({"message": message})
    reply = await reader.answer({"message": {**message, "text": "AL-02"}})
    assert "AL-02 — Disque en pre-alerte" in reply and "SAN-MAN-001:p5:page_05_text" in reply
    assert "PDF" in await reader.answer({"message": {**message, "text": "", "document": {"file_id": "test"}}})
    assert "Nouvelle discussion" in await reader.answer({"message": {**message, "text": "/new"}})
    download = AsyncMock(return_value=b"test image transport")
    photo = {"width": 200, "height": 160, "file_size": 100, "file_id": "photo"}
    photo_message = {**message, "text": "", "photo": [photo]}
    assert await reader.answer({"message": {**photo_message, "from": {"id": 99}}}, download) is None
    download.assert_not_awaited()
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: httpx.Response(
        200, json={"ok": True, "result": {"file_size": 5, "file_path": "photos/file_1.jpg"}}
    )), base_url="https://telegram.test/api/") as fake_api:
        async with httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, content=b"image")
        ), base_url="https://telegram.test/files/") as fake_files:
            assert await download_photo(fake_api, fake_files, "photo") == b"image"
    reader.session.ask_photo = AsyncMock(return_value={
        "status": "answered", "answer": {"claims": []}, "diagram": {"figure_id": "FIG-03", "page": 4},
    })
    assert "FIG-03 · page 4" in await reader.answer({"message": photo_message}, download)
    download.assert_awaited_once_with("photo")

    async with browser() as vision:
        await login(vision, "observer", "live")
        figure = await vision.post("/api/ask", json={"question": "Que représente cette image et sur quelle page est-elle ?",
                                                    "photo": fig03})
        assert figure.json()["diagram"]["figure_id"] == "FIG-03", figure.text
        followup = {"question": "Dans quelle page exactement se trouve cette figure ?"}
        assert (await vision.post("/api/ask", json=followup)).json()["diagram"]["page"] == 4
        (await vision.post("/api/model", json={"provider": "ollama"})).raise_for_status()
        assert (await vision.post("/api/ask", json=followup)).json()["diagram"]["page"] == 4
        await vision.post("/api/ask", json={"question": "Question sans exemple"})
        assert (await vision.post("/api/ask", json=followup)).json()["diagram"]["page"] == 4
        explicit = await vision.post("/api/ask", json={"question": "Où se trouve la figure FIG-04 ?"})
        assert explicit.json()["diagram"]["page"] == 5
        assert (await vision.post("/api/ask", json=followup)).json()["diagram"]["page"] == 5

    return dict.fromkeys([
        "web_home_and_assets", "login_and_logout", "origin_and_host_checks",
        "provider_switch_preserves_session",
        "greeting_bypasses_retrieval",
        "clarification_and_citation", "protected_diagram", "mcp_history",
        "ticket_written_after_approval", "role_and_document_isolation",
        "bounded_photo_observation", "metadata_only_monitoring", "telegram_private_read_only",
        "figure_context_exact_regression", "telegram_authorized_photo_transport", "session_library_isolation",
    ], True)


async def main():
    with TemporaryDirectory(prefix="maintidoc-stage7-") as directory:
        checks = await verify(Path(directory))
    save_json(EVALUATION / "stage7_web_report.json", {
        "scope": "Local web, real MCP stdio, simulated photo/answer model and Telegram updates.",
        "checks": checks,
    })
    for check in checks:
        print(f"PASS {check}", flush=True)
    print(f"Passed {len(checks)} application checks.", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
