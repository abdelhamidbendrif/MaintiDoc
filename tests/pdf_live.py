"""Exercise private PDF ingestion, real Qdrant retrieval and configured providers."""

import argparse
import asyncio
import base64
import io
import json
import secrets
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.parse import quote

import httpx
import pymupdf
from PIL import Image, ImageDraw

from app.config import ANSWER_MODELS
from app.main import create_app
from app.security import enroll
from app.session import sign_in


def pdfs():
    """Make separate reproducible documents with no private user data."""
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((60, 85), "Laboratory pump PX-27\nThe PX-27 pump has a ceramic impeller.\n"
                         "The PX-27 pump uses a silver inlet filter.\n"
                         "The PX-27 inlet filter prevents particles from reaching the impeller.")
        yield "Pump guide.pdf", pdf.tobytes()
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((60, 85), "Guide du musee fictif\nLa salle Azur expose les instruments de musique.\n"
                         "La salle Ocre presente les cartes anciennes.")
        yield "Museum guide.pdf", pdf.tobytes()
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((60, 85), "Guide de l'aquarium\nLe circuit de filtration utilise un filtre a charbon.\n"
                         "Le schema page 1 montre le circuit de filtration: bac, pompe, filtre, puis retour au bac.")
        for row in range(4):
            page.draw_line((60, 240 + row * 28), (342, 240 + row * 28))
        for col in range(3):
            page.draw_line((60 + col * 141, 240), (60 + col * 141, 324))
        for index, labels in enumerate((("Composant", "Role"), ("Pompe", "Circulation"), ("Filtre", "Filtration"))):
            for col, label in enumerate(labels):
                page.insert_text((66 + col * 141, 259 + index * 28), label)
        for index, label in enumerate(("Bac", "Pompe", "Filtre")):
            left = 60 + index * 100
            page.draw_rect((left, 370, left + 80, 405))
            page.insert_text((left + 12, 392), label)
        yield "Aquarium guide.pdf", pdf.tobytes()


async def run(output, providers, vision):
    with TemporaryDirectory(prefix="maintidoc-pdf-test-") as temp:
        governance = Path(temp) / "governance.sqlite"
        database = Path(temp) / "mcp.sqlite"
        password = secrets.token_urlsafe(24)
        for actor in ("technician", "observer"):
            enroll(governance, actor, password)
        app = create_app(session_factory=partial(sign_in, governance=governance, database=database))
        origin = "http://127.0.0.1"
        transport = httpx.ASGITransport(app=app)
        rows = []

        def record(case, response, start, passed, **details):
            row = {"case": case, "http": response.status_code, "seconds": round(perf_counter() - start, 3),
                   "passed": bool(passed), **details}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            with output.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")

        async def login(client, actor, provider, mode="live"):
            response = await client.post("/api/login", json={
                "username": actor, "password": password, "provider": provider, "mode": mode,
            })
            response.raise_for_status()
            return response.json()

        async def upload(client, name, contents, status=200):
            start = perf_counter()
            response = await client.post("/api/pdf", content=contents, headers={
                "Content-Type": "application/pdf", "X-Document-Name": quote(name),
            })
            record("upload " + name, response, start, response.status_code == status, result=response.json())
            if status == 200:
                response.raise_for_status()
                return response.json()["document"]

        async def ask(client, question, scope, expected, keywords=(), providers_used=(), photo=None):
            start = perf_counter()
            payload = {"question": question}
            if photo:
                payload["photo"] = photo
            response = await client.post("/api/ask", json=payload)
            result = response.json()
            answer = result.get("answer", {})
            verified = []
            for claim in answer.get("claims", []):
                source_id = claim["source_id"]
                assert source_id.startswith(scope + ":")
                citation = await client.get("/api/citation", params={"ref": source_id})
                citation.raise_for_status()
                source = citation.json()
                assert " ".join(claim["quote"].split()) in " ".join(source.get("source_text", source["text"]).split())
                verified.append(source_id)
            combined = " ".join(claim["text"] for claim in answer.get("claims", [])).casefold()
            passed = (response.status_code == 200 and result.get("status") in expected
                      and all(word in combined for word in keywords)
                      and (not keywords or bool(verified))
                      and (not providers_used or result.get("method") in providers_used)
                      and (photo is None or bool(result.get("photo_observation"))))
            record(question, response, start, passed, result=result, verified=verified)
            return result

        async with (httpx.AsyncClient(transport=transport, base_url=origin, headers={"Origin": origin}) as first,
                    httpx.AsyncClient(transport=transport, base_url=origin, headers={"Origin": origin}) as second):
            initial = await login(first, "technician", providers[0])
            await login(second, "observer", providers[0], mode="replay")
            await upload(second, "Replay.pdf", b"%PDF-", 422)
            await login(second, "observer", providers[0])
            await upload(first, "Bad signature.pdf", b"not a PDF", 415)
            await upload(first, "Damaged.pdf", b"%PDF-1.7\ninvalid", 422)
            with pymupdf.open() as empty:
                empty.new_page()
                await upload(first, "No text layer.pdf", empty.tobytes(), 422)
                await upload(first, "Locked.pdf", empty.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256,
                             user_pw="private", owner_pw="owner"), 422)
            (pump_name, pump_bytes), (museum_name, museum_bytes), (sea_name, sea_bytes) = list(pdfs())
            pump = await upload(first, pump_name, pump_bytes)
            assert (await upload(first, pump_name, pump_bytes))["document_id"] == pump["document_id"]
            assert (await first.get("/api/me")).json()["document"] == pump
            for provider in providers:
                (await first.post("/api/model", json={"provider": provider})).raise_for_status()
                await ask(first, "What material is the impeller of the PX-27 pump made of?",
                          pump["document_id"], {"answered", "partial"}, ("ceramic",), (provider,))
            await ask(first, "What kind of inlet filter does it use?", pump["document_id"],
                      {"answered", "partial"}, ("silver",))
            await ask(first, "What is the rated maximum flow of the PX-27 pump?", pump["document_id"],
                      {"insufficient_evidence"})
            await ask(first, "Que signifie AL-04 ?", pump["document_id"], {"insufficient_evidence"})
            start = perf_counter()
            response = await first.post("/api/ask", json={"question": "Combien de pages contient ce document ?"})
            record("PDF page count", response, start, "1 page." in response.json().get("answer", {}).get("message", ""))
            ref = pump["document_id"] + ":p1:page_01_text_01"
            for path, params in (("/api/citation", {"ref": ref}), ("/api/manual", {"doc": pump["document_id"], "page": 1})):
                start = perf_counter()
                response = await second.get(path, params=params)
                record("cross-user " + path, response, start, response.status_code == 403)
            start = perf_counter()
            response = await first.get("/api/manual", params={"doc": pump["document_id"], "page": 1})
            record("authorized page", response, start, response.status_code == 200 and
                   response.headers["content-type"] == "image/png")
            (await first.post("/api/model", json={"provider": providers[0]})).raise_for_status()
            museum = await upload(first, museum_name, museum_bytes)
            await ask(first, "Que présente la salle Ocre ?", museum["document_id"],
                      {"answered", "partial"}, ("cartes",), (providers[0],))
            aquarium = await upload(first, sea_name, sea_bytes)
            await ask(first, "Quel composant assure la circulation d’après le tableau ?", aquarium["document_id"],
                      {"answered", "partial"}, ("pompe",))
            figure = await ask(first, "Montre le schéma du circuit de filtration de l’aquarium.",
                               aquarium["document_id"], {"answered", "partial"}, ("filtr",))
            if figure.get("diagram"):
                start = perf_counter()
                response = await first.get("/api/citation", params={"ref": figure["diagram"]["source_id"]})
                record("aquarium diagram", response, start, response.status_code == 200 and
                       response.headers["content-type"] == "image/png")
            else:
                record("aquarium diagram", response, perf_counter(), False)
            new = await first.post("/api/new", json={"conversation_id": initial["conversation_id"]})
            assert new.json()["document"] is None
            await ask(first, "Que signifie AL-04 ?", "SAN-MAN-001", {"answered"}, ("faible",))
            if vision:
                with Image.new("RGB", (280, 170), "#303030") as image:
                    ImageDraw.Draw(image).ellipse((110, 55, 170, 115), fill="#ff8800")
                    buffer = io.BytesIO()
                    image.save(buffer, format="PNG")
                await ask(first, "Que signifie le voyant orange sur le SAN-LAB 2000 ?", "SAN-MAN-001",
                          {"needs_clarification"}, ("al-01", "al-02", "al-04"),
                          photo=base64.b64encode(buffer.getvalue()).decode("ascii"))
        print(sum(row["passed"] for row in rows), "/", len(rows), "checks passed.", flush=True)
        if any(not row["passed"] for row in rows):
            raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--providers", nargs="+", choices=ANSWER_MODELS, default=["groq", "ollama", "qlora"])
    parser.add_argument("--output", type=Path, default=Path("evaluation/pdf_live_results.jsonl"))
    parser.add_argument("--vision", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args.output, args.providers, args.vision))
