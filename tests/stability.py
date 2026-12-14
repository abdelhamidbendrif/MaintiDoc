"""Offline regression checks with the current PDF, Qdrant and simulated providers."""

import json
import tempfile
import unittest
from collections import defaultdict, deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from groq import Groq

from app import answers, config, conversation, documents, retrieval
from app import groq_budget
from app.document_evidence import explicit_pages, led_codes
from app.agent import build_graph, draft_answer, replay_source
from app.session import sign_in
from app.security import enroll
from ingestion.extraction import extract_manual
from ingestion.indexing import verify_text


class Documents(unittest.TestCase):
    def test_wide_pdf_layout_keeps_columns_and_late_text(self):
        import pymupdf

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pdf_path = folder / "original.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page(width=1600, height=850)
                for index in range(18):
                    y = 40 + index * 26
                    page.insert_text((60, y), f"Component entry {index + 1}.")
                    page.insert_text((1300, y), f"Packing entry {index + 1}.")
                page.insert_text((60, 550), "To read the identifier, pull out\nthe label on the back of the enclosure.")
                page.insert_text((1300, 550), "Packing materials should be stored separately.")
                pdf.save(pdf_path)
            config.save_json(folder / "document.json", {
                "document_id": folder.name, "document_sha256": config.fingerprint(pdf_path),
            })
            documents.extract(folder)
            info = config.load_json(folder / "document.json")
            records = config.load_json(folder / "texts.json")
            contiguous = "To read the identifier, pull out the label on the back of the enclosure."
            self.assertTrue(any(contiguous in " ".join(row["text"].split()) for row in records))
            self.assertFalse(info["truncated"])

    def test_units_and_condition_associations(self):
        ref = "test:p1:note"
        quote = "Four screws and three screws for 35 W and 65 W CPU respectively."
        proof = {ref: quote}
        for wrong in ("35 W : trois vis ; 65 W : quatre vis", "35 W et 65 W : trois vis",
                      "Trois vis pour les deux puissances."):
            self.assertTrue(answers.checked_claims(answers.supported_answer("answered", wrong, ref, quote), proof))
        correct = answers.supported_answer("answered", "35 W : quatre vis ; 65 W : trois vis", ref, quote)
        self.assertFalse(answers.checked_claims(correct, proof))
        self.assertEqual(led_codes("deux clignotements orange et trois blancs"), {(2, 3)})
        self.assertEqual(led_codes("What does amber LED state 2 and white LED state 3 mean?"), {(2, 3)})
        self.assertEqual(explicit_pages("uniquement page 24"), (24,))

    def test_groq_rate_limit_records_wait_and_rejects_extra_requests(self):
        messages = [{"role": "system", "content": "Return JSON."}, {"role": "user", "content": "{}"}]
        attempts = []

        def serve(request):
            attempts.append(request)
            return httpx.Response(429, headers={"Retry-After": "15", "X-RateLimit-Remaining-Tokens": "0",
                                                "X-RateLimit-Reset-Tokens": "19s"},
                                  json={"error": {"message": "quota"}})

        with (patch.object(groq_budget, "_attempts", defaultdict(deque)),
              patch.object(groq_budget, "_cooldown", {}),
              Groq(api_key="fixture", http_client=httpx.Client(transport=httpx.MockTransport(serve)), max_retries=0) as client,
              groq_budget.trace_question() as calls):
            for _ in range(2):
                with self.assertRaises(answers.GenerationError) as rejected:
                    answers.groq_content(messages, None, None, client)
                self.assertEqual(rejected.exception.kind, "rate_limit")
        self.assertEqual(len(attempts), 1)
        self.assertEqual(groq_budget.metrics(calls)["api_calls"], 1)
        self.assertIsNone(groq_budget.metrics(calls)["total_tokens"])
        self.assertEqual(calls[0]["limits"]["retry-after"], "15")

    def test_qlora_truncation_retry_increases_budget_without_changing_schema(self):
        messages = [{"role": "system", "content": answers.QLORA_SYSTEM},
                    {"role": "user", "content": "{}"}]
        raw = '{"status":"insufficient_evidence","claims":[]}'
        with patch.object(answers, "ollama_content", side_effect=[answers.GenerationError("incomplete"), raw]) as call:
            result = answers.generate_structured(messages, None, None, "qlora", None, schema=answers.GeneratedAnswer)
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual([item.kwargs["budget"] for item in call.call_args_list], [384, 640])
        self.assertTrue(all(item.kwargs["schema"] is answers.GeneratedAnswer for item in call.call_args_list))

    def test_qlora_uses_the_trained_text_contract(self):
        ref = "SAN-MAN-001:p3:p03_table_01"
        quote = "Zoning Regles de visibilite des ports dans une fabric"
        raw = json.dumps(answers.supported_answer("answered", "Le zoning règle la visibilité des ports.", ref, quote))
        client = SimpleNamespace(chat=lambda **kwargs: SimpleNamespace(
            done=True, done_reason="stop", message=SimpleNamespace(content=raw),
        ))
        with patch.object(client, "chat", wraps=client.chat) as chat:
            generated = answers.generate_answer("Qu’est-ce que le zoning ?", {ref: quote}, None,
                                                provider="qlora", client=client)
        request = chat.call_args.kwargs
        self.assertEqual(request["model"], "maintidoc-finetuned")
        self.assertEqual(request["format"], answers.GeneratedAnswer.model_json_schema())
        self.assertEqual(json.loads(request["messages"][1]["content"])["evidence"], {ref: quote})
        self.assertEqual(request["keep_alive"], 0)
        self.assertNotIn("think", request)
        self.assertEqual(generated["claims"][0]["quote"], quote)
        with self.assertRaises(ValueError):
            answers.generate_answer("Analyse cette photo.", {ref: quote}, {"figure_id": "FIG-01"},
                                    provider="qlora", client=client)

    def test_qlora_keeps_vision_generation_on_the_original_model(self):
        ref = "SAN-MAN-001:p3:page_03_text"
        quote = "Native text"
        image = {"figure_id": "FIG-02"}
        state = {"question": "What does the photo show?", "route": "multimodal",
                 "evidence": {ref: quote}, "selected_image": image}
        expected = answers.supported_answer("answered", quote, ref, quote)
        with patch.object(answers, "generate_answer", return_value=expected) as generate:
            result = draft_answer(None, "qlora")(state)
        generate.assert_called_once_with(state["question"], state["evidence"], image, provider="ollama")
        self.assertEqual(result["method"], "ollama")

    def test_pdf_cells_and_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            extract_manual(output=output)
            tables = {row["element_id"]: row for row in config.load_json(output / "tables.json")}
            for key, expected in {
                "p02_table_01": "A et B, haute disponibilite conceptuelle",
                "p03_table_01": "Gestion des chemins multiples et basculement selon configuration",
                "p05_table_01": "Consulter FIG-03 et DISC-02",
                "p07_table_01": "INC-104",
                "p09_table_01": "Architecture logique",
            }.items():
                self.assertIn(expected, tables[key]["text"])
                self.assertEqual(tables[key]["page"], int(key[1:3]))
            verify_text(config.QDRANT, output)

    def test_alarms(self):
        self.assertEqual({hit["page"] for hit in retrieval.lookup_code("AL - 02")}, {5})
        self.assertIn(3, {hit["page"] for hit in retrieval.lookup_code("Diagnostic AL-01")})
        self.assertIn(4, {hit["page"] for hit in retrieval.lookup_code("Diagnostic AL-02")})
        tables = config.load_json(config.EXTRACTION / "tables.json")
        table = next(t["text"] for t in tables if t["page"] == 5)
        page = config.load_json(config.EXTRACTION / "texts.json")[4]["text"]
        for passage in (table, page):
            rows = retrieval.alarm_rows(passage)
            self.assertEqual({r["code"] for r in rows}, {f"AL-0{i}" for i in range(5)})
            for row in rows:
                result = answers.alarm_answer(row["code"], {"ref": passage})
                self.assertEqual(result["status"], "answered")
                self.assertFalse(answers.checked_claims(result, {"ref": passage}))
        old = "| - | | | |\n| AL02 | Orange | Disque en pre-alerte | Consulter FIG -03 |"
        for spelling in ("AL02", "al-02", "AL -02", "AL - 02"):
            claim = answers.alarm_answer(spelling, {"ref": old})["claims"][0]
            self.assertTrue(claim["text"].startswith("AL-02"))
            self.assertIn(claim["quote"], old)
        for code in ("AL-99", "AL-2", "AL-"):
            self.assertEqual(answers.alarm_answer(code, {"ref": table})["status"], "unknown_code")
        empty = {"status": "insufficient_evidence", "claims": [], "clarification_question": None}
        result, method = answers.answer_from_evidence("AL02", {"ref": "AL02 | Orange"}, None,
                                                       lambda *args: empty, "groq")
        self.assertEqual(result["status"], "table_error")
        self.assertEqual(method, "groq")

    def test_coverage(self):
        evidence = {"ref": "Le reservoir AQUA-17 contient 27 litres."}
        answer = answers.supported_answer("answered", "The tank capacity is 27 liters.", "ref", evidence["ref"])
        self.assertEqual(answers.checked_claims(answer, evidence), [])
        answer["claims"][0]["text"] = "The tank capacity is 77 liters."
        self.assertTrue(answers.checked_claims(answer, evidence))
        evidence = {"a": "Zoning Visibilité", "b": "LUN masking Accès aux volumes"}
        draft = answers.supported_answer("answered", "Zoning et LUN masking", "a", evidence["a"])
        self.assertTrue(answers.checked_claims(draft, evidence))
        draft["claims"][0]["text"] = "Zoning"
        draft["claims"].append(dict(text="LUN masking", source_id="b", quote=evidence["b"]))
        self.assertFalse(answers.checked_claims(draft, evidence))
        for key, value in (("quote", "Inventé"), ("source_id", "c"), ("text", "RAID 10")):
            claim = dict(draft["claims"][0])
            claim[key] = value
            self.assertTrue(answers.checked_claims({"status":"answered", "claims":[claim]}, evidence))

    def test_documentary_examples(self):
        records = config.load_json(config.EXTRACTION / "texts.json")
        for question, page, excerpt in [
            ("Qu’est-ce que le multipathing ?", 3, "MPIO"),
            ("Explain SAN architecture", 2, "Deux fabrics Fibre Channel"),
            ("Quels contrôleurs ?", 2, "A et B"),
            ("Comment diagnostiquer la perte de chemin ?", 3, "Identifier le serveur"),
        ]:
            source = records[page-1]["text"]
            def retrieve(*args):
                return {"text_hits": [{"text": source, "page": page, "source_id":"ref"}]}
            def generate(*args):
                return answers.supported_answer("answered", excerpt, "ref", excerpt)
            graph = build_graph(retrieve, generate)
            state = graph.invoke({"question": question}, {"configurable":{"thread_id":"test"}})
            self.assertEqual(state["answer"]["status"], "answered")
        for q, value in [("How many pages are in the manual?", "9 pages"),
                         ("Quelle est sa version ?", "1.1"),
                         ("De quel équipement parle ce manuel ?", "SAN-LAB 2000"),
                         ("Quel est le nom du document ?", config.MANUAL.name)]:
            self.assertIn(value, conversation.metadata(q)["message"])

    def test_errors(self):
        for provider in ("ollama", "groq"):
            for error, kind in [("unavailable","provider"), ("rate limit","rate_limit"),
                                ("{","invalid_json"), ("{}","schema")]:
                with patch.object(answers, provider+"_content") as call:
                    if error.startswith("{"):
                        call.return_value = error
                    else:
                        call.side_effect = RuntimeError(error)
                    with self.assertRaises(RuntimeError) as caught:
                        answers.generate_answer("question", {"ref":"text"}, None, provider=provider)
                    self.assertEqual(answers.error_kind(caught.exception), kind)
        def broken(*args):
            raise RuntimeError("Qdrant unavailable")
        for source, status in [(broken,"runtime_error"), (lambda *a: {"text_hits":[]}, "insufficient_evidence")]:
            result = build_graph(source).invoke({"question":"Test"}, {"configurable":{"thread_id":"x"}})
            self.assertEqual(result["answer"]["status"], status)

    def test_single_retry_preserves_schema_and_quotes(self):
        proof = {"ref": "Excerpt from the manual."}
        valid = json.dumps({"status": "answered", "claims": [
            {"source_id": "ref", "quote": proof["ref"], "text": "Excerpt from the manual."}]})
        for failure in (answers.GenerationError("incomplete"), "{", "{}"):
            with patch.object(answers, "groq_content", side_effect=[failure, valid]) as call:
                answer = answers.generate_answer("question", proof, None, provider="groq")
                self.assertEqual(call.call_count, 2)
                self.assertIsNone(answer["clarification_question"])
        with patch.object(answers, "groq_content", return_value=valid.replace('"ref"', '"invented"')) as call:
            with self.assertRaises(answers.GenerationError) as caught:
                answers.generate_answer("question", proof, None, provider="groq")
            self.assertEqual(caught.exception.kind, "citation")
            call.assert_called_once()

    def test_reference_lookup(self):
        for question in ("Que signifie AL-01 ?", "What does AL-02 mean?"):
            self.assertTrue(retrieval.alarm_meaning_lookup(question))
            self.assertTrue(retrieval.lookup_code(question))
        self.assertFalse(retrieval.alarm_meaning_lookup("Que signifie AL-01 et comment diagnostiquer ?"))
        image = retrieval.lookup_figure("images", "Montre-moi le schéma correspondant (AL-01) ?")
        self.assertEqual(image["image_hits"][0]["figure_id"], "FIG-02")

    def test_ollama_excerpt_is_resolved_to_exact_source(self):
        evidence = {"ref": "Zoning règles de visibilité\nLUN masking accès aux volumes"}
        raw = json.dumps({"status": "answered", "claims": [{"excerpt": 1, "text": "Zoning et LUN masking"}]})
        with patch.object(answers, "ollama_content", return_value=raw):
            answer = answers.generate_answer("Compare zoning et LUN masking", evidence, None, provider="ollama")
        self.assertEqual(answer["claims"][0]["source_id"], "ref")
        self.assertEqual(answer["claims"][0]["quote"], "Zoning règles de visibilité LUN masking accès aux volumes")
        with patch.object(answers, "ollama_content", return_value=raw.replace('"excerpt": 1', '"excerpt": 99')):
            with self.assertRaises(answers.GenerationError) as caught:
                answers.generate_answer("Compare zoning et LUN masking", evidence, None, provider="ollama")
        self.assertEqual(caught.exception.kind, "citation")

    def test_numbered_procedure_is_taken_from_a_contiguous_source(self):
        evidence = {"ref": "Introduction\n1. Check the log.\n2. Read the status.\nReference: DOC-01."}
        expected = "1. Check the log. 2. Read the status."
        self.assertEqual(answers.procedure_excerpts(evidence, evidence), {"ref": expected})
        with_gap = {"ref": "1. Check the log.\n2. Read the status."}
        original = {"ref": "1. Check the log.\nAsk the supervisor.\n2. Read the status."}
        self.assertFalse(answers.procedure_excerpts(with_gap, original))
        raw = json.dumps({"status": "answered", "claims": [
            {"excerpt": 1, "text": "Start by reading the status."},
        ]})
        with patch.object(answers, "ollama_content", return_value=raw):
            answer = answers.generate_answer("How should I run DOC-01?", evidence, None, provider="ollama")
        self.assertEqual(answer["claims"][0]["text"], "1. Check the log.\n2. Read the status.")
        self.assertFalse(answers.checked_claims(answer, evidence))
        raw = json.dumps({"status": "insufficient_evidence", "claims": []})
        with patch.object(answers, "ollama_content", return_value=raw):
            unrelated = answers.generate_answer("How should I run DOC-99?", evidence, None, provider="ollama")
        self.assertEqual(unrelated["status"], "insufficient_evidence")


class Dialog(unittest.IsolatedAsyncioTestCase):
    async def test_requested_pdf_figure_page_takes_priority_over_context(self):
        import pymupdf

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "PDF-fixture"
            (folder / "visuals").mkdir(parents=True)
            pdf_path = folder / "original.pdf"
            with pymupdf.open() as pdf:
                for page_number in range(1, 3):
                    page = pdf.new_page()
                    page.insert_text((72, 72), f"Illustration for component {page_number}.")
                    diagram = config.EXTRACTION / "images" / f"p0{page_number + 1}_image_01.png"
                    page.insert_image(pymupdf.Rect(70, 90, 400, 300), filename=str(diagram))
                pdf.save(pdf_path)
            config.save_json(folder / "document.json", {
                "document_id": "PDF-fixture", "document_sha256": config.fingerprint(pdf_path),
                "name": "Fixture.pdf", "size": pdf_path.stat().st_size, "owner": "observer",
            })
            documents.extract(folder)
            document = documents.UploadedDocument(folder, "observer")
            governance = Path(tmp) / "auth"
            password = "temporary-test-only"
            enroll(governance, "observer", password)
            session = sign_in("observer", password, governance=governance)
            await session.set_document(document)
            old = document.source_on_page(2, "images", "", "")["image_hits"][0]
            session.chat.remember("Voir le deuxième composant", {
                "status": "answered", "answer": {"claims": []},
                "diagram": {key: old[key] for key in ("figure_id", "source_id", "page")},
            })

            with patch.object(answers, "generate_answer", side_effect=AssertionError("Unexpected LLM call")):
                shown = await session.request({"question": "Affiche le schéma du composant sur la page 1 du PDF."})
                self.assertEqual(shown["diagram"]["page"], 1)
                self.assertTrue(document.citation(shown["diagram"]["source_id"])["image"])
                followup = await session.request({"question": "Dans quelle page se trouve cette figure ?"})
                self.assertEqual(followup["diagram"]["page"], 1)
                outside = await session.request({"question": "Affiche le schéma de la page 9 du PDF."})
                self.assertEqual(outside["status"], "insufficient_evidence")
                self.assertNotIn("diagram", outside)

    async def test_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            auth = Path(tmp) / "auth"
            password = "local-test-account-only"
            enroll(auth, "observer", password)
            def login():
                return sign_in("observer", password, governance=auth, source=replay_source())
            first, second = login(), login()
            self.assertNotEqual(first.chat.id, second.chat.id)
            ambiguous = await second.request({"question":"Comment diagnostiquer ce problème ?"})
            self.assertEqual(ambiguous["status"], "ambiguous")
            await second.reset()
            question = retrieval.cases()[3]["question"]
            await first.request({"question":question})
            for reply in ("Je ne sais pas", "Je ne vois aucun code.", "Il y a seulement un voyant orange."):
                self.assertEqual((await first.resume(reply))["status"],"needs_clarification")
            self.assertIn("AL-02", (await first.resume("C’est AL02."))["answer"]["claims"][0]["text"])
            await first.switch_provider("groq")
            with patch.object(answers, "groq_content", side_effect=AssertionError("Unexpected rewrite")) as call:
                result = await first.request({"question":"Comment diagnostiquer ce problème ?"})
                self.assertEqual(result["diagnostics"]["query"], "Comment diagnostiquer ce problème (AL-02) ?")
                self.assertEqual(result["diagnostics"]["error"], "retrieval")
                call.assert_not_called()
            self.assertFalse(second.chat.history)
            await first.request({"question":question})
            self.assertEqual((await first.resume("Annuler."))["status"], "cancelled")
            await first.request({"question":question})
            self.assertEqual((await first.resume("How many pages are in the manual?"))["method"], "PDF metadata")
            self.assertLessEqual(len(first.chat.history), 5)
            await first.reset()
            self.assertFalse(first.chat.history)

    async def test_fresh_evidence_after_rewrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            auth = Path(tmp) / "auth"
            password = "temporary-test-only"
            enroll(auth, "observer", password)
            calls = []
            pages = config.load_json(config.EXTRACTION / "texts.json")
            def source(modality, question, hint):
                calls.append(question)
                page = pages[4] if len(calls) == 1 else pages[2]
                return {"text_hits": [{**page, "source_id":config.source_id(page)}]}
            def generate(question, evidence, image):
                self.assertEqual(list(evidence), [config.source_id(pages[2])])
                return answers.supported_answer("answered", "Identifier le serveur et le volume affecte.",
                                                next(iter(evidence)), "Identifier le serveur et le volume affecte.")
            chat = sign_in("observer", password, governance=auth, source=source, generate=generate)
            await chat.request({"question":"AL-01"})
            await chat.switch_provider("groq")
            query = "Comment diagnostiquer ce problème (AL-01) ?"
            with patch.object(answers, "groq_content", side_effect=AssertionError("Unexpected rewrite")):
                answer = await chat.request({"question":"Comment diagnostiquer ce problème ?"})
            self.assertEqual(calls, ["AL-01", query])
            self.assertEqual(answer["diagnostics"]["pages"], [3])
            self.assertEqual(chat.chat.history[-1]["question"], "Comment diagnostiquer ce problème ?")

    def test_rewrite(self):
        history = [{"user":"Quel est le rôle du contrôleur A ?", "assistant":[]}]
        for q in ("Et quelles sont ses fonctions ?", "Montre-moi le schéma correspondant."):
            self.assertTrue(conversation.follow_up(q))
            for query in ("Schéma du contrôleur A", "Schéma du contrôleur B"):
                with patch.object(answers,"ollama_content", return_value=json.dumps({"query":query,"ambiguous":False})):
                    self.assertEqual(conversation.rewrite(q,history,"ollama"),query if query.endswith("A") else None)
        self.assertFalse(conversation.follow_up("Quel est le rôle du contrôleur B ?"))

    def test_failed_turns_do_not_evict_subject(self):
        chat = conversation.Conversation(turns=2)
        chat.remember("Que signifie AL-02 ?", {
            "status": "answered", "answer": {"claims": [{"text": "AL-02"}]}})
        for _ in range(5):
            chat.remember("Une requête en échec", {"status": "runtime_error", "answer": {}})
        self.assertEqual(conversation.resolve_identifier("Comment diagnostiquer ce problème ?", chat.context),
                         "Comment diagnostiquer ce problème (AL-02) ?")
        chat.remember("Que signifie AL-01 ou AL-03 ?", {
            "status": "answered", "answer": {"claims": [{"text": "AL-01, AL-03"}]}})
        self.assertIsNone(conversation.resolve_identifier("Comment diagnostiquer ce problème ?", chat.context))


if __name__ == "__main__":
    unittest.main(verbosity=2)
