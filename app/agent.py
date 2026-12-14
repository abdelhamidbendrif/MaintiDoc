"""Run the MaintiDoc documentary workflow and its Stage 3 evaluation."""

import argparse
import json
import re
import subprocess
import sys
from copy import deepcopy
from functools import lru_cache, partial
from time import perf_counter
from app.conversation import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

import httpx
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app import answers, config, retrieval


class AgentState(TypedDict, total=False):
    summary_complete: bool
    retrieval_ms: int
    generation_ms: int
    error_kind: str
    question: str
    visual_hint: str
    route: str
    text_hits: list[dict]
    image_hits: list[dict]
    ocr: dict[str, str]
    evidence: dict[str, str]
    selected_pages: list[int]
    selected_image: dict | None
    answer: dict
    method: str
    citation_issues: list[str]
    error: str
    trace: list[str]


def outcome(status, clarification=None):
    return {"status": status, "claims": [], "clarification_question": clarification}


def graph_step(state, name, **updates):
    return {"trace": [*state.get("trace", []), name], **updates}


def greeting_reply(question, visual_hint=""):
    """Handle a greeting on its own before searching the manual."""
    if visual_hint:
        return None
    cleaned = retrieval.normalize(question).strip(" !?.,…")
    if cleaned in {"hi", "hello", "hey"}:
        return f"Hi! Ask me a question about the {config.EQUIPMENT_LABEL} manual."
    if cleaned in {"bonjour", "salut", "bonsoir"}:
        return f"Bonjour ! Posez-moi une question sur le manuel du {config.EQUIPMENT_LABEL}."
    if cleaned in {"salam", "سلام", "مرحبا", "السلام عليكم"}:
        return f"مرحبا! تقدر تسولني على دليل {config.EQUIPMENT_LABEL}."
    return None


def classify(state):
    """Choisir la branche du graphe selon la question et la présence d’un indice visuel."""
    question = state.get("question", "").strip()
    visual_hint = state.get("visual_hint", "").strip()
    if not question:
        return graph_step(
            state, "classify", route="empty", method="input check",
            answer=outcome("invalid_input", "Enter a question about the manual."),
        )
    greeting = greeting_reply(question, visual_hint)
    if greeting:
        return graph_step(
            state, "classify", route="greeting", method="input check",
            answer={**outcome("greeting"), "message": greeting},
        )
    if not visual_hint and (answer := metadata(question)):
        return graph_step(state, "classify", route="metadata", method="PDF metadata", answer=answer)
    visual_request = re.search(
        r"\b(?:figures?|fig[ -]*\d+|schemas?|diagrams?|illustrations?|images?|photos?)\b|رسم|صورة",
        retrieval.normalize(question),
    )
    return graph_step(
        state, "classify", question=question,
        route="multimodal" if visual_hint or visual_request else "text",
        visual_hint=visual_hint,
    )


def retrieve(source, modality):
    """Wrap the Stage 2 retrievers as graph nodes."""
    def node(state):
        started = perf_counter()
        name = f"retrieve_{modality}"
        try:
            data = source(modality, state["question"], state["visual_hint"])
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError, ImportError) as error:
            if isinstance(error, (answers.GenerationError, subprocess.TimeoutExpired)):
                kind = error.kind if isinstance(error, answers.GenerationError) else "timeout"
            else:
                kind = "qdrant" if "qdrant" in str(error).lower() else "retrieval"
            data = {"error_kind": kind, "error": answers.ERROR_MESSAGES[kind]}
        elapsed = round((perf_counter() - started) * 1000)
        return graph_step(state, name, retrieval_ms=state.get("retrieval_ms", 0) + elapsed, **data)

    return node


def assemble_evidence(state):
    pages, evidence, image = retrieval.build_evidence(
        state["text_hits"], state.get("image_hits", []), state.get("ocr", {}),
    )
    return graph_step(
        state, "assemble_evidence", selected_pages=pages,
        evidence=evidence, selected_image=image,
    )


def classify_upload(state, document):
    from app.document_evidence import explicit_pages

    question = state["question"]
    query = retrieval.normalize(question)
    info = document.info
    english = re.search(r"\b(how|what|which|title|name)\b", query)
    value = None
    pages = explicit_pages(question)
    if pages and any(not 1 <= page <= info["pages"] for page in pages):
        message = (f"The requested PDF page is outside the document ({info['pages']} pages)."
                   if english else f"La page demandée est hors de ce PDF ({info['pages']} pages).")
        return graph_step(state, "classify", route="metadata", method="PDF metadata",
                          answer={**outcome("insufficient_evidence"), "message": message})
    if re.search(r"\bpage\s+(?:imprimee|printed)\s+\d|\bprinted\s+page\s+\d", query):
        message = ("Please give the PDF viewer's page number. Printed numbering can differ."
                   if "printed" in query else "Indiquez le numéro affiché par le lecteur PDF. Le numéro imprimé peut différer.")
        return graph_step(state, "classify", route="metadata", method="PDF metadata",
                          answer={**outcome("insufficient_evidence"), "message": message})
    if re.search(r"how many pages|combien de pages|nombre de pages|page count", query):
        count = f'{info["pages"]} ' + ("page" if info["pages"] == 1 else "pages")
        value = (f'The document “{info["name"]}” contains {count}.' if english
                 else f'Le document « {info["name"]} » contient {count}.')
    elif re.search(r"(nom|name|titre|title).*(document|pdf|fichier)|file ?name", query):
        if re.search(r"\b(titre|title)\b", query) and info.get("title"):
            value = info["title"]
        else:
            value = info["name"]
    if value:
        return graph_step(state, "classify", route="metadata", method="PDF metadata",
                          answer={**outcome("answered"), "message": value})
    if not question:
        return graph_step(state, "classify", route="empty", answer=outcome("invalid_input"))
    if greeting_reply(question, state.get("visual_hint", "")):
        message = "Ask me about the attached PDF." if query.strip(" !?.") in {"hi", "hello", "hey"} else (
            "Posez-moi une question sur le PDF joint.")
        return graph_step(state, "classify", route="greeting", method="input check",
                          answer={**outcome("greeting"), "message": message})
    needs_visual = state.get("visual_hint") or re.search(
        r"\b(figures?|schemas?|diagrams?|illustrations?|images?|photos?)\b|رسم|صورة", query,
    )
    return graph_step(state, "classify", route="multimodal" if needs_visual else "text", visual_hint=state.get("visual_hint", ""))


def assemble_upload(state, document):
    hits = state["text_hits"]
    page_limit = 6 if any(hit.get("cross_reference") for hit in hits) else 4
    pages = list(dict.fromkeys(hit["page"] for hit in hits))[:page_limit]
    image = next((hit for hit in state.get("image_hits", []) if hit["page"] in pages[:2]), None)
    if image is None and state["route"] == "multimodal":
        for page in pages[:2]:
            visual = document.source_on_page(page, "images", state["question"], state["visual_hint"])["image_hits"]
            if visual:
                image = visual[0]
                break
    return graph_step(state, "assemble_evidence", selected_pages=pages, selected_image=image,
                      evidence={hit["source_id"]: hit["text"] for hit in hits if hit["page"] in pages})


def draft_answer(generate, provider, document=None):
    def node(state):
        question = state["question"]
        evidence = state.get("evidence", {})
        if not evidence:
            return graph_step(
                state, "draft_answer", method="empty evidence",
                answer=outcome("insufficient_evidence"),
            )
        started = perf_counter()
        active = config.standard_provider(provider) if state["route"] == "multimodal" else provider
        generator = generate if generate is not None else partial(answers.generate_answer, provider=active)
        try:
            if document is None:
                draft, method = answers.answer_from_evidence(
                    question, evidence, state["selected_image"], generator, active,
                )
            else:
                from app.documents import SUMMARY

                image = state["selected_image"]
                requested = retrieval.identifiers(question)
                if requested and not requested & retrieval.identifiers(" ".join(evidence.values())):
                    draft, method = outcome("insufficient_evidence"), "source coverage"
                else:
                    draft, method = answers.answer_uploaded(question, evidence, image, generator, document, active)
                if draft["status"] == "insufficient_evidence" and not draft["claims"]:
                    english = re.search(r"\b(what|how|which|does|explain|show)\b", question, re.I)
                    draft["message"] = ("The retrieved passages do not answer this question." if english
                                        else "Les passages retrouvés ne répondent pas à cette question.")
                if SUMMARY.search(retrieval.normalize(question)) and draft["claims"]:
                    draft = answers.complete_summary(draft, evidence, question)
                    english = re.search(r"\b(summary|summari[sz]\w*|overview)\b", question, re.I)
                    coverage = ("Document summary" if english else "Synthèse du document") if state.get("summary_complete") else (
                        "Summary of selected passages" if english else "Synthèse des passages sélectionnés")
                    coverage = f"### {coverage}"
                    if not state.get("summary_complete"):
                        pages = ", ".join(map(str, state["selected_pages"]))
                        coverage += f"\n{'PDF pages sampled' if english else 'Pages du PDF consultées'} — {pages}."
                    draft["message"] = "\n".join(filter(None, (coverage, draft.get("message"))))
        except (OSError, RuntimeError, ValueError, httpx.RequestError) as error:
            kind = answers.error_kind(error)
            return graph_step(state, "draft_answer", error_kind=kind, error=answers.ERROR_MESSAGES[kind],
                              generation_ms=round((perf_counter() - started) * 1000), method=active)
        if draft["status"] == "table_error":
            return graph_step(state, "draft_answer", answer=draft, method=method, error_kind="table",
                              generation_ms=round((perf_counter() - started) * 1000))
        return graph_step(state, "draft_answer", answer=draft, method=method,
                          generation_ms=round((perf_counter() - started) * 1000))

    return node


def validate_answer(state):
    """Contrôler le format et les extraits du brouillon avant de publier une réponse ou de reprendre le fil."""
    draft = state["answer"]
    try:
        if not isinstance(draft["claims"], list):
            raise TypeError("The claims field must be a list.")
        if draft["status"] not in {"answered", "needs_clarification", "insufficient_evidence", "partial", "unknown_code", "table_error"}:
            raise ValueError("The answer status is invalid.")
        clarification = draft["clarification_question"]
        if draft["status"] == "needs_clarification" and (
            not isinstance(clarification, str) or not clarification.strip()
        ):
            raise ValueError("The clarification question is missing.")
        for claim in draft["claims"]:
            if any(not isinstance(claim[field], str) or not claim[field].strip()
                   for field in ("text", "source_id", "quote")):
                raise ValueError("A claim has an empty or invalid field.")
        issues = answers.checked_claims(draft, state["evidence"])
    except (KeyError, TypeError, ValueError) as error:
        issues = [f"Invalid answer format: {error}"]
    answer = outcome("citation_rejected") if issues else draft
    return graph_step(state, "validate_answer", answer=answer, citation_issues=issues)


def wait_for_code(state):
    prompt = state["answer"]
    for attempt in range(4):
        reply = str(interrupt({
            "question": prompt["clarification_question"], "answer": prompt,
            "method": state["method"], "route": state["route"],
            "selected_pages": state["selected_pages"], "sources": list(state["evidence"]),
            "retrieval_ms": state.get("retrieval_ms", 0),
        })).strip()
        q = retrieval.normalize(reply)
        if re.fullmatch(r"(annul\w*|cancel|stop|passons a autre chose|autre chose|never mind)[.! ]*", q):
            return graph_step(state, "wait_for_code", route="empty", method="cancel",
                              answer={**outcome("cancelled"), "message": "Demande annulée."})
        code_options = retrieval.codes(reply)
        if len(code_options) == 1:
            break
        if not code_options and re.search(r"^(quel|what|how|combien|explique|montre|qui |comment|pourquoi|bonjour|hello|hi\b)|\?$", q) and not re.search(r"voyant|aucun code|sais pas", q):
            return graph_step(state, "wait_for_code", route="new_topic", question=reply,
                              visual_hint="", answer={}, evidence={}, selected_image=None,
                              selected_pages=[], text_hits=[], image_hits=[], ocr={}, citation_issues=[])
        if re.search(r"\bal\s*[- ]?\d+", q) and not code_options:
            prompt = {**outcome("needs_clarification", "Quel est le code complet ?"),
                      "message": "Code invalide. Indiquez les deux chiffres après AL ou écrivez « Annuler »."}
            continue
        prompt = {**outcome("needs_clarification", "Quel code est affiché ? Vous pouvez aussi changer de sujet ou écrire « Annuler »."),
                  "message": "La couleur seule ne suffit pas. Indiquez un seul code si vous pouvez le lire."}
    else:
        return graph_step(state, "wait_for_code", route="empty", method="clarification",
                          answer={**outcome("insufficient_evidence"),
                                  "message": "La couleur seule ne suffit pas. Envoyez le code quand vous l’aurez."})
    code = next(iter(code_options))
    question = f"Que signifie le code d’alarme {code} sur le {config.EQUIPMENT_LABEL} ?"
    answer = answers.alarm_answer(question, state["evidence"])
    if answer and answer["status"] in {"answered", "unknown_code"}:
        return graph_step(
            state, "wait_for_code", question=question, visual_hint="", route="text",
            selected_image=None, answer=answer, method="structured alarm rows",
        )
    return graph_step(
        state, "wait_for_code",
        question=question,
        visual_hint="", route="text", text_hits=[], image_hits=[], ocr={},
        evidence={}, selected_pages=[], selected_image=None, citation_issues=[],
    )


def finish(state):
    if state.get("error"):
        return graph_step(state, "finish", answer={**outcome("runtime_error"), "message": state["error"]}, method=state.get("method", "runtime error"))
    return graph_step(state, "finish")


def after_text(state):
    if state.get("error"):
        return "finish"
    return "retrieve_images" if state["route"] == "multimodal" else "assemble_evidence"


def after_code(state):
    if state["route"] == "new_topic":
        return "classify"
    if state["route"] == "empty":
        return "finish"
    if state["answer"]["status"] in {"answered", "unknown_code"}:
        return "validate_answer"
    return "retrieve_text"


def build_workflow(source, generate=None, *, provider=config.DEFAULT_PROVIDER, document=None):
    """Build the documentary workflow for standalone use or as a subgraph."""
    if provider not in config.ANSWER_MODELS:
        raise ValueError("Choose a configured answer provider.")

    # Chaque nœud reçoit l’état courant et renvoie les champs à mettre à jour.
    graph = StateGraph(AgentState)
    graph.add_node("classify", classify if document is None else partial(classify_upload, document=document))
    graph.add_node("retrieve_text", retrieve(source, "text"))
    graph.add_node("retrieve_images", retrieve(source, "images"))
    graph.add_node("assemble_evidence", assemble_evidence if document is None else partial(assemble_upload, document=document))
    graph.add_node("draft_answer", draft_answer(generate, provider, document))
    graph.add_node("validate_answer", validate_answer)
    graph.add_node("wait_for_code", wait_for_code)
    graph.add_node("finish", finish)
    graph.add_edge(START, "classify")
    graph.add_conditional_edges(
        "classify", lambda state: "finish" if state["route"] in {"empty", "greeting", "metadata"} else "retrieve_text",
        ["finish", "retrieve_text"],
    )
    graph.add_conditional_edges("retrieve_text", after_text, ["finish", "retrieve_images", "assemble_evidence"])
    graph.add_conditional_edges(
        "retrieve_images", lambda state: "finish" if state.get("error") else "assemble_evidence",
        ["finish", "assemble_evidence"],
    )
    graph.add_edge("assemble_evidence", "draft_answer")
    graph.add_conditional_edges(
        "draft_answer", lambda state: "finish" if state.get("error") else "validate_answer",
        ["finish", "validate_answer"],
    )
    graph.add_conditional_edges(
        "validate_answer",
        lambda state: "wait_for_code" if document is None and state["answer"]["status"] == "needs_clarification" else "finish",
        ["wait_for_code", "finish"],
    )
    graph.add_conditional_edges(
        "wait_for_code", after_code, ["classify", "finish", "validate_answer", "retrieve_text"],
    )
    graph.add_edge("finish", END)
    return graph


def build_graph(source, generate=None, *, provider=config.DEFAULT_PROVIDER):
    """Compile the standalone Stage 3 workflow with a clarification checkpoint."""
    return build_workflow(source, generate, provider=provider).compile(checkpointer=InMemorySaver())


def live_source(modality, question, visual_hint):
    """Prefer exact references and retain only bounded worker results, without caching models."""
    visual = re.search(r"\b(figures?|schemas?|diagrams?|fig(?=[ -]*\d))\b", retrieval.normalize(question))
    explicit_fig = any(ref.startswith("FIG-") for ref in retrieval.identifiers(question))
    if visual and (explicit_fig or not visual_hint) and retrieval.identifiers(question):
        result = retrieval.lookup_figure(modality, question)
        if result:
            return result
    diagnostic = re.search(r"\b(diagnos\w*|procedure)\b", retrieval.normalize(question))
    if modality == "text" and (retrieval.alarm_meaning_lookup(question)
                               or diagnostic and len(retrieval.codes(question)) == 1):
        try:
            hits = retrieval.lookup_code(question)
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            raise RuntimeError("Qdrant lookup failed") from error
        if hits:
            return {"text_hits": hits}
    versioned = [config.QDRANT / "meta.json"]
    for collection, _, _, filename in config.COLLECTIONS.values():
        versioned.extend([config.QDRANT / filename, config.QDRANT / "collection" / collection / "storage.sqlite"])
    for filename in ("texts.json", "tables.json", "images.json"):
        versioned.append(config.EXTRACTION / filename)
    version = (config.fingerprint(config.MANUAL), tuple(
        (stat.st_mtime_ns, stat.st_size) for stat in (file.stat() for file in versioned)))
    return deepcopy(worker_hits(modality, question, visual_hint, version))


@lru_cache(maxsize=24)
def worker_hits(modality, question, visual_hint, version):
    with TemporaryDirectory(prefix="maintidoc-stage3-") as directory:
        path = Path(directory)
        request = path / "request.json"
        result = path / "result.json"
        config.save_json(request, {"question": question, "visual_hint": visual_hint})
        run = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", "-m", "app.agent",
             "worker", modality, str(request), str(result)],
            cwd=config.ROOT, encoding="utf-8", capture_output=True, timeout=300,
        )
        if run.returncode:
            raise RuntimeError((run.stderr or run.stdout).strip())
        return config.load_json(result)


def worker(modality, request_path, result_path):
    request = config.load_json(request_path)
    case = {"id": "request", "question": request["question"]}
    if modality == "text":
        if request["visual_hint"]:
            case["question"] = f"{case['question']} {request['visual_hint']}"
        text = retrieval.compute_text([case])["request"]["ranked"]
        data = {"text_hits": text}
    else:
        case["visual_query"] = request["visual_hint"] or request["question"]
        images, ocr = retrieval.compute_images([case])
        data = {"image_hits": images["request"]["ranked"], "ocr": ocr}
    config.save_json(result_path, data)


def replay_source():
    """Replay actual Stage 2 retrieval artifacts for a quick orchestration check."""
    text = config.load_json(config.EVALUATION / "stage2_text_hits.json")
    images = config.load_json(config.EVALUATION / "stage2_image_hits.json")
    if {text["document_sha256"], images["document_sha256"]} != {config.fingerprint(config.MANUAL)}:
        raise ValueError("Saved Stage 2 results belong to a different manual.")
    cases_by_question = {case["question"]: case for case in retrieval.cases()}

    def source(modality, question, visual_hint):
        if question not in cases_by_question:
            raise ValueError("This question has no saved retrieval run. Use the live workflow.")
        case = cases_by_question[question]
        case_id = case["id"]
        if modality == "text":
            return {"text_hits": text["hits"][case_id]["ranked"]}
        if (visual_hint or question) != case.get("visual_query"):
            raise ValueError("This visual description has no saved retrieval run.")
        return {"image_hits": images["hits"][case_id]["ranked"], "ocr": images["ocr"]}

    return source


def run_summary(state):
    image = state.get("selected_image")
    paused = state.get("__interrupt__", ())
    return {
        "question": state.get("question"),
        "route": state.get("route"),
        "trace": state.get("trace", []),
        "selected_pages": state.get("selected_pages", []),
        "selected_figure": image["figure_id"] if image else None,
        "method": state.get("method"),
        "answer": state.get("answer"),
        "citation_issues": state.get("citation_issues", []),
        "awaiting_user": bool(paused),
        "error": state.get("error"),
        "error_kind": state.get("error_kind"),
        "sources": list(state.get("evidence", {})),
        "retrieval_ms": state.get("retrieval_ms", 0),
        "generation_ms": state.get("generation_ms", 0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    ask = subcommands.add_parser("ask", help="Ask one question about the manual.")
    ask.add_argument("question")
    ask.add_argument("--provider", choices=config.ANSWER_MODELS, default="ollama")
    ask.add_argument("--visual-hint", default="")
    ask.add_argument("--replay", action="store_true", help="Use saved hits for a known evaluation question.")
    internal = subcommands.add_parser("worker", help=argparse.SUPPRESS)
    internal.add_argument("modality", choices=("text", "images"))
    internal.add_argument("request", type=Path)
    internal.add_argument("result", type=Path)
    args = parser.parse_args()
    if args.command == "worker":
        worker(args.modality, args.request, args.result)
    elif args.command == "ask":
        source = replay_source() if args.replay else live_source
        agent = build_graph(source, provider=args.provider)
        request = {"question": args.question, "visual_hint": args.visual_hint}
        summary = run_summary(agent.invoke(request, {"configurable": {"thread_id": "cli"}}))
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        if summary["error"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
