"""Run repeatable Dell regressions using a separately prepared PDF index."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from app import answers, config, groq_budget
from app.agent import build_workflow
from app.documents import UploadedDocument


CASES = {
    "summary": "Résume ce manuel en distinguant les caractéristiques techniques, les procédures de maintenance, les diagnostics et les précautions de sécurité.",
    "led_compare": "Mon ordinateur clignote deux fois en orange et trois fois en blanc. Est-ce forcément une panne de RAM ? Compare ce code avec trois clignotements orange et trois blancs.",
    "led_fr": "Que signifie le code LED 2 orange et 3 blancs ?",
    "led_en": "What does amber LED state 2 and white LED state 3 indicate?",
    "ssd": "Je souhaite remplacer le SSD M.2 PCIe. Donne-moi la procédure complète, depuis les précautions avant démontage jusqu'aux vérifications après remontage. Précise le type de vis utilisé.",
    "usb": "Pourquoi le connecteur USB Type-C ne garantit-il pas un débit de 10 Gbps ou une charge de 100 W ?",
    "boot": "Que signifie « No boot device available » et quelles vérifications recommande le manuel ?",
    "screws": "Combien de vis fixent le dissipateur thermique pour les processeurs de 35 W et de 65 W ? Le manuel est-il parfaitement cohérent sur ce point ?",
    "page24": "Quels sont les nombres de vis indiqués dans la note de la page 24 pour les processeurs de 35 W et 65 W ?",
    "memory": "Quelle différence le manuel fait-il entre la capacité générale de la DDR4 et la capacité prise en charge par ce modèle ?",
    "price": "Quel est le prix exact de la carte mère selon ce manuel ?",
    "early_image": "Explique le schéma USB de la page 9.",
    "late_image": "Que montre l’illustration de la carte mère de la page 38 ?",
}


def run(folder, providers, selected, output):
    document = UploadedDocument(folder, config.load_json(folder / "document.json")["owner"])
    graphs = {provider: build_workflow(document.source, provider=provider, document=document).compile()
              for provider in providers}
    for case in selected:
        for provider, graph in graphs.items():
            started = perf_counter()
            with groq_budget.trace_question() as calls:
                state = graph.invoke({"question": CASES[case], "visual_hint": ""})
            answer = state["answer"]
            image = state.get("selected_image") or {}
            row = {
                "case": case, "question": CASES[case], "provider": provider,
                "method": state.get("method"), "error": state.get("error_kind"),
                "pages": state.get("selected_pages"), "retrieval_ms": state.get("retrieval_ms", 0),
                "generation_ms": state.get("generation_ms", 0), "ms": round((perf_counter() - started) * 1000),
                "usage": groq_budget.metrics(calls), "answer": answer,
                "citation_issues": answers.checked_claims(answer, state.get("evidence", {})),
                "diagram": image.get("page"),
            }
            with output.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(case, provider, row["method"], answer["status"], row["pages"], row["ms"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--providers", nargs="+", choices=config.ANSWER_MODELS, default=["groq"])
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--output", type=Path, default=Path("evaluation/dell_regression_results.jsonl"))
    args = parser.parse_args()
    run(args.folder.resolve(), args.providers, args.cases, args.output)
