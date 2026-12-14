"""Reconstituer les candidats de démonstration et mesurer les réponses."""

import argparse
from functools import partial
from time import perf_counter

from app.answers import answer_from_evidence, checked_claims, generate_answer
from app.config import ANSWER_MODELS, DEFAULT_PROVIDER, EVALUATION, MANUAL, fingerprint, load_json, save_json
from app.retrieval import build_evidence, cases, compute_images, compute_text


def metrics(phase, field, expected_field, examples, top_k):
    rows = []
    for case in examples:
        if case["id"] not in phase:
            continue
        entry = phase[case["id"]]
        row = {"id": case["id"]}
        for ranking in ("raw", "ranked"):
            ids = [hit[field] for hit in entry[ranking][:top_k]]
            first = next((rank for rank, item in enumerate(ids, 1) if item in case[expected_field]), None)
            row[ranking] = {"ids": ids, "first_rank": first}
        rows.append(row)
    summary = {}
    for ranking in ("raw", "ranked"):
        ranks = [row[ranking]["first_rank"] for row in rows]
        summary[ranking] = {
            f"hit_at_{top_k}": sum(rank is not None for rank in ranks) / len(ranks),
            f"mrr_at_{top_k}": sum(1 / rank for rank in ranks if rank) / len(ranks),
        }
    return {"cases": rows, "metrics": summary}


def evaluate_answers(examples, text, images, provider=DEFAULT_PROVIDER):
    """Appliquer la stratégie de réponse de l’application aux candidats de chaque question de test."""
    results = []
    for case in examples:
        case_id = case["id"]
        pages, evidence, image = build_evidence(
            text["hits"][case_id]["ranked"],
            images["hits"].get(case_id, {}).get("ranked", []),
            images["ocr"],
        )
        started = perf_counter()
        answer, method = answer_from_evidence(
            case["question"], evidence, image, partial(generate_answer, provider=provider), provider,
        )
        issues = checked_claims(answer, evidence)
        results.append({
            "id": case_id, "question": case["question"], "method": method,
            "selected_pages": pages, "selected_figure": image["figure_id"] if image else None,
            "expected_answer": case["expected_answer"], "answer": answer, "citation_issues": issues,
            "seconds": round(perf_counter() - started, 4),
        })
        print(case_id, answer, issues, flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("text", "images", "evaluate"))
    parser.add_argument("--provider", choices=ANSWER_MODELS, default=DEFAULT_PROVIDER)
    args = parser.parse_args()
    phase = args.phase
    examples = cases()
    source = fingerprint(MANUAL)
    text_path = EVALUATION / "stage2_text_hits.json"
    image_path = EVALUATION / "stage2_image_hits.json"
    if phase == "text":
        save_json(text_path, {"document_sha256": source, "hits": compute_text(examples)})
    elif phase == "images":
        hits, ocr = compute_images(examples)
        save_json(image_path, {"document_sha256": source, "hits": hits, "ocr": ocr})
    else:
        text, images = load_json(text_path), load_json(image_path)
        if {text["document_sha256"], images["document_sha256"]} != {source}:
            raise ValueError("The retrieval runs belong to a different manual.")
        report = {
            "document_sha256": source, "cases": examples,
            "answer_provider": args.provider, "answer_model": ANSWER_MODELS[args.provider],
            "text": metrics(text["hits"], "element_id", "expected_text_ids", examples, 5),
            "images": metrics(images["hits"], "figure_id", "expected_figure_ids", examples, 3),
            "ocr_engine": "Windows OCR (fr-FR)", "ocr": images["ocr"],
            "answers": evaluate_answers(examples, text, images, args.provider),
        }
        filename = f"stage2_{args.provider}_report.json"
        save_json(EVALUATION / filename, report)
        print(f"Saved {filename}", flush=True)


if __name__ == "__main__":
    main()
