"""Measure retrieval, adapted ranking and answer quality on the fictional SAN."""

import argparse
import hashlib
import json
from collections import Counter
from contextlib import closing
from math import ceil, log2
from statistics import mean, median
from time import perf_counter

from app import config, retrieval
from evaluation.retrieval import evaluate_answers
from app.config import DATA, EVALUATION, EXTRACTION, MANUAL, QDRANT, TEXT_MODEL
from app.config import fingerprint, load_json, save_json
from evaluation.reranker import FEATURES, ORIGINAL_WEIGHTS, fit_weights, rerank, training_pairs


JUDGMENTS = DATA / "stage6_judgments.json"
REVIEWS = DATA / "stage6_answer_reviews.json"
REPORT = EVALUATION / "stage6_report.json"
ANSWER_REPORT = EVALUATION / "stage6_answer_comparison.json"
RANKINGS = ("dense_only", "original", "adapted")


def load_judgments():
    dataset = load_json(JUDGMENTS)
    if dataset["document_sha256"] != fingerprint(MANUAL):
        raise ValueError("These labels belong to a different PDF version.")
    pages = {
        record["element_id"]: record["page"]
        for name in ("texts.json", "tables.json") for record in load_json(EXTRACTION / name)
    }
    allowed = {split: set(value) for split, value in dataset["pages"].items()}
    if sum(map(len, allowed.values())) != len(set.union(*allowed.values())):
        raise ValueError("Evaluation partitions share a page.")
    cases = {split: [] for split in allowed}
    ids = set()
    for case in dataset["cases"]:
        if case["id"] in ids or not case["relevance"] or set(case["relevance"].values()) - {1, 2}:
            raise ValueError("Check the case IDs and relevance grades.")
        ids.add(case["id"])
        labeled_pages = {pages[reference] for reference in case["relevance"]}
        partition, = (split for split, scope in allowed.items() if labeled_pages <= scope)
        cases[partition].append(case)
    if not all(cases.values()):
        raise ValueError("Training, validation and test must each contain cases.")
    return allowed, cases


def collect_candidates(scopes, splits):
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from qdrant_client import QdrantClient

    manifest = retrieval.manifest("text")
    encoder = HuggingFaceEmbedding(model_name=TEXT_MODEL, device="cpu")
    candidates, seconds = {}, {}
    with closing(QdrantClient(path=str(QDRANT))) as client:
        # Les pages de test restent exclues de l’entraînement et de la validation.
        permitted = {
            "train": scopes["train"], "validation": scopes["train"] | scopes["validation"],
            "test": None,
        }
        for split, cases in splits.items():
            pages = permitted[split]
            for case in cases:
                started = perf_counter()
                query = encoder.get_query_embedding(case["question"])
                pool = retrieval.query_hits(client, manifest, query, manifest["vector_count"])
                candidates[case["id"]] = [
                    hit for hit in pool if pages is None or hit["page"] in pages
                ][:10]
                seconds[case["id"]] = perf_counter() - started
            print(f"Collected {len(cases)} {split} queries.", flush=True)
    return candidates, seconds


def ranking_metrics(ranked, relevance):
    """Recall counts all judged sources. nDCG rewards returning grade 2 first."""
    first_five = ranked[:5]
    recall = len(set(first_five) & relevance.keys()) / len(relevance)
    dcg = sum((2 ** relevance.get(item, 0) - 1) / log2(i + 2) for i, item in enumerate(first_five))
    ideal = sorted(relevance.values(), reverse=True)[:5]
    idcg = sum((2 ** grade - 1) / log2(i + 2) for i, grade in enumerate(ideal))
    rank = next((i for i, item in enumerate(ranked[:10], 1) if item in relevance), None)
    return {"recall_at_5": recall, "ndcg_at_5": dcg / idcg, "mrr_at_10": 1 / rank if rank else 0.0}


def averages(rows):
    return {key: mean(row[key] for row in rows) for key in rows[0]}


def compare_rankers(cases, candidates, weights):
    results = []
    for case in cases:
        raw = candidates[case["id"]]
        orderings = {
            "dense_only": raw,
            "original": retrieval.rank_text(case["question"], raw),
            "adapted": rerank(case["question"], raw, weights),
        }
        ranks = {name: [hit["element_id"] for hit in hits] for name, hits in orderings.items()}
        scores = {name: ranking_metrics(ids, case["relevance"]) for name, ids in ranks.items()}
        results.append({
            **case, "rankings": ranks, "metrics": scores,
            "ndcg_change": scores["adapted"]["ndcg_at_5"] - scores["original"]["ndcg_at_5"],
        })
    return {
        "metrics": {name: averages([row["metrics"][name] for row in results]) for name in RANKINGS},
        "cases": results,
    }


def stage2_samples():
    text = load_json(EVALUATION / "stage2_text_hits.json")
    images = load_json(EVALUATION / "stage2_image_hits.json")
    if {text["document_sha256"], images["document_sha256"]} != {fingerprint(MANUAL)}:
        raise ValueError("Run Stage 2 on the current manual before using its saved cases.")
    return retrieval.cases(), text, images


def visual_comparison():
    cases, text, images = stage2_samples()
    rows = []
    for case in cases:
        if not case["expected_figure_ids"]:
            continue
        text_hits = text["hits"][case["id"]]["ranked"]
        image_hits = images["hits"][case["id"]]
        expected = {reference: 2 for reference in case["expected_figure_ids"]}
        text_pages = retrieval.fuse_pages(text_hits, [])
        pages, _, image = retrieval.build_evidence(text_hits, image_hits["ranked"], images["ocr"])
        expected_pages = set(case["expected_pages"])
        rows.append({
            "id": case["id"],
            "raw_figures": ranking_metrics([hit["figure_id"] for hit in image_hits["raw"]], expected),
            "reranked_figures": ranking_metrics([hit["figure_id"] for hit in image_hits["ranked"]], expected),
            "text_page_recall_at_4": len(set(text_pages) & expected_pages) / len(expected_pages),
            "fused_page_recall_at_4": len(set(pages) & expected_pages) / len(expected_pages),
            "selected_expected_figure": bool(image and image["figure_id"] in expected),
        })
    return {
        "cases": rows,
        "text_page_recall_at_4": mean(row["text_page_recall_at_4"] for row in rows),
        "fused_page_recall_at_4": mean(row["fused_page_recall_at_4"] for row in rows),
        "selected_expected_figures": sum(row["selected_expected_figure"] for row in rows),
        "raw_figure_metrics": averages([row["raw_figures"] for row in rows]),
        "reranked_figure_metrics": averages([row["reranked_figures"] for row in rows]),
    }


def prior_checks():
    checks = {}
    for name, filename in (("mcp", "stage4_mcp_report.json"), ("security", "stage5_security_report.json")):
        path = EVALUATION / filename
        if path.is_file():
            results = load_json(path)["checks"]
            checks[name] = {"passed": sum(results.values()), "total": len(results), "source": filename}
    return checks


def run_benchmark():
    """Ajuster les poids sur les exemples annotés et mesurer le classement sur les pages de test."""
    scopes, splits = load_judgments()
    candidates, seconds = collect_candidates(scopes, splits)
    pairs = training_pairs(splits["train"], candidates)

    # À score égal, conserver les poids les plus proches du classement initial.
    best = None
    tuning = []
    for regularization in (1.0, 0.3, 0.1):
        weights = fit_weights(pairs, regularization)
        validation = compare_rankers(splits["validation"], candidates, weights)
        score = validation["metrics"]["adapted"]
        tuning.append({"regularization": regularization, **score})
        key = (score["ndcg_at_5"], score["mrr_at_10"])
        if best is None or key > best[0]:
            best = (key, regularization, weights, validation)
    _, regularization, weights, validation = best
    test = compare_rankers(splits["test"], candidates, weights)
    test_seconds = sorted(seconds[case["id"]] for case in splits["test"])
    report = {
        "document_sha256": fingerprint(MANUAL), "judgments_sha256": fingerprint(JUDGMENTS),
        "text_model": TEXT_MODEL,
        "scope": "Pilot on one fictional manual. Partitions use disjoint labeled pages.",
        "partitions": {
            split: {"pages": sorted(scopes[split]), "cases": len(cases),
                    "languages": dict(Counter(case["language"] for case in cases))}
            for split, cases in splits.items()
        },
        "reranker": {
            "training_pairs": len(pairs), "regularization": regularization, "candidates": tuning,
            "original_weights": dict(zip(FEATURES, ORIGINAL_WEIGHTS, strict=True)),
            "adapted_weights": dict(zip(FEATURES, weights, strict=True)),
        },
        "validation": validation, "test": test, "visual": visual_comparison(),
        "retrieval_seconds": {
            "median": median(test_seconds), "p95": test_seconds[ceil(0.95 * len(test_seconds)) - 1],
            "scope": "Test query encoding and Qdrant search after model load.",
        },
        "saved_regressions": prior_checks(),
    }
    save_json(REPORT, report)
    for name, scores in test["metrics"].items():
        print(name, {key: round(value, 3) for key, value in scores.items()})
    print(f"Saved {REPORT.name}.")


def answer_signature(row):
    content = json.dumps({"id": row["id"], "answer": row["answer"]}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def summarize_answers(report):
    """Apply evidence review only to the exact responses someone reviewed."""
    reviewed = load_json(REVIEWS) if REVIEWS.is_file() else {}
    summary = {}
    for name, rows in report["runs"].items():
        reviews = [reviewed.get(answer_signature(row)) for row in rows]
        if any(
            item and not 0 <= item["supported_claims"] <= len(row["answer"]["claims"])
            for item, row in zip(reviews, rows, strict=True)
        ):
            raise ValueError("A manual review counts more claims than the corresponding response.")
        summary[name] = {
            "cases": len(rows),
            "citation_integrity_passes": sum(not row["citation_issues"] for row in rows),
            "manually_reviewed": sum(item is not None for item in reviews),
            "quality": dict(Counter(item["quality"] for item in reviews if item is not None)),
            "supported_claims": sum(item["supported_claims"] for item in reviews if item is not None),
            "reviewed_claims": sum(
                len(row["answer"]["claims"]) for row, item in zip(rows, reviews, strict=True) if item is not None
            ),
        }
    return summary


def compare_answers(provider):
    benchmark = load_json(REPORT)
    if (benchmark["document_sha256"] != fingerprint(MANUAL)
            or benchmark["judgments_sha256"] != fingerprint(JUDGMENTS)):
        raise ValueError("Run the benchmark before applying weights from a different version.")
    weights = [benchmark["reranker"]["adapted_weights"][name] for name in FEATURES]
    cases, original, images = stage2_samples()
    adapted = {"hits": {}}
    for case in cases:
        entry = original["hits"][case["id"]]
        adapted["hits"][case["id"]] = {"ranked": rerank(case["question"], entry["raw"], weights)}
    results = {
        "document_sha256": benchmark["document_sha256"], "benchmark_sha256": fingerprint(REPORT),
        "answer_provider": provider, "answer_model": config.ANSWER_MODELS[provider],
        "scope": "Stage 2 regression questions and identical six-candidate text pools.",
        "runs": {
            "original": evaluate_answers(cases, original, images, provider),
            "adapted": evaluate_answers(cases, adapted, images, provider),
        },
    }
    save_json(ANSWER_REPORT, results)
    print(json.dumps(summarize_answers(results), indent=2))
    print(f"Saved {ANSWER_REPORT.name}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("benchmark", "answers", "review"))
    parser.add_argument("--provider", choices=config.ANSWER_MODELS, default="ollama")
    args = parser.parse_args()
    if args.phase == "benchmark":
        run_benchmark()
    elif args.phase == "answers":
        compare_answers(args.provider)
    else:
        print(json.dumps(summarize_answers(load_json(ANSWER_REPORT)), indent=2))


if __name__ == "__main__":
    main()
