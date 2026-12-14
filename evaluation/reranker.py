"""Adapt the existing text reranker with a small pairwise model on CPU."""

from math import exp

from app.retrieval import text_matcher


FEATURES = ("dense_similarity", "inverse_rank", "concept_overlap", "word_overlap")
ORIGINAL_WEIGHTS = (0.0, 1.0, 1.0, 1.0)


def candidate_features(question, hits):
    matches = text_matcher(question)
    rows = []
    for rank, hit in enumerate(hits, 1):
        alarms, concepts, words = matches(hit["text"])
        rows.append((hit, alarms, (hit["score"], 1 / rank, 0.25 * concepts, 0.04 * words)))
    return rows


def training_pairs(cases, search_results):
    """Prefer an annotated relevant passage to a close but irrelevant candidate."""
    pairs = []
    for case in cases:
        relevance = case["relevance"]
        rows = candidate_features(case["question"], search_results[case["id"]])
        for positive, alarm_count, positive_features in rows:
            if positive["element_id"] not in relevance:
                continue
            negatives = [
                features for hit, alarms, features in rows
                if alarms == alarm_count and hit["element_id"] not in relevance
            ][:3]
            for negative in negatives:
                pairs.append(tuple(p - n for p, n in zip(positive_features, negative, strict=True)))
    return pairs


def fit_weights(pairs, regularization):
    """Adjust the original score weights using pairwise logistic loss."""
    if not pairs:
        raise ValueError("The training split produced no usable ranking pairs.")
    weights = list(ORIGINAL_WEIGHTS)
    for _ in range(250):
        gradient = [0.0] * len(weights)
        for pair in pairs:
            margin = sum(weight * value for weight, value in zip(weights, pair, strict=True))
            error = 1 / (1 + exp(max(-60, min(60, margin))))
            for index, value in enumerate(pair):
                gradient[index] -= error * value
        weights = [
            weight - 0.2 * (change / len(pairs) + regularization * (weight - original))
            for weight, change, original in zip(weights, gradient, ORIGINAL_WEIGHTS, strict=True)
        ]
    return weights


def rerank(question, hits, weights):
    """Apply the fitted weights while preserving the exact alarm priority."""
    def score(row):
        _, alarms, features = row
        return alarms, sum(weight * value for weight, value in zip(weights, features, strict=True))

    rows = candidate_features(question, hits)
    return [hit for hit, _, _ in sorted(rows, key=score, reverse=True)]
