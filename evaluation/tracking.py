"""Send the Stage 6 benchmark aggregates to a local MLflow tracking server."""

import argparse
from time import time

import httpx

from app.config import fingerprint, load_json
from evaluation.benchmark import ANSWER_REPORT, REPORT, summarize_answers


def publish(client, report, answer_summary):
    experiment = client.get("experiments/get-by-name", params={"experiment_name": "MaintiDoc SAN"})
    if experiment.status_code == 404:
        created = client.post("experiments/create", json={"name": "MaintiDoc SAN"})
        experiment_id = created.raise_for_status().json()["experiment_id"]
    else:
        experiment_id = experiment.raise_for_status().json()["experiment"]["experiment_id"]
    timestamp = int(time() * 1000)
    runs = {}
    for name, retrieval_scores in report["test"]["metrics"].items():
        recorded = client.post("runs/create", json={
            "experiment_id": experiment_id, "start_time": timestamp, "run_name": f"stage6-{name}",
        })
        run_id = recorded.raise_for_status().json()["run"]["info"]["run_id"]
        scores = {**retrieval_scores, "test_cases": report["partitions"]["test"]["cases"]}
        if name in answer_summary:
            for metric in ("citation_integrity_passes", "manually_reviewed", "supported_claims", "reviewed_claims"):
                scores[metric] = answer_summary[name][metric]
        params = {
            "reranker": name, "text_model": report["text_model"],
            "document_sha256": report["document_sha256"], "judgments_sha256": report["judgments_sha256"],
        }
        data = {
            "run_id": run_id,
            "metrics": [
                {"key": key, "value": value, "timestamp": timestamp, "step": 0}
                for key, value in scores.items()
            ],
            "params": [{"key": key, "value": value} for key, value in params.items()],
        }
        try:
            client.post("runs/log-batch", json=data).raise_for_status()
        except httpx.HTTPError:
            client.post("runs/update", json={"run_id": run_id, "status": "FAILED"})
            raise
        client.post("runs/update", json={
            "run_id": run_id, "status": "FINISHED", "end_time": int(time() * 1000),
        }).raise_for_status()
        runs[name] = run_id
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()
    benchmark = load_json(REPORT)
    summary = {}
    if ANSWER_REPORT.is_file():
        comparison = load_json(ANSWER_REPORT)
        if comparison["benchmark_sha256"] == fingerprint(REPORT):
            summary = summarize_answers(comparison)
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{args.port}/api/2.0/mlflow/", timeout=10,
                          trust_env=False) as client:
            runs = publish(client, benchmark, summary)
    except httpx.HTTPError:
        raise SystemExit("Could not log metrics. Check the local MLflow tracking service.") from None
    for label, run_id in runs.items():
        print(label, run_id)


if __name__ == "__main__":
    main()
