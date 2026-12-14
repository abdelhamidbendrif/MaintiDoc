"""Vérifier le routage, la clarification et le rejet de fausses citations."""

import argparse
from langgraph.types import Command

from app import answers, config, retrieval
from app.agent import build_graph, live_source, replay_source, run_summary


def evaluate(live, provider=config.DEFAULT_PROVIDER):
    source = live_source if live else replay_source()
    graph = build_graph(source, provider=provider)
    cases = {case["id"]: case for case in retrieval.cases()}
    results = {}
    # La relecture permet aussi de provoquer des erreurs reproductibles.
    case_ids = ("Q1", "Q3", "Q4", "Q5") if live else ("Q3", "Q4", "Q5")
    for case_id in case_ids:
        case = cases[case_id]
        print(f"Running {case_id}...", flush=True)
        thread = {"configurable": {"thread_id": case_id}}
        state = graph.invoke(
            {"question": case["question"], "visual_hint": case.get("visual_query", "")}, thread,
        )
        results[case_id] = run_summary(state)
        if case_id == "Q4" and results[case_id]["awaiting_user"]:
            confirmed = graph.invoke(Command(resume="AL-04"), thread)
            results["Q4_follow_up"] = run_summary(confirmed)

    assert results["Q3"]["answer"]["status"] == "answered", results["Q3"]
    assert results["Q3"]["selected_figure"] == "FIG-02", results["Q3"]
    assert "retrieve_images" in results["Q3"]["trace"], results["Q3"]
    assert results["Q4"]["awaiting_user"], results["Q4"]
    assert retrieval.codes(" ".join(claim["text"] for claim in results["Q4"]["answer"]["claims"])) == {
        "AL-01", "AL-02", "AL-04",
    }, results["Q4"]
    follow_up = results["Q4_follow_up"]
    assert follow_up["answer"]["status"] == "answered" and not follow_up["awaiting_user"], follow_up
    assert follow_up["answer"]["claims"][0]["text"] == "AL-04 — Capacite libre faible", follow_up
    assert "wait_for_code" in follow_up["trace"], follow_up
    assert follow_up["trace"].count("retrieve_text") == 1, follow_up
    assert results["Q5"]["answer"]["status"] == "insufficient_evidence", results["Q5"]
    assert all(not result["citation_issues"] for result in results.values())

    if live:
        generated = results["Q1"]
        assert generated["method"] == provider, generated
        assert generated["answer"]["status"] == "answered", generated
        assert any("A et B" in claim["quote"] for claim in generated["answer"]["claims"]), generated
    else:
        def unverified_answer(question, evidence, image):
            return answers.supported_answer("answered", "Test claim", "invented:id", "Test quote")

        rejecting_graph = build_graph(source, unverified_answer)
        rejected = rejecting_graph.invoke(
            {"question": cases["Q1"]["question"]}, {"configurable": {"thread_id": "bad-citation"}},
        )
        results["citation_rejection"] = run_summary(rejected)
        assert rejected["answer"]["status"] == "citation_rejected" and rejected["citation_issues"]
        assert not rejected["answer"]["claims"]

        empty = graph.invoke({"question": " "}, {"configurable": {"thread_id": "empty"}})
        results["empty_input"] = run_summary(empty)
        assert empty["answer"]["status"] == "invalid_input"

        invalid_thread = {"configurable": {"thread_id": "invalid-code"}}
        pending = graph.invoke({"question": cases["Q4"]["question"]}, invalid_thread)
        assert run_summary(pending)["awaiting_user"]
        invalid = graph.invoke(Command(resume="I cannot read the code"), invalid_thread)
        results["invalid_follow_up"] = run_summary(invalid)
        assert invalid["__interrupt__"][0].value["answer"]["status"] == "needs_clarification"
        resumed = graph.invoke(Command(resume="Je pense que c'est AL - 02."), invalid_thread)
        assert resumed["answer"]["claims"][0]["text"].startswith("AL-02")

        unknown = graph.invoke(
            {"question": "A question absent from the replay"},
            {"configurable": {"thread_id": "unavailable-retrieval"}},
        )
        results["retrieval_error"] = run_summary(unknown)
        assert unknown["answer"]["status"] == "runtime_error"

    report = {"mode": "live" if live else "replay", "results": results}
    if live:
        report.update(answer_provider=provider, answer_model=config.ANSWER_MODELS[provider])
    filename = f"stage3_{provider}_live_report.json" if live else "stage3_replay_report.json"
    path = config.EVALUATION / filename
    config.save_json(path, report)
    for case_id, result in results.items():
        print(f"{case_id}: {result['answer']['status']} | {' -> '.join(result['trace'])}", flush=True)
    print(f"Saved {path.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("replay", "live"))
    parser.add_argument("--provider", choices=config.ANSWER_MODELS, default=config.DEFAULT_PROVIDER)
    args = parser.parse_args()
    evaluate(args.mode == "live", args.provider)
