"""Exercise the authenticated HTTP API with real retrieval and model calls."""

import argparse
import asyncio
import json
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import httpx

from app.main import create_app
from app.config import ANSWER_MODELS
from app.security import enroll
from app.session import sign_in


QUESTIONS = (
    "Que signifie AL-01 ?",
    "Comment diagnostiquer un chemin Fibre Channel dégradé associé à AL-01 ?",
    "Explique la différence entre le zoning et le LUN masking.",
    "Qu'est-ce que le multipathing et quel est son intérêt ?",
)
CONVERSATION = (QUESTIONS[0], "Comment diagnostiquer ce problème ?", "Montre-moi le schéma correspondant.")
QLORA_CASES = (
    QUESTIONS[1],
    "Explain the difference between zoning and LUN masking.",
    "What exact number of spare fans does the manual specify for SAN-LAB 2000?",
    "Que signifie un voyant orange sur le SAN-LAB 2000 ?",
)


async def run(args):
    with TemporaryDirectory(prefix="maintidoc-live-") as tmp:
        governance = Path(tmp) / "governance.sqlite3"
        database = Path(tmp) / "maintenance.sqlite3"
        password = secrets.token_urlsafe(18)
        enroll(governance, "observer", password)

        def factory(actor, password, **kwargs):
            return sign_in(actor, password, governance=governance, database=database, **kwargs)

        origin = "http://127.0.0.1"
        app = create_app(session_factory=factory)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=origin,
                                     headers={"Origin": origin}) as client:
            async def scenario(name, questions, providers):
                login = await client.post("/api/login", json={"username": "observer", "password": password,
                                                             "mode": "live", "provider": providers[0]})
                login.raise_for_status()
                identity = login.json()["conversation_id"]
                rows = []
                for provider, question in zip(providers, questions, strict=True):
                    (await client.post("/api/model", json={"provider": provider})).raise_for_status()
                    started = perf_counter()
                    response = await client.post("/api/ask", json={"question": question})
                    result = response.json()
                    elapsed = round(perf_counter() - started, 3)
                    assert (await client.get("/api/me")).json()["conversation_id"] == identity
                    sources = {claim["source_id"] for claim in result.get("answer", {}).get("claims", [])}
                    if result.get("diagram"):
                        sources.add(result["diagram"]["source_id"])
                    opens = {ref: (await client.get("/api/citation", params={"ref": ref})).status_code
                             for ref in sorted(sources)}
                    row = dict(scenario=name, provider=provider, question=question, http=response.status_code,
                               seconds=elapsed, opens=opens, result=result)
                    rows.append(row)
                    print(json.dumps(row, ensure_ascii=False), flush=True)
                    if args.output:
                        with args.output.open("a", encoding="utf-8") as log:
                            log.write(json.dumps(row, ensure_ascii=False) + "\n")
                (await client.post("/api/logout", json={})).raise_for_status()
                return rows

            for provider in args.providers:
                if args.diagnosis_only:
                    await scenario(provider + "_diagnosis", QUESTIONS[1:2], (provider,))
                    continue
                if not args.dialog_only:
                    questions = QLORA_CASES if provider == "qlora" or args.documentary_only else QUESTIONS
                    standalone = await scenario(provider + "_standalone", questions, (provider,) * len(questions))
                if not args.documentary_only:
                    await scenario(provider + "_dialog", CONVERSATION, (provider,) * len(CONVERSATION))
                    if len(args.providers) == 2:
                        other = next(candidate for candidate in args.providers if candidate != provider)
                        await scenario(provider + "_switch", CONVERSATION, (provider, other, provider))
                if provider == "qlora" and not args.dialog_only:
                    issues = []
                    for row, statuses in zip(standalone, (
                        {"answered", "partial"}, {"answered", "partial"}, {"insufficient_evidence"}, {"needs_clarification"},
                    ), strict=True):
                        result = row["result"]
                        if row["http"] != 200 or result.get("status") not in statuses:
                            issues.append(f"Unexpected status for {row['question']}")
                        if row["question"] != QLORA_CASES[-1] and result.get("method") != "qlora":
                            issues.append(f"Experimental generation was not used for {row['question']}")
                        if any(status != 200 for status in row["opens"].values()):
                            issues.append(f"Citation could not be opened for {row['question']}")
                    if issues:
                        raise SystemExit("\n".join(issues))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--providers", nargs="+", choices=ANSWER_MODELS, default=("groq", "ollama"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dialog-only", action="store_true")
    mode.add_argument("--diagnosis-only", action="store_true")
    mode.add_argument("--documentary-only", action="store_true",
                      help="Run the French, English, insufficient and ambiguous cases without dialogue runs.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if len(args.providers) != len(set(args.providers)):
        parser.error("List each provider once.")
    asyncio.run(run(args))
