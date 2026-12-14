# MaintiDoc

**A multimodal document assistant for maintenance manuals, with traceable answers and human-approved tickets.**

Maintenance guides often put a definition, a diagnostic table, and the matching diagram on different pages. MaintiDoc retrieves the relevant material, answers against the active document, and exposes the evidence for review. The academic SAN-LAB demo also lets a technician consult fictional maintenance records and approve a new ticket.

![MaintiDoc discussion screen in live mode](docs/screenshots/accueil.png)

## What it does

- Ask questions about the course SAN manual or a PDF uploaded in the current web session. Open cited passages, pages, and illustrations.
- Extract text, detected tables, and visual previews with PyMuPDF. Embed text with BGE-M3 and images with CLIP, then store and search them in local Qdrant collections.
- Use lexical and semantic ranking, combine text and image evidence, and carry recent conversational context into follow-up questions. Exact alarm codes and page requests can bypass generation.
- Choose Groq or Ollama in the web chat. The experimental QLoRA option uses a local **text-generation** model. The standard vision model handles images.
- Read fictional equipment history and open tickets through MCP. A LangGraph interrupt holds a ticket draft until the authenticated technician approves it.
- Use the optional Telegram bot for documentary questions. Use the optional Docker profile for the web replay demo and MLflow for historical evaluation tracking.

## Architecture

```mermaid
flowchart LR
    UI[Web client] --> API[Starlette / Uvicorn]
    BOT[Telegram bot] --> SESSION[Authenticated session]
    API --> SESSION
    API --> PDF[PyMuPDF upload and extraction]
    PDF --> EMB[BGE-M3 and CLIP]
    EMB --> QD[(Local Qdrant)]
    SESSION --> GRAPH[LangGraph]
    GRAPH --> RAG[Retrieve, rank and select evidence]
    QD --> RAG
    RAG --> LLM[Groq or Ollama]
    LLM --> PROOF[Check excerpts and source IDs]
    PROOF --> SESSION
    GRAPH --> MCP[MCP stdio client and FastMCP server]
    MCP --> DB[(SQLite history and tickets)]
    GRAPH --> REVIEW[Human ticket approval]
    REVIEW --> MCP
```

The SAN index persists locally. Uploaded PDFs use separate temporary indexes and remain scoped to the authenticated session. The browser can resolve sources only through that session. With Groq selected, the question and the relevant evidence, including images when used, can be sent to the remote provider. Ollama keeps generation on the local machine.

![Ticket draft confirmation on the fictional SAN-LAB system](docs/screenshots/validation.png)

The server checks account roles and equipment access. The MCP server also verifies the approved draft and rejects unauthorized or repeated writes. MaintiDoc is a documentary assistant for the demo and never operates SAN equipment.

## Run on Windows

Install Python 3.12 and `uv`. Open PowerShell at the repository root. The course manual and its extracts are supplied separately. Obtain an authorized copy of the **original SAN course PDF** and put it at `data/Manuel_Maintenance_SAN_Projet_Integrateur.pdf`. The SAN evaluation cases are tied to that PDF's SHA-256. Other manuals can be attached in the web chat once the course demo is configured. [Data and licensing notes](docs/DATA_AND_LICENSES.md)

```powershell
uv sync --locked --no-dev
if (-not (Test-Path -LiteralPath '.\.env')) { Copy-Item -LiteralPath '.\.env.example' -Destination '.\.env' }
uv run --locked --no-dev python -m ingestion.extraction
uv run --locked --no-dev python -m ingestion.indexing build
uv run --locked --no-dev python -m app.security enroll technician
uv run --locked --no-dev python -m app.main --port 8002
```

On an already prepared workstation, keep the existing local data and account. Run `uv run --locked --no-dev python -m ingestion.indexing inspect` to confirm the index and start the server with the last command. Open [the local app](http://127.0.0.1:8002), sign in, and select **Direct** for live retrieval and PDF uploads. The first indexing run needs time and downloads the embedding models when absent from the local cache.

| Choice | Configuration |
| --- | --- |
| Groq API | Add `GROQ_API_KEY` to `.env`. `MAINTIDOC_GROQ_TEXT_MODEL` optionally selects the text model. `.env.example` documents the configured budgets and quotas. |
| Ollama local | Start Ollama, then run `ollama pull qwen3-vl:2b-instruct` if `ollama list` does not show the model. |
| MaintiDoc QLoRA | Requires a local `maintidoc-finetuned` model. See the [training and import guide](fine_tuning/README.md). |
| Telegram | Add `TELEGRAM_BOT_TOKEN` and `TELEGRAM_USER_ID` to `.env`. The numeric ID is for the allowed private account. |

### Docker and Telegram

For the replay demo, generate the saved text and image candidates locally first. The container mounts the local `data/` directory and uses a separate volume for accounts and tickets.

```powershell
uv run --locked --no-dev python -m evaluation.retrieval text
uv run --locked --no-dev python -m evaluation.retrieval images
docker compose up --build -d app
docker compose exec app python -m app.security enroll technician
```

Open [the Docker demo](http://127.0.0.1:8000). Some replay questions still use the configured answer provider. The Docker service intentionally uses replay mode. Live indexing and uploads run from the local Windows launch above.

For Telegram, use BotFather for the bot token and set the two Telegram values in `.env`. Create the local read-only `observer` account once, start one bot reader, and send `/start` from the allowed account. The command prompts for the local account password.

```powershell
uv run --locked --no-dev python -m app.security enroll observer
uv run --locked --no-dev python -m app.telegram --provider ollama
```

## Experiments and evaluation

The QLoRA pilot uses `Qwen/Qwen2.5-1.5B-Instruct`, NF4 training on Kaggle, and GGUF Q4_K_M for optional local deployment. The dataset contains 168 training, 36 validation, and 36 test examples, split by document groups. On the 36-case held-out experiment with documentary context, the adapted model produced **100% valid JSON**, **100% schema-valid answers**, **75% correct status**, **93.33% citation integrity**, and **81.25% gold-source coverage**. These pilot results score structured answers and cited evidence. Human review and a controlled comparison before and after GGUF quantization remain incomplete. [Methodology and experiment artifacts](fine_tuning/README.md)

In the SAN ranking experiment, the 15-case test split yielded recall@5 of **0.800** for dense retrieval and **0.867** after the original hybrid reranker. The trained pairwise variant also scored **0.867** on this split. The learned weights are a benchmark experiment. [Recorded metrics](evaluation/results/reranker_summary.json)

After generating SAN replay fixtures, run the offline checks with the supplied manual and index. External model responses and Telegram events are simulated in the web suite. MCP runs locally over stdio.

```powershell
uv run --locked --no-dev python -m tests.stability
uv run --locked --no-dev python -m tests.agent replay
uv run --locked --no-dev python -m tests.security
uv run --locked --no-dev python -m tests.mcp
uv run --locked --no-dev python -m tests.web
```

## Repository map

| Directory | Purpose |
| --- | --- |
| `app/`, `web/` | Application, provider integrations, and browser interface |
| `ingestion/`, `data/` | Extraction and indexing commands, evaluation definitions, and ignored local runtime data |
| `notebooks/` | Eight academic stages, from baseline to deployment |
| `fine_tuning/` | Dataset preparation, training and export notebooks, and pilot results |
| `evaluation/`, `tests/` | Retrieval benchmark, learned reranker, and regression checks |
| `docs/` | Demonstration, screenshots, and data and licensing notes |

For the notebook kernel, install the development group with `uv sync --locked` and select `.venv` in the editor. [Short demo script](docs/DEMO.md)

## Known limitations and future work

- A valid citation shows where a claim came from. Assessing whether the excerpt supports the claim still requires review.
- Uploaded PDFs have size and page limits. Scanned files need a text layer. Image matching within arbitrary uploaded PDFs and table or multi-column extraction can be incomplete.
- The local demo consumes CPU and memory during model loading and indexing. Groq is also subject to account rate limits.
- Further work includes broader evaluation on unseen manuals, finer visual matching, independent human review, and a controlled comparison of the merged model and its GGUF export.

A project-code license is pending maintainer approval. Model, dependency, and source-document terms are recorded separately. [Data and licensing notes](docs/DATA_AND_LICENSES.md)
