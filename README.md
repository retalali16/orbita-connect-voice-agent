<div align="center">

# Orbita Connect

**A real-time AI voice agent for telecom customer support, in Egyptian Arabic and English.**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-async-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Azure](https://img.shields.io/badge/Azure-ACS%20%C2%B7%20Speech%20%C2%B7%20OpenAI%20%C2%B7%20AI%20Search-0078D4?logo=microsoftazure&logoColor=white)](https://azure.microsoft.com/)
[![Tests](https://img.shields.io/badge/tests-229%20passed-brightgreen)](docs/verification-report.md)
[![Ruff](https://img.shields.io/badge/lint-ruff-D7FF64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![Mypy](https://img.shields.io/badge/types-mypy%20strict-2A6DB2)](https://mypy-lang.org/)

[**Live demo**](https://callctr-staging-orch-gbg3.azurewebsites.net/call) ·
[Architecture](docs/architecture.md) ·
[Pipeline](docs/pipeline.md) ·
[Research references](docs/research-references.md) ·
[Verification report](docs/verification-report.md)

</div>

---

## Overview

Orbita Connect answers support calls for a fictional telecom operator. A caller opens the web call page, speaks in Egyptian Arabic, English or a mix of both, and talks to an agent that can:

- verify the caller's identity against customer records,
- answer policy questions from a knowledge base, citing only what it retrieved,
- look up, open and resolve support tickets, and book callbacks,
- hand the call over to a human when it can't help.

The agent can be interrupted mid-sentence, handles short acknowledgements such as "آه" or "تمام" without stopping, and starts its first audible reply about half a second after the caller stops speaking (simulated services, see [Performance](#performance)).

> The hosted demo is a browser-based WebCall. It is not a public phone (PSTN) number.

## Key features

| | Feature | Details |
|---|---|---|
| 🎙️ | **Real-time voice** | Streaming STT → LLM → TTS over a bidirectional ACS media WebSocket, 20 ms PCM frames |
| 🗣️ | **Egyptian Arabic and English** | `ar-EG` speech, code-switching, Arabic-Indic digits and spoken-number parsing |
| ✋ | **Barge-in** | Interruptions stop playback within about 300 ms; backchannels ("آه", "mm-hmm") don't cut the agent off |
| ⏱️ | **Adaptive end-of-turn** | Silence thresholds from 300 ms to 1400 ms, chosen from what the caller just said |
| ⚡ | **Speculative generation** | The LLM and TTS start before the turn is confirmed; audio is held and released only on confirmation |
| 📚 | **Hybrid RAG** | BM25 + vector search fused with RRF, semantic reranking and a confidence gate |
| 🛡️ | **Grounded output** | Every spoken policy claim is checked against retrieved evidence before TTS |
| 🧰 | **Tool calling** | Identity, KB search, ticket match/create/resolve, callback, and human handoff tools |
| 🔐 | **Privacy by design** | PII redacted before Redis, SQL, Blob, logs or the LLM; AES-GCM vault; HMAC-signed callbacks |
| ☁️ | **Event-driven post-call** | Event Grid → Service Bus → Azure Functions for summaries, tickets and memory |

## Architecture

```mermaid
flowchart LR
    subgraph Caller
        A[Browser WebCall]
    end

    subgraph Azure Communication Services
        B[Call Automation]
    end

    subgraph Orchestrator["Orchestrator · FastAPI"]
        D[Media WebSocket] --> E[VAD + Endpointing]
        D --> F[Azure Speech STT]
        F --> E
        E --> G[Conversation Manager]
        G --> H[Azure OpenAI<br/>streaming + tools]
        H --> I[Sentence Chunker]
        I --> J[Output Validator<br/>+ Grounding Guard]
        J --> K[Azure Speech TTS]
        K --> L[Playback Controller]
    end

    subgraph Data
        M[(Redis<br/>session state)]
        N[(Azure SQL<br/>customers · tickets)]
        O[(Azure AI Search<br/>hybrid KB)]
        P[(Blob Storage<br/>transcripts)]
    end

    subgraph PostCall["Post-call"]
        Q[Event Grid] --> R[Service Bus] --> S[Azure Functions]
    end

    A <--> B
    B -- IncomingCall via Event Grid --> G
    B <--> D
    L --> D
    G <--> M
    H --> N
    H --> O
    G --> P
    G --> Q
```

### What happens on one turn

1. **Audio in.** ACS streams 20 ms PCM16 frames. They go to Azure Speech and to a local VAD in parallel, so STT never waits on endpointing.
2. **End of turn.** Endpointing combines VAD silence with the partial transcript. A yes/no answer ends after 300 ms of silence; a sentence ending in "و" or "because" waits 1400 ms.
3. **Speculation.** After 250 ms of stable silence the LLM and TTS start, with the audio held back. If the turn is confirmed with the same text, the audio plays immediately. If the caller keeps talking, the speculation is discarded.
4. **Retrieval.** Policy questions trigger `search_kb` *before* the LLM call: hybrid BM25 + vector search, semantic reranking, a confidence gate and source checks.
5. **Generation.** Tokens are cut into sentences, checked by the grounding guard (numbers, policy IDs and claims must appear in the evidence), then synthesised and paced to real time.
6. **Interruption.** On barge-in the current generation is invalidated synchronously, queued audio is flushed, `StopAudio` is sent to ACS, and the chat history is rewritten to what the caller actually heard.

Details: [docs/architecture.md](docs/architecture.md) · [docs/pipeline.md](docs/pipeline.md)

## Tech stack

| Layer | Technology |
|---|---|
| Runtime | Python 3.12, FastAPI, Uvicorn, asyncio |
| Telephony and media | Azure Communication Services (Call Automation, bidirectional media streaming) |
| Speech | Azure AI Speech (STT and TTS), optional ElevenLabs TTS |
| LLM | Azure OpenAI (GPT-4.1-mini, streaming, function calling) |
| Embeddings | Azure OpenAI `text-embedding-3-large` (3072 dimensions) |
| Retrieval | Azure AI Search: BM25 (`ar.microsoft` / `en.microsoft` analyzers), HNSW vectors, RRF, semantic ranker |
| State and data | Redis, Azure SQL (SQLAlchemy + Alembic), Azure Blob Storage |
| Events | Event Grid, Service Bus, Azure Functions |
| Infrastructure | Docker, Azure Container Registry, Azure App Service, Bicep |
| Observability | OpenTelemetry → Application Insights, p50/p95/p99 SLO metrics |
| Quality | pytest, Ruff, mypy (strict), pip-audit |

## Results

### Retrieval quality (live Azure AI Search)

Run of 2026-11-07 on 75 scored questions from a labelled set of 78. The set covers Egyptian Arabic, MSA, English, mixed-language, cross-language, numeric, orthographic-variant and out-of-domain questions ([dataset](data/seed/evaluation/)).

| Retrieval mode | Recall@5 | MRR | nDCG@5 | Failures |
|---|---:|---:|---:|---:|
| BM25 only | 0.818 | 0.791 | 0.758 | 9 |
| Vector only | 0.954 | **0.941** | **0.912** | 1 |
| Hybrid (BM25 + vector, RRF) | 0.936 | 0.930 | 0.892 | 2 |
| **Hybrid + semantic reranker** | **0.962** | 0.918 | 0.899 | **1** |

The semantic reranker also makes the confidence gate work. With it, the gate opened on **100%** of answerable questions and **0%** of out-of-domain questions. Without it, hybrid search was "confident" on every out-of-domain question too. This is why the production path uses hybrid + semantic.

Raw results are in [`data/seed/evaluation/results/latest_azure.json`](data/seed/evaluation/results/latest_azure.json). The knowledge base is synthetic, so these numbers describe this dataset, not a production deployment.

### Performance

From an isolated benchmark: 12 concurrent calls, 48 turns, 12 barge-ins, the real pipeline, and **simulated** Azure service latencies.

| Metric | p50 | p95 |
|---|---:|---:|
| First audible response after end of turn | 514 ms | 787 ms |
| Barge-in (speech onset → `StopAudio`) | 300 ms | 303 ms |
| Local playback cancellation | 0.5 ms | 2.9 ms |
| VAD speech onset | 40 ms | 40 ms |

Speculative generation reduced the first audible response from 702 ms to 514 ms (p50). Live latency is exported under the same metric names to Application Insights and `GET /admin/metrics`.

### Verification

| Check | Result |
|---|---|
| Unit, integration and E2E tests | **229 passed**, 0 failed |
| Performance tests (isolated) | 2 passed |
| Ruff lint and format | Clean |
| mypy `--strict` | No issues |
| Alembic migrations | Passed |
| pip-audit | No known vulnerabilities |
| Docker build (Linux image) | Passed |

Full report, including what has **not** yet been verified against live Azure: [docs/verification-report.md](docs/verification-report.md).

## Getting started

### Prerequisites

- Python 3.12+
- Docker (for Redis and Azurite in local development and integration tests)
- An Azure subscription with Speech, Azure OpenAI and AI Search resources
  (Communication Services is only needed for real calls)

### 1. Set up

```bash
git clone https://github.com/retalali16/orbita-connect-voice-agent.git
cd orbita-connect-voice-agent
./scripts/setup.sh          # venv, dependencies, Redis + Azurite, DB migrations, env check
```

Or step by step:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env        # then fill in your own values
docker compose up -d redis azurite
alembic upgrade head
python -m scripts.validate_environment
```

### 2. Seed the data

```bash
python -m scripts.seed_historical_tickets           # synthetic customers, calls and tickets → SQL
curl -X POST http://localhost:8000/admin/kb/files -H "X-Admin-Key: $SECURITY_ADMIN_API_KEY" \
  -F file=@data/seed/policies/synthetic_policy_kb.pdf \
  -F document_id=synthetic-policy-kb -F language=en -F version=2.0.0   # policy PDF → AI Search
curl -X POST http://localhost:8000/admin/kb/files -H "X-Admin-Key: $SECURITY_ADMIN_API_KEY" \
  -F file=@data/seed/policies/synthetic_policy_summary_ar.txt \
  -F document_id=synthetic-policy-kb-ar -F language=ar -F version=2.0.0  # Arabic summary
python -m scripts.upload_seed_to_blob               # optional: archive the seed datasets in Blob Storage
```

Uploading to Blob Storage doesn't index anything. Documents become searchable only through the ingestion API.

### 3. Run

```bash
./scripts/run.sh                                    # API on http://localhost:8000
python -m scripts.voice_console                     # talk to the agent from your microphone, no ACS needed
```

Real phone or WebCall traffic requires a public URL (for example a dev tunnel) set in `ACS_CALLBACK_BASE_URL` and `ACS_WEBSOCKET_BASE_URL`.

### 4. Test

```bash
./scripts/test.sh                                   # lint, types, unit + integration + e2e, perf, audit
pytest tests/unit                                   # fast unit tests only
pytest -m performance -s tests/performance          # latency benchmarks, run on their own
python -m scripts.evaluate_retrieval --backend azure  # live retrieval evaluation
```

## Configuration

All configuration comes from environment variables, validated at startup by [`app/core/config.py`](app/core/config.py). Start from [`.env.example`](.env.example) (full stack) or [`.env.local.example`](.env.local.example) (local console). The full reference is in [docs/environment.md](docs/environment.md).

> **Never commit `.env`**, keys, connection strings or signing secrets. In Azure, every service that supports it uses Managed Identity, and secrets are read from Key Vault.

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/call` | Browser WebCall demo |
| `POST` | `/api/events/incoming-call` | Event Grid incoming-call webhook |
| `POST` | `/api/callbacks/{call_id}` | ACS mid-call events (HMAC token + ACS JWT) |
| `WS` | `/ws/media/{call_id}` | Bidirectional media stream |
| `GET` | `/health/live`, `/health/ready` | Liveness and readiness probes |
| `GET` | `/admin/metrics`, `/admin/sessions` | SLO metrics and live sessions (`X-Admin-Key`) |
| `POST` | `/admin/kb/documents`, `/admin/kb/files` | Knowledge-base ingestion |

Full reference: [docs/api.md](docs/api.md)

## Deployment

The app ships as one Docker image to Azure App Service or Container Apps through Azure Container Registry. Infrastructure is defined in [`infra/bicep/main.bicep`](infra/bicep/main.bicep), and post-call processing runs in [Azure Functions](functions/).

```bash
docker build -t orbita-connect .
az acr login -n <registry> && docker tag orbita-connect <registry>.azurecr.io/orbita-connect:latest
docker push <registry>.azurecr.io/orbita-connect:latest
```

Step-by-step guide: [docs/deployment.md](docs/deployment.md) · Troubleshooting: [docs/troubleshooting.md](docs/troubleshooting.md)

## Project structure

```text
app/
├── api/            FastAPI routes: webhooks, ACS callbacks, WebCall, admin, health
├── audio/          VAD, adaptive endpointing, audio processing
├── speech/         Azure Speech STT/TTS, ElevenLabs TTS
├── orchestrator/   Call engine, conversation manager, turns, interruptions, state machine
├── llm/            Streaming client, prompts, context, sentence chunker, grounding guard
├── retrieval/      Document extraction, chunking, embeddings, indexing, hybrid retriever
├── tools/          Identity, KB search, tickets, callback, handoff (LLM function tools)
├── intelligence/   Intent, language, sentiment, escalation, spoken-number parsing
├── telephony/      ACS Call Automation, media handler, call transfer
├── cache/          Redis client and session store
├── database/       SQLAlchemy models, repositories, Alembic migrations
├── events/         Event Grid and Service Bus publishers/handlers
├── storage/        Blob Storage client
├── workers/        Post-call processing and analytics
└── core/           Config, security, PII crypto, resilience, telemetry, logging
data/seed/          Synthetic policies, historical tickets, retrieval evaluation set
docs/               Architecture, pipeline, API, deployment, verification, research references
functions/          Azure Functions (post-call processor)
infra/bicep/        Infrastructure as code
scripts/            Setup, run, test, seeding, evaluation, voice console
tests/              unit · integration · e2e · performance
tools/webcall/      WebCall browser client build
```

## Research background

The design draws on recent work in spoken dialogue, Arabic NLP and retrieval-augmented generation. The full annotated list, 23 papers mapped to the modules that use them, is in **[docs/research-references.md](docs/research-references.md)**. Highlights:

| Area | Key papers |
|---|---|
| End-of-turn and speculation | Speculative End-Turn Detector ([ACL 2026](https://arxiv.org/abs/2503.23439)) · Endpoint Anticipation ([2026](https://arxiv.org/abs/2606.13450)) |
| Barge-in and backchannels | Turn-taking & Backchannel Prediction ([ICASSP 2024](https://arxiv.org/abs/2401.14717)) · Full-Duplex-Bench ([ASRU 2025](https://arxiv.org/abs/2503.04721)) |
| Egyptian Arabic speech | ArzEn-LLM ([2024](https://arxiv.org/abs/2406.18120)) · Open Universal Arabic ASR Leaderboard ([Interspeech 2025](https://arxiv.org/abs/2412.13788)) |
| Hybrid retrieval | Fusion Functions for Hybrid Retrieval ([TOIS 2024](https://arxiv.org/abs/2210.11934)) · Blended RAG ([2024](https://arxiv.org/abs/2404.07220)) |
| Arabic RAG | Optimizing RAG Pipelines for Arabic ([2025](https://arxiv.org/abs/2506.06339)) · Exploring RAG in Arabic ([2024](https://arxiv.org/abs/2408.07425)) |
| Grounding and safety | Hallucination Survey ([TOIS 2025](https://arxiv.org/abs/2311.05232)) · Spotlighting ([2024](https://arxiv.org/abs/2403.14720)) |
| Support agents | τ-bench ([ICLR 2025](https://arxiv.org/abs/2406.12045)) · τ²-Bench, telecom domain ([ICML 2026](https://arxiv.org/abs/2506.07982)) |

## Limitations

- WebCall is browser-based. PSTN calling and human transfer depend on per-environment ACS configuration.
- The latency figures above use simulated service latency and must be re-measured against live Azure.
- Grounding checks figures and policy IDs. Claims without figures pass when confident evidence exists, because there is no entailment model on the live path.
- Scanned PDFs need OCR before ingestion.
- Real-world line noise may need further VAD and endpointing tuning.
- The ticket dataset contains synthetic test customers. Review it before publishing the data elsewhere.

## Team

| Name | GitHub | Role |
|---|---|---|
| Retal Ashraf Ali | [@retalali16](https://github.com/retalali16) | Maintainer |

<a href="https://github.com/retalali16/orbita-connect-voice-agent/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=retalali16/orbita-connect-voice-agent" alt="Contributors" />
</a>

## Disclaimer

Orbita Connect is built around a fictional telecom operator and synthetic data. It is a demonstration and research project, not a production telecom service. All customer records in this repository are synthetic.
