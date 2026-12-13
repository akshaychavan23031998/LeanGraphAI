# LeanGraphAI

**Less compute. Connected knowledge.**

LeanGraphAI is a local-first, resource-efficient and model-agnostic document intelligence framework. It combines semantic retrieval, explicit knowledge graphs, deterministic source-backed reasoning and optional local language-model inference. The goal is to answer supported questions without paying the cost of generation when a verified answer already exists.

**Status:** Experimental v0.1.1 preparation. Project 14 security remediation is complete; SQLite + NumPy is the supported vector backend. Project 15 adds a local Docker distribution for Linux/amd64. This is not production-ready or a guarantee of answer accuracy. v0.1.0 is public on [PyPI](https://pypi.org/project/leangraph-ai/); v0.1.1 is prepared locally and is not yet published.

## Install the Python framework

Use Python 3.12 in a fresh virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install leangraph-ai==0.1.1
.\.venv\Scripts\leangraph-ai.exe --version
.\.venv\Scripts\leangraph-ai.exe doctor
```

The small Python archive does not include model weights, native dependencies, the original web UI or evaluation fixtures. Installation may require several GB and internet access. The locked Windows configuration is the verified baseline; Linux/macOS and unconstrained dependency resolution are not yet fully verified. For repeatable installs use the [distribution guide](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/project_13_distribution.md).

Before indexing PDFs, explicitly provision the CPU embedding model (network access required for initial provisioning):

```powershell
.\.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu', local_files_only=False, trust_remote_code=False)"
```

Use a new workspace and a local PDF. Save as `demo.py` and run using the virtual environment's Python:

```python
from multiprocessing import freeze_support
from leangraph_ai import LeanGraphAI

if __name__ == "__main__":
    freeze_support()
    with LeanGraphAI("demo_workspace") as sdk:
        sdk.ingest("your.pdf")
        result = sdk.ask("Who is the project owner?", allow_generation=False,
                         save_history=False)
        print(result.answer)
        print(result.citations)
```

Generation is optional and off by default; Ollama and a registered local model are required only for authorized generative requests. History is off by default. Runtime model loading is local-only. The resource guard can reject work if RAM is insufficient. Keep at least 3 GiB available and system utilization below 80%; more headroom is advisable. Do not share workspaces between live processes or expose the local app to the public internet.

**License:** [Apache-2.0](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/LICENSE) for project-owned code; third-party dependencies and models retain their own licenses. See [known limitations](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/project_13_consumer_findings.md), [security reporting](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/SECURITY.md) and [changelog](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/CHANGELOG.md).

## Start here

| I want to… | Read |
|---|---|
| Run the local application | [Quick start and application architecture](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/project_12_application.md) |
| Install or verify the Python distribution | [Distribution guide](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/project_13_distribution.md) |
| Review independent consumer testing | [Consumer findings](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/project_13_consumer_findings.md) |
| Use the Python SDK | [Public SDK guide and example](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/project_13_sdk.md) |
| Use the terminal CLI | [Functional CLI guide](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/project_13_cli.md) |
| Understand the shared runtime | [Project 13 Batch 1](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/project_13_batch1.md) |
| Understand the intelligence pipeline | [Adaptive inference and bounded proofs](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/adaptive_inference.md) |
| Inspect PDFs, chunks, vectors and retrieval | [Indexing Inspector](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/project_12_inspector.md) |
| See measured results and experimental controls | [Project 12 research and evaluation](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/project_12_research.md) |
| Verify the installation and tests | [Verification record](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/project_12_verification.md) |
| Understand the release decision and remaining work | [Project 12 closure](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/project_12_closure.md) |

## Why this architecture?

A conventional generation-dependent pipeline retrieves passages and asks a model to compose an answer. That is useful for language understanding, but it can be unnecessary for a fact whose subject, relation and value are already independently established. LeanGraphAI keeps retrieval, reasoning, generation and validation separate. An answer is published only through a supported evidence path; otherwise the application reports insufficient evidence.

```mermaid
flowchart TD
    PDF[PDF documents] --> IDX[Versioned pages and chunks]
    IDX --> V[MiniLM embeddings and SQLite + NumPy]
    IDX --> G[Source-backed graph]
    IDX --> C[Active source catalog]
    Q[Question] --> R[Adaptive routing]
    V --> R
    G --> R
    C --> R
    R --> P{Verified answer available?}
    P -->|Yes| A[Answer with citations]
    P -->|No| B{Eligible recovery and generation authorized?}
    B -->|Yes| L[Bounded context and local Ollama]
    L --> S{Independent validation}
    S -->|Supported| A
    S -->|Unverified| N[Abstain]
    B -->|No| N
```

This is a conceptual flow, not a claim that every request visits every stage. Explicit modes, conflicts, resource limits and provenance checks constrain the actual paths.

## Implemented capabilities

| Layer | Current capability |
|---|---|
| Documents | PDF ingestion, exact source spans, versioned manifest, replace/delete/rebuild |
| Retrieval | Local embeddings, semantic and hybrid search, exact retrieval cache |
| Graph | Deterministic entity/relationship extraction, resolution, bounded traversal |
| Reasoning | Literal facts, proof-first recovery, bounded relation chains and scoped quantities |
| Models | Optional local Ollama, explicit model registry, opt-in generation, resource guards |
| Application | FastAPI, React/TypeScript, PDF viewer, Assistant, Inspector, graph, playground |
| Automation primitives | Validated tools, bounded deterministic agent orchestration |
| Public Python SDK | Explicit workspace lifecycle, typed document, answer, Inspector, graph, model, tool and agent operations (Batch 2 verified on Windows) |
| Functional CLI | Explicit local workspace, document operations, ask/search, graph, Inspector, models, tools, agents, evaluation, JSON and exit codes (Batch 3 baseline tested on Windows) |
| Evaluation | Reusable benchmarks, local telemetry, source and inference diagnostics |

## Quick start (Windows)

Prerequisites: Python 3.12, uv, Node/npm compatible with the locked frontend, cached local MiniLM embeddings, and installed dependencies. Ollama and a registered local model are needed only for generation-authorized workflows. Initial dependency/model provisioning may require internet access; the normal run is offline with the assets already installed.

```powershell
git clone https://github.com/akshaychavan23031998/LeanGraphAI.git
cd LeanGraphAI
uv sync --locked
Push-Location apps/frontend
npm.cmd ci
Pop-Location
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/Start-LeanGraphAI.ps1
```

Open http://127.0.0.1:8000. If the embedding cache is not populated, provision the configured model locally before indexing; see [embeddings](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/embeddings.md) and [model providers](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/model_providers.md). No automatic LLM pull is performed. The application binds to loopback and is intended for a single trusted local user, not public network exposure.

For an already provisioned checkout, stop the server before the full verification suite:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/Test-Project12.ps1 -RealEngine -Browser
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/Start-LeanGraphAI.ps1 -SkipBuild
```

## Python SDK quick start

The public SDK is local and does not need the web server. Use the same installed, locked dependencies. Run the ready-to-use example from PowerShell with an external, **new or empty** workspace:

```powershell
$demo = Join-Path "E:\AI-Engineering\LeanGraphAI_CONTEXT_TRANSFER" ("SDK_Demo_" + [guid]::NewGuid().ToString('N'))
uv run --locked --offline python examples\36_sdk.py --workspace "$demo"
```

The empty workspace example abstains from document questions and demonstrates local arithmetic tools and a deterministic agent. See the [SDK guide](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/project_13_sdk.md) for indexing real local PDFs, a public-fixture smoke test, the typed API, source integrity, safe error handling and the Windows main-module guard. A workspace cannot be owned simultaneously by the SDK and the web application. Generation and history remain disabled unless explicitly authorized per question. `leangraph-ai` still prints its original banner with no arguments; Batch 3 adds functional subcommands that reuse the SDK.

## Installed Python distribution (Batch 4)

Install a verified local wheel into a separate Python 3.12 environment using exported locked runtime constraints. The wheel does not bundle model weights, frontend or evaluation fixtures. Initial dependency and MiniLM provisioning can require network access; runtime inference is local-only. See the [distribution guide](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/project_13_distribution.md) for wheel/sdist installation, the guarded verifier, Windows spawn requirements and troubleshooting. See the public installation section above; registry availability is verified separately.

## Functional CLI quick start (Batch 3)

With the updated source installed in the existing locked environment, run commands directly in PowerShell (no Python script and no web server required). Use a **fresh external directory**, not the currently open application workspace:

```powershell
$cli = Join-Path "E:\AI-Engineering\LeanGraphAI_CONTEXT_TRANSFER" ("CLI_Demo_" + [guid]::NewGuid().ToString('N'))
uv run --locked --offline leangraph-ai --help
uv run --locked --offline leangraph-ai init --workspace "$cli" --json
uv run --locked --offline leangraph-ai tools calculate multiply 6 7 --workspace "$cli" --json
```

The calculator returns `42`. For real PDF ingestion, question answering, citation verification and a deterministic agent smoke test, use `scripts/Test-Project13CLI.ps1` (with the web application stopped to avoid concurrent heavyweight workers). See the [CLI guide](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/project_13_cli.md) for the full command reference, JSON envelope, exit codes and workspace ownership rules. Each command opens and closes its own SDK session; repeated PDF commands may rebuild the derived index, so the SDK is preferable for long-lived or multi-operation Python workflows. JSON mode returns the SDK's structured data, which may include private source text. `--allow-generation` and `--save-history` are explicit opt-ins.

## Measured Project 12 checkpoint results — 8 December 2026

Implementation: [`90b571c`](https://github.com/akshaychavan23031998/LeanGraphAI/commit/90b571c6b7412e0d4b2ac18c96be7a8118b84da9), tag `checkpoint/phase-12.32-batch-4`.

| Metric | Verified result |
|---|---:|
| Automated tests | 1,717 (1,709 Python + 7 frontend + 1 browser) |
| Horizon factual accuracy | 19/25 (76% strict); 20/25 (80% reviewed) |
| Lantern factual accuracy | 24/34 (70.59%) |
| Combined factual accuracy | 43/59 (72.88% strict); 44/59 (74.58% reviewed) |
| Correct benchmark abstentions | 11/11 |
| Indexed citation audit | 55/55 |
| Requests without LLM generation | 58/70 (82.86%) |
| Model invocations vs Batch 3 | 12 vs 25 (52% fewer) |

All 44 reviewed correct factual answers used zero LLM calls. The combined reported token count nevertheless increased from 4,964 to 5,292. These results use two synthetic development corpora and one small local model, not a fresh generalization test. See the [research report](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/project_12_research.md) for scoring, baselines, limitations and timing trade-offs.

## Improvements delivered in Project 12

| Improvement | Before (Batch 3) | After (Batch 4) |
|---|---:|---:|
| Horizon factual accuracy | 68% | 76% strict / 80% reviewed |
| Lantern factual accuracy | 17.65% | 70.59% |
| Combined strict factual accuracy | 23/59 (38.98%) | 43/59 (72.88%) |
| Lantern multi-hop accuracy | 0/10 | 8/10 |
| Lantern numeric accuracy | 2/8 | 8/8 |
| Expected answer-value presence in offline context replay | 18/34 | 33/34 |
| Combined model calls | 25 | 12 (52% fewer) |
| Automated tests | 1,603 | 1,717 |

These improvements come from independent bounded source proofs, adjacent-sentence context windows, distinct evidence-span retention and more specific inference diagnostics. They do not require a persistent graph migration. All 11 expected abstentions remained correct. The combined reported token count increased by 6.61%, and generation-dependent tail latency worsened; the changes are not a universal speedup.

## Future improvements

| Priority | Improvement | Desired outcome |
|---|---|---|
| P0 | Fresh independent held-out evaluation and reproducible benchmark harness | Establish generalization without tuning on the test set; run against committed checkpoints |
| P0 | Contextual roles, pronouns and indirect ownership | Recover supported facts without inventing entity bindings |
| P1 | Graph extraction and multi-hop coverage | More complete, provenance-backed relationships and bounded paths |
| P1 | Semantic validation and adaptive context budgets | Accept supported equivalent answers; reduce unnecessary model work without weakening citations |
| P1 | CPU performance and scaling | Repeatable latency, peak RAM and corpus-size measurements |
| P1 | SDK and CLI (Project 13) | Complete formal wheel/sdist and three-interface parity verification |
| P1 | Question normalization and paraphrase robustness | Establish equivalent-question coverage without weakening source validation or forcing generation |
| P2 | Packaging, platform support and release hardening (Project 14) | Reproducible installation, security review and distribution |

These are proposed follow-ups, not implemented features or promises of accuracy. See the [prioritized improvement plan](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/project_12_closure.md#prioritized-future-improvements) for acceptance criteria. They do not reopen the agreed experimental Project 12 scope.

## Documentation map

| Topic | Documentation |
|---|---|
| Ingestion | [Documents](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/documents.md), [indexing](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/indexing.md) |
| Search | [Embeddings](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/embeddings.md), [vector store](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/vector_store.md), [semantic search](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/semantic_search.md), [retrieval quality](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/retrieval_quality.md), [caching](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/caching.md) |
| RAG | [RAG](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/rag.md), [integration](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/rag_integration.md), [fact extraction](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/fact_extraction.md), [answer validation](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/answer_validation.md) |
| Graph | [Knowledge graph](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/knowledge_graph.md), [entity extraction](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/entity_extraction.md), [relationship extraction](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/relationship_extraction.md), [entity resolution](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/entity_resolution.md), [persistent graph](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/persistent_graph.md), [graph traversal](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/graph_traversal.md), [hybrid GraphRAG](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/hybrid_graphrag.md) |
| Models and agents | [Providers](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/model_providers.md), [tools](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/tool_calling.md), [agents](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/agent_orchestration.md) |
| Evaluation | [Evaluation and observability](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/evaluation_observability.md), [PDF graph evaluation](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/pdf_graph_evaluation.md), [current research](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/project_12_research.md) |

Earlier component documents and result files describe their original development checkpoints; the current Project 12 documents take precedence for release status and measured application results.

## Roadmap and limitations

Projects 1–11 form the engine foundation. Project 12 integrates and verifies the local application. Project 13 extracts a shared runtime and introduces a reusable SDK and CLI (Batch 4 distribution verification completed); Project 14 focuses on packaging, onboarding and distribution. Contextual role questions, broad paraphrase support, sparse stored graph coverage, CPU generation latency, fresh held-out evaluation, multi-platform support and public deployment hardening remain open. The project does not guarantee correctness on arbitrary PDFs or replace independent review of important answers.

## Docker distribution

The planned v0.1.1 container image is `ghcr.io/akshaychavan23031998/leangraphai:0.1.1` (available after the v0.1.1 release). For local use, bind the host loopback interface and persist application state and model cache:

```powershell
docker run --rm `
  -p 127.0.0.1:8000:8000 `
  -v leangraphai-data:/data `
  -v leangraphai-cache:/cache `
  ghcr.io/akshaychavan23031998/leangraphai:0.1.1
```

The image serves the web application and API and supports `--version` and `--help`. It does not bundle model weights. Optional Ollama generation remains opt-in and may use `LEANGRAPH_OLLAMA_URL=http://host.docker.internal:11434` for a separately managed host service. This is a trusted single-user/local deployment, not a public multi-user service. See [Docker usage](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/docker.md).

## Third-party terms and security

ChromaDB is not a supported runtime dependency. SQLite + NumPy is the supported vector backend. Legacy Chroma persistence is not silently opened or migrated; verified source documents should be reindexed into current storage. The application remains local and single-user and is not a multi-tenant security boundary. Review the security policy before sensitive-data use.

See [third-party notices](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/THIRD_PARTY_NOTICES.md), [model licenses](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/docs/model_licenses.md), and [security policy](https://github.com/akshaychavan23031998/LeanGraphAI/blob/main/SECURITY.md). Model weights are separately provisioned. Qwen 3B variants may have research-license restrictions. Use only trusted local workspaces and model caches.
