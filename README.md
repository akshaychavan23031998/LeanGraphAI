
# LeanGraphAI

**Less compute. Connected knowledge.**

LeanGraphAI is a local-first, resource-efficient and
model-agnostic document intelligence framework.

## Vision

Make intelligent document processing accessible to
developers and users without requiring expensive
hardware or paid LLM APIs.

## Planned Features

- Local embedding generation
- Semantic and hybrid search
- Multi-document RAG
- Knowledge graphs and GraphRAG
- Cross-document relationship discovery
- Automatic model routing
- Bring Your Own Model (BYOM)
- Intelligent caching
- Zero-LLM execution
- Hardware-aware resource management
- AI agents and tool execution
- Evaluation and observability
- Python SDK, CLI and web application

## Development Status

LeanGraphAI is currently under active development.

Target initial release: v0.1.0

## Development Principles

- Local-first
- Privacy-focused
- CPU-friendly
- Model-agnostic
- Modular and extensible
- Evidence-based answers
- Resource-efficient execution

## Repository

https://github.com/akshaychavan23031998/LeanGraphAI

## Local web application (Project 12)

A reference single-user application integrates the existing engine through
FastAPI and a React + TypeScript frontend. With the locked foundation installed,
run `scripts/Start-LeanGraphAI.ps1` from PowerShell and open
`http://127.0.0.1:8000`. Use `scripts/Test-Project12.ps1 -RealEngine -Browser`
to verify the application on the target machine. See
[Project 12 application architecture, setup, API and limitations](docs/project_12_application.md).
The app is experimental, local-only and not a public deployment.

### Indexing Inspector (Project 12.25–12.30)

The local application includes PDF/chunk and stored-vector inspection, graph projection,
actual answer retrieval and bounded ephemeral rejection diagnostics. See
[Inspector architecture, API contracts and comparative benchmark](docs/project_12_inspector.md)
for verification commands and limitations. The benchmark uses the actual app profile and
requires the cached local embedding model; no Ollama generation is required.
