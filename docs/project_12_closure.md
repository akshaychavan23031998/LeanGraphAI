# Project 12 — Experimental application closure

**Engineering checkpoint:** `90b571c6b7412e0d4b2ac18c96be7a8118b84da9` (commit 44, 8 December 2026). Tag: `checkpoint/phase-12.32-batch-4`. This is the implementation checkpoint; this documentation update is a separate change. It does not establish a published v0.1.0 release or public production readiness.

## Scope and acceptance decision

Project 12 integrates the reusable engine into a local single-user full-stack application, including PDF management, source inspection, Assistant, graph, retrieval playground, local model registry, tools, agents, evaluation and observability. The final engineering decision is to close Project 12 at an experimental checkpoint after the documentation is applied and committed, rather than continue tuning the same synthetic benchmarks. No additional major intelligence batch is required within this agreed scope.

| Gate | Decision / evidence |
|---|---|
| Full local test suite and build | Passed: 1,717 tests, zero failures, successful build |
| Real application integration | Passed: one Playwright real-engine flow |
| Existing workspace preservation | Original server restored; normal startup confirmed; final benchmarks used dedicated Lantern workspace |
| Source checkpoint | Commit 44 and annotated tag pushed; clean synchronized main |
| Factual improvement | Horizon 68% → 76% strict / 80% reviewed; Lantern 17.65% → 70.59% |
| Benchmark abstention and citations | 11/11 correct abstentions; 55/55 indexed citations |
| 80% strict target across both datasets | Not achieved; accepted experimental limitation |
| Generalization after Batch 4 | No fresh holdout; unverified |
| Lint / cross-platform / public deployment | Not established by this run |
| Documentation closure | Complete when this documentation is reviewed and committed |

## Engineering decisions

- Keep verified deterministic and graph fast paths. Use the local model only for authorized eligible recovery. This avoids redundant generation; it is not a requirement to remove LLMs entirely.
- Preserve evidence windows and exact source spans instead of simply increasing model size. Larger contexts cost tokens and tail latency.
- Add bounded source-catalog proof recovery without a persistent graph rewrite or migration. This improves selected relationship questions while leaving stored graph coverage limited.
- Preserve strict validation and explicit abstentions. Do not weaken safeguards to obtain higher benchmark scores.
- Treat all current synthetic datasets as development regressions. Retain exact historical scores and label manual review separately.
- Preserve original source data and historical research reports outside Git; do not include runtime storage or private PDFs in documentation commits.

## Prioritized future improvements

The following backlog is proposed for subsequent engineering work. Priority reflects technical risk and evidence gaps, not a fixed schedule. SDK/CLI work can proceed from the frozen experimental checkpoint; quality improvements should be evaluated independently rather than tuned against the final test set.

| Priority | Work item | Current gap | Proposed acceptance evidence |
|---|---|---|---|
| P0 | Independent held-out evaluation | Horizon and Lantern are development sets | Freeze code/config before testing independently authored documents and questions; report strict and reviewed scores, errors, abstentions and citations |
| P0 | Reproducible benchmark harness | Historical Batch 4 runner requires pre-commit Git state | Run against a pinned committed revision with verified corpus/model hashes and explicit cache policy; preserve raw reports and comparator definitions |
| P0 | Contextual entity and role reasoning | Lantern contextual 0/6; indirect ownership misses | Test unambiguous antecedents, competing roles, negation and missing appointments; require complete source support and safe abstention |
| P1 | Persistent graph coverage and bounded multi-hop | Lantern graph has 21 nodes and five edges | Measure relationship precision/recall and path correctness on labeled unseen documents; preserve exact provenance and traversal limits |
| P1 | Numeric and semantic answer validation | Format mismatch in Horizon Q9; prior comparator rejected supported candidates | Test units, scope, equivalent wording, contradictory claims and invalid citations; preserve original strict score separately |
| P1 | Context selection and CPU generation cost | Mean replay prompt 830.1 → 1,908 bytes; higher p95 latency | Compare bounded adaptive context selection with fixed windows on repeated matched runs; retain evidence and report tokens and tail latency |
| P1 | Scale and resource profiling | Small corpora; no peak-memory or energy measurements | Measure indexing, retrieval and generation at increasing corpus sizes, cold/warm cache states and repeatable resource limits |
| P1 | Project 13 SDK and CLI | Application integration is not yet a supported public SDK contract | Typed interfaces, explicit configuration, stable errors, examples, offline integration tests and CLI exit-code tests |
| P2 | Project 14 packaging and deployment hardening | Windows-only final verification; local trusted-user scope | Test supported platforms, clean installs, dependency and license review, security/privacy controls and release reproducibility before public distribution |

Do not weaken provenance checks, generation authorization or resource guards to meet a score. The earlier 80% strict factual target is an aspiration, not an established result on new corpora. No additional Batch 5 is required for this experimental closure.

## Project roadmap

```mermaid
flowchart LR
    F[Projects 1–11: engine foundations] --> A[Project 12: local application]
    A --> C[Verified experimental checkpoint]
    C --> D[Project 13: SDK and CLI]
    D --> E[Project 14: packaging and release]
```

Project 13 should define a supported developer API, CLI contracts, error behavior, examples, and install/use tests without requiring the web frontend. Project 14 should address distribution, onboarding, release documentation, license review and platform support. Fresh held-out quality evaluation, generalized contextual roles, graph coverage, generation validation beyond the supported grammar, peak RAM and repeatable performance measurements remain important follow-ups. Their exact implementation is not part of this documentation change.

## Final operational handoff

Start the normal local application using `scripts/Start-LeanGraphAI.ps1` (or `-SkipBuild` after a successful build). Keep the original workspace and benchmark backups intact. Verify the full suite before any future engine change. See [application](project_12_application.md), [adaptive inference](adaptive_inference.md), [verification](project_12_verification.md) and [research](project_12_research.md) for current contracts and measurement limitations.
