# Project 11 — Evaluation and Observability

Implemented against Project 10 commit `61e95a0`. This is an opt-in evaluation and
telemetry layer, not a replacement for the existing RAG engine, tools or agents.
No new installed dependencies or model downloads are required. Default execution
is local and does not start or call a generative model.

## Architecture

```mermaid
flowchart TD
    A[Versioned dataset and PDF SHA256 manifest] --> B[Evaluator]
    B --> C[Vector / graph / hybrid / auto adapter]
    B --> D[Tool / agent adapter]
    B --> E[Explicitly enabled local model adapter]
    C --> F[Prediction and independent evidence provenance check]
    D --> F
    E --> F
    F --> G[Exact-reference scoring and request counters]
    G --> H[Bounded local trace]
    G --> I[SQLite run history]
    I --> J[Regression comparison]
    G --> K[JSON and Markdown reports]
```

### Modules

| Module | Responsibility |
|---|---|
| `evaluation/dataset.py` | Strict versioned JSON schemas, typed expectations, case IDs, corpus SHA256 and page-count verification |
| `evaluation/engine.py` | Sequential evaluation with route interleaving, exact scoring, all-round aggregation, timing and counter completeness |
| `evaluation/adapters.py` | Project 8 HybridEngine, Project 9 tools, Project 10 agents, opt-in BYOM proposals and short-answer generation |
| `evaluation/history.py` | Local transactional SQLite history, retention and run-integrity checks, regression comparison |
| `evaluation/reporting.py` | Atomic per-file JSON, Markdown and regression comparison reports |
| `observability/trace.py` | Opt-in bounded parent/child spans, monotonic latency, process CPU time, RSS samples and numeric counters |

## Datasets and evaluation coverage

See `datasets/project11/README.md` for annotation and corpus details. Three
original-document suites use the user's six Cedar PDFs in `data/uploads`.
Their SHA256 hashes and page counts must match the supplied source PDFs. The
separate Iris corpus is shipped as three newly authored synthetic PDFs. It
uses default entity-extraction rules, without the Cedar entity vocabulary.

| Suite | Cases | Routes | Requests per round |
|---|---:|---|---:|
| `development` | 23 | vector, graph, hybrid, auto | 92 |
| `new_questions` | 12 | vector, graph, hybrid, auto | 48 |
| `transfer` | 13 | vector, graph, hybrid, auto | 52 |
| `tools` | 14 | tool, agent (8 and 6 cases) | 14 |
| All deterministic suites | 62 | | 206 |
| `models` (optional, separate) | 7 | proposal, generation, agent | 7 |

The new Cedar questions are new relative to the 23-question Project 8 suite;
they reuse known documents. Iris tests transfer to new synthetic documents.
Neither establishes independently held-out real-world generalization. The
schema also supports a `held_out` split for user-supplied independent data;
assigning the label alone does not establish independence.

## Evaluation semantics

- Answers are compared with explicit reference strings/scalars. String
  normalization uses Unicode NFKC, case folding, whitespace collapse and
  terminal period removal. Strings are not coerced to numbers. Booleans are
  not integers. Multiple acceptable exact references are supported.
- Answerable document cases require a matching reference and valid citations;
  if relevant pages are annotated, at least one answer citation must match an
  annotated page. This is not a complete multi-hop proof or entailment judge.
- The adapter independently verifies each evidence span against the active
  chunk text, document ID, filename, page, version, content hash and offsets.
  A citation must refer to verified evidence, not just a valid-looking page.
  The CLI also verifies the indexed corpus against the PDF byte manifest.
- A missing answer, wrong answer, missing support, invalid provenance,
  unexpected status, wrong tool, call-budget violation and execution failure
  are separate outcomes. Exceptions and busy results are not abstentions.
- An unanswerable case specifies allowable statuses (usually unresolved or
  unsupported). Conflicts and ambiguous results are accepted only when
  explicitly annotated. A budget/incomplete result is not silently accepted.
- Retrieval cases evaluate unique returned pages in their returned order.
  Precision@k = relevant pages among the first k unique pages / k (including
  empty slots); recall@k = hits / annotated relevant pages; MRR@k = reciprocal
  rank of first annotated relevant page, or zero. Annotated pages are not an
  exhaustive relevance judgment. Fused graph/literal/vector evidence is not
  necessarily similarity-ranked. A source hit is not a correct factual answer.
- Citation validity is valid citation occurrences / returned citation
  occurrences. If no citations exist the metric is null, not 100%.
- Wrong/unsupported answers are a limited reference-based error proxy, not
  general hallucination detection. All rounds are scored; not just round one.
- Tool selection and attempted-call limits are scored independently of final
  arithmetic output. Agent evaluation checks the last observed result and
  retains provenance checks for earlier document steps. It does not prove
  arbitrary intermediate semantic correctness.

## Installation and verification (Windows)

From the repository root, copy this patch into the checkout. The ZIP contains
complete new files and three complete updated existing files: `.gitignore`,
`src/leangraph_ai/evaluation/__init__.py` and `examples/30_hybrid_graphrag.py`.
The evaluation package preserves all four existing public exports (the older
EvaluationRunner, EvaluationCase, EvaluationResult and EvaluationReport). The
example adds optional custom corpus and
vocabulary arguments without changing the default Cedar example. The ignore
file adds only three precise exceptions for public synthetic Iris PDF fixtures;
private uploaded PDFs and runtime stores remain ignored.

```powershell
uv run --offline python -m compileall -q src tests examples benchmarks
uv run --offline pytest tests/test_evaluation_engine.py tests/test_observability.py tests/test_evaluation_integration.py -v
uv run --offline pytest tests/ -q
```

Expected new tests: 83. Expected entire regression inventory: 1220 tests if the
Project 10 checkout has the previously verified 1137 tests.

### Calculator and agent evaluation microbenchmark

```powershell
uv run --offline python benchmarks/benchmark_evaluation.py --rounds 1000
```

This runs 2000 scored requests, 3000 attempted tool calls, no model calls,
and does not load PDFs or models. The benchmark excludes document build,
retrieval and external model initialization. Memory sampling is disabled for
this microbenchmark. It measures evaluator plus real deterministic tool/agent
execution; not just pure arithmetic.

### Production evaluation baseline

Keep Ollama, WSL and Open WebUI stopped. Original PDFs must still be in
`data/uploads`. The Iris fixtures are shipped in the patch.

```powershell
uv run --offline python examples/35_evaluation.py --suite all --rounds 3 --compare-latest |
    Tee-Object -FilePath "$env:USERPROFILE\Downloads\project_11_results.txt"
$LASTEXITCODE
```

This builds temporary stores and executes 618 requests. Each suite is isolated
from the others; caches are disabled and route order rotates across questions
and rounds. Production MiniLM and ChromaDB are used on the normal path. PDF
manifest and active index hash checks reject a mismatched corpus. The existing
project stores are not opened or modified. The Project 8 CLI worker isolation
allows Windows to release ChromaDB handles before temporary cleanup.

Quality misses are expected and must be reported; no 100% accuracy requirement
is imposed on the new/transfer suites. An adapter execution error or unverified
zero-generation invariant produces exit 1 after reports are written. A manifest
or initialization failure aborts with nonzero exit. `--compare-latest` creates
a baseline if no matching prior run exists. Reports are retained even if a
regression is found. A repeat run with an explicit regression gate is:

```powershell
uv run --offline python examples/35_evaluation.py --suite all --rounds 3 --compare-latest --fail-on-regression |
    Tee-Object -FilePath "$env:USERPROFILE\Downloads\project_11_repeat_results.txt"
$LASTEXITCODE
```

Exit 2 means a previously passing case failed (or another configured quality
threshold regressed), not that Python or the database failed. The CLI does not
apply a latency threshold by default. Programmatic `compare_runs` supports a
median ratio threshold. Comparisons require the same dataset fingerprint,
corpus fingerprint, evaluation profile, cutoff, rounds and case/route coverage.
Runtime configuration and hardware must otherwise be kept consistent by the
caller for meaningful latency comparisons. Timing variation alone does not
establish a software regression.

Run a single suite with `--suite development`, `--suite new_questions`,
`--suite transfer` or `--suite tools`. Use `--k 5` (default) and keep the same
cutoff for comparisons. `--output` defaults to `data/evaluation`:

```text
data/evaluation/
  history.sqlite3
  reports/<run_id>.json
  reports/<run_id>.md
  reports/<run_id>_comparison.json  # when an earlier comparable run exists
```

SQLite retains up to 50 runs and 64 MiB of logical report data by default. It
uses transactional inserts, duplicate ID checks, checksums and oldest-first
pruning. Physical SQLite file size may exceed the retained logical size.
Exported reports are separate files and require manual retention/cleanup.
They are written atomically per file, not as a cross-file transaction with SQLite.

## Optional actual Qwen validation

This is not required for the deterministic verification. Use one already
installed local model at a time. Start the existing local Ollama service only
for this experiment. The CLI requires explicit permission and checks model
installation; it does not pull models or use a cloud fallback. The existing
resource guard (3 GiB available, usage below 80%) and provider configuration
are retained. Each run evaluates three validated calculator proposals, three
short-answer generation tasks and one agent proposal/execution task. Only
synthetic public prompt data is sent to the local model. No private PDFs enter
these optional model prompts. Only the calculator can execute model proposals.

```powershell
uv run --offline python examples/35_evaluation.py --suite models --allow-local-model --model qwen2.5-coder:1.5b --rounds 1
uv run --offline python examples/35_evaluation.py --suite models --allow-local-model --model qwen2.5-coder:3b --rounds 1
```

Stop the model service afterwards if it is no longer needed. The two model
profiles are distinct in run history. Wall time and reported token counts are
recorded; provider generation throughput is computed only where timing and
output-token counters are available (the short-answer generation adapter).
Proposal/agent planning APIs do not expose all provider timing fields. The
model suite may produce invalid proposals, wrong answers or abstentions; it
measures those, not an artificial requirement to always pass. Unknown usage
is not silently set to zero. Real model runtime has not been validated here.
This suite is a small standalone generation/proposal/planning check, not an
end-to-end real-model RAG faithfulness benchmark.

## Public evaluation and telemetry APIs

```python
from leangraph_ai.evaluation import Case, Dataset, Evaluator, ToolAdapter
from leangraph_ai.tools import create_registry

case = Case('multiply', 'tool', 'answer',
    '{"name":"calculate","arguments":{"operation":"multiply","left":6,"right":7}}',
    (42,), expected_tool='calculate', max_tool_calls=1)
dataset = Dataset('quick_check', 'development', (), (case,))
report = Evaluator().run(dataset, {'tool': ToolAdapter(create_registry())})
assert report['summary']['tool']['pass_rate'] == 1
```

Outside evaluation, a caller can instrument trusted application code explicitly:

```python
from leangraph_ai.observability import TraceRecorder

trace = TraceRecorder(max_events=1000)
with trace.span('tool') as span:
    # Execute a real operation here and record actual counters.
    span.record({'llm_calls': 0, 'tokens': 0})
telemetry = trace.snapshot()
```

Default tracing includes a run span and request spans, not every nested
internal engine method. It records elapsed milliseconds, process CPU time,
RSS at span entry/exit, typed counters and outcome. The root span indicates
execution completion, not that every case passed. CPU and RSS refer to this
Python process; Ollama and other process memory are excluded. Maximum
boundary-sampled RSS is not a continuously sampled or absolute peak. Counter
aggregates include known sums and unknown request counts. The report omits raw
questions, answers, evidence, prompt/response text, tool arguments and exception
messages. Identifiers and fingerprints are still metadata; this is data
minimization, not anonymization, encryption or a full privacy audit. Use opaque
case IDs and trusted local datasets. No telemetry export is enabled.

## Limits and local validation

- Dataset size: 2 MiB, 1000 cases, 100 PDF manifest entries, 64 annotations per
  list, bounded scalar text and integers. Max 20 rounds and 10000 requests/run.
- Reports and trace events are bounded; one trace event per scored request plus
  run span. Adapters are trusted code; there is no hostile-code sandbox.
- The historical psutil runtime/dev dependency classification remains a Project
  13 packaging item. The existing dev environment already has psutil.
- No graph extraction or query grammar was tuned against Iris or new questions.
  Atomic graph/vector synchronization, broad natural-language/number extraction,
  general entailment, independent held-out evaluation, production internal
  tracing, stress/security testing and full-stack work remain future work.

Local verification used Python with an import-only ChromaDB shim because
production ChromaDB and the pinned tokenizer/models are absent here. The shim
is NOT included in the patch. All 83 new tests and 256 affected tests passed
(the latter includes 163 prior hybrid/tool/agent tests and 10 legacy evaluation
tests). Real calculator/agent
benchmark: 2000 correct requests, 3000 tool calls, zero model calls, 245.482 ms
aggregate evaluator wall time on this sandbox; two 500-pair batches. These are
not laptop performance predictions.

A separate diagnostic used the original uploaded PDFs and Iris PDFs, real PDF
extraction, SQLite graph/index registry, graph traversal, tool/agent logic, and
substitute whitespace tokenizer, lexical hashed embeddings and in-memory vector
store. It ran all four deterministic suites with 206 requests (one round), no
execution errors and no generative calls. The diagnostic profile is marked
`diagnostic_custom_builder`, not production. SQLite history reopen and report
export were exercised. Observed factual answer counts:

| Suite | Vector | Graph | Hybrid | Auto |
|---|---:|---:|---:|---:|
| Cedar development (17 factual) | 4/17 | 11/17 | 17/17 | 17/17 |
| Cedar new questions (8 factual) | 0/8 | 1/8 | 1/8 | 1/8 |
| Iris synthetic transfer (9 factual) | 5/9 | 0/9 | 5/9 | 5/9 |

Auto/hybrid had 4/4, 2/2 and 2/2 correct abstentions on those respective suites.
Auto source hits were 1/2, 1/2 and 2/2. No wrong or unsupported answers were
observed in this diagnostic; many facts were missed. Tool cases 8/8 and agent
cases 6/6 passed. These failures are intentional measurements of the existing
engine and are not repaired by changing annotations. Do not claim the
production Windows scores until the user runs the production suite. Project 10
baseline source, PDFs and benchmark log were provided by the user; the latest
log verifies four agent tasks, zero generative calls and temporary cleanup.
