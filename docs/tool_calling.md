# Project 9 — Tools and function calling

## Goal

A language model is not a calculator, database or trusted action executor.
Tool calling separates proposing an action from validating and executing a
registered function. A caller can dispatch a tool directly without any LLM.
The same registry may be shown to an optional local model through the existing
BYOM registry. A model proposal never executes automatically.

```mermaid
flowchart TD
    A[Application request] --> B[Explicit JSON tool call]
    A --> C[Optional one-shot BYOM proposal]
    C --> D[Validate proposal / preview only]
    D -->|Explicit caller dispatch| B
    B --> E[Allowlist, schema and budget checks]
    E -->|Rejected| F[ToolError / no handler]
    E -->|Accepted| G[Registered trusted handler]
    G --> H[Bounded JSON result and execution metrics]
    G -->|Failure| I[Redacted error result]
```

## Implemented phases

| Phase | Implementation |
|---|---|
| 9.1 | Tool definitions and bounded primitive parameter schema |
| 9.2 | Registry, schema discovery and explicit allowlists |
| 9.3 | Strict JSON validation, execution and result contracts |
| 9.4 | Arithmetic, indexed document metadata and integrated GraphRAG tools |
| 9.5 | Optional single-call provider-independent JSON proposals |
| 9.6 | Unit/integration tests, examples, overhead benchmark and docs |

This project provides explicit, one-shot tool calling, not autonomous agent
loops. Agent planning, observation feedback, retries, multi-step orchestration
and external tool permissions are Project 10 work.

## Public API: zero LLM calls

```python
from leangraph_ai.tools import create_registry, ToolSession

registry = create_registry()
session = ToolSession(registry, allowed=('calculate',), max_calls=2)
result = session.execute('calculate', {
    'operation': 'multiply', 'left': 17, 'right': 4,
})
assert result.status == 'ok'
assert result.output == {'value': 68}
```

`execute_json` accepts exactly one JSON object with `name` and `arguments`.
`preview_json` checks the same schema and allowlist without calling a handler
or consuming the dispatch budget. Dispatch revalidates the proposal.
Malformed, duplicate-key, nonfinite, unknown-tool and unexpected-argument
inputs are rejected, not coerced. No eval, arbitrary imports, shell execution,
filesystem or network tools are registered. The four supported parameter
kinds are string, integer, number and boolean. An optional parameter can use
a registered Python handler's own default. Nested arrays/objects are not yet
supported as arguments.

## Register your own trusted function

```python
from leangraph_ai.tools import Parameter, ToolRegistry, ToolSpec, ToolSession

registry = ToolRegistry()
registry.register(ToolSpec('double', 'Double an integer.',
                           (Parameter('value', 'integer'),),
                           lambda value: {'value': value * 2}))
session = ToolSession(registry, allowed=('double',))
assert session.execute('double', {'value': 3}).output == {'value': 6}
```

Registration is a trusted developer operation. Tool schemas are not a sandbox
for arbitrary Python callbacks. Only register safe, bounded handlers. No
write/action tools ship here. The allowlist limits which registered handlers
model-generated inputs can invoke; it does not protect against malicious host
Python code or establish a multi-tenant security boundary.

## Connect to Project 8

`create_registry(hybrid_engine)` registers:

| Tool | Arguments | Output |
|---|---|---|
| `calculate` | operation, left, right | arithmetic value |
| `list_documents` | none | active indexed IDs, filenames, versions, chunk counts |
| `ask_documents` | question, optional mode | validated answer/abstention, source citations, evidence, graph paths with original direction, retrieval counters |

`ask_documents` explicitly disables generation. Supply a generation-disabled
HybridEngine for vector routes. Document queries retain the engine's existing
source/version/revision checks and resource limits. The registry never opens
arbitrary paths or fetches external documents. Document output can include
source text; callers must authorize disclosure of the indexed corpus to their
own application. Read-only refers to corpus/business state; the underlying RAG
engine may update its configured retrieval cache. No graph/index mutations.

## Optional BYOM model proposal

```python
from leangraph_ai.tools import propose_call

# models is an existing, caller-configured ModelRegistry.
proposal = propose_call('Multiply 17 by 4.', session, models, enabled=True)
if proposal.status == 'proposed':
    print(session.preview_json(proposal.raw))
    # Only after the caller independently authorizes dispatch:
    result = session.execute_json(proposal.raw)
```

This adapter uses the existing model text-generation contract to ask for
one JSON object, not provider-native `tools`/`tool_calls` transport. It works
with any configured compatible BYOM provider that can return valid JSON.
Malformed output or an unknown tool becomes `invalid`; `null` becomes
`no_tool`. No automatic execution, repair, retry, or model feedback loop.
Proposal records model/provider and generation counters; preview validates
shape/permissions, not whether the selected operation actually matches intent.
The caller must decide that separately. The optional example registers only
an existing local Qwen 1.5B or 3B model, explicitly disables cloud, and never
downloads weights. Other caller-configured providers are not implicitly
restricted to these names; the host controls provider/network trust.

## Resource and safety boundaries

- 64 registered tools; 16 parameters/tool; 32 enum values/parameter.
- Session default four attempted dispatches, maximum 32. Each JSON execution
  attempt consumes budget before parsing, including rejected inputs. Preview
  does not consume dispatch budget. A Python `execute` serialization failure
  may occur before dispatch starts.
- Default input 8 KiB, output 64 KiB; maxima 64 KiB and 1 MiB. Output is checked
  after handler execution/serialization, not a strict process memory limit.
- Numeric input magnitude at most 10^15; finite numbers only. Calculator uses
  Python arithmetic (floating point division), not financial decimal math.
- One session serializes calls, no hidden retry. Handler exceptions are
  redacted. There is no hard timeout/cancellation sandbox for registered
  callbacks; a trusted callback must cooperate with its own resource limits.
- Optional proposal prompt schema limit 4,096 serialized characters, question
  limit 1,024 characters; one generation with context 4,096/output 256 tokens.
  Existing ResourceGuard checks available RAM. Planner concurrency is limited
  within this process, not coordinated with all other RAG/model processes.
- No new dependencies or model downloads. No paid inference needed.

## Run from repository root

```powershell
uv run --offline pytest tests/test_tool_engine.py tests/test_tool_integration.py -q
uv run --offline python examples/31_tool_calling.py
uv run --offline python benchmarks/benchmark_tool_calling.py --rounds 1000
uv run --offline python examples/32_document_tools.py
```

The first example and benchmark need no model or PDFs. The document example
builds isolated temporary stores from the existing six PDFs and verifies
metadata, graph and literal role queries, an abstention, and arithmetic.
Its parent process cleans up CLI-owned temporary directories after worker exit.

Optional real model experiment (only if Ollama is already running and model
installed; no requirement for Project 9 deterministic verification):

```powershell
uv run --offline python examples/31_tool_calling.py --with-llm --model qwen2.5-coder:1.5b
```

This previews only. Append `--execute-proposal` to explicitly dispatch the
validated calculator proposal. Model adherence is not guaranteed, especially
with small models. No model execution is required for the automated tests.

## Remaining limitations

The scope is local, single-process, trusted-code tool calling with primitive
arguments. Native tool-call transport, asynchronous or external action tools,
agent loops, durable audit records, tool-specific timeouts, cancellation,
permission systems and broader held-out evaluations are not delivered here.
No claims of production security, model tool-selection accuracy or universal
GraphRAG accuracy are made. Full regression and real model behavior must be
verified on the user's pinned environment before release.
