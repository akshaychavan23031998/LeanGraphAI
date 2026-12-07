# Project 10 — AI Agents and Adaptive Orchestration

## Scope

A small, local, model-optional agent over Project 9's existing trusted read-only tool registry. It is not a general autonomous computer-use system. The supported workflow is bounded sequential execution with explicit dependencies, observation, restricted fallback and termination. No existing files, dependencies, or model weights are changed.

## Architecture

```mermaid
flowchart TD
    A[Task or explicit Plan] --> B[Deterministic planner]
    B -->|Unsupported| C{Optional BYOM enabled?}
    C -->|No| X[Abstain]
    C -->|Yes| D[One validated JSON proposal]
    D --> E{Explicit execution permission?}
    E -->|No| P[Preview only]
    B -->|Supported| F[Validate complete plan]
    E -->|Yes| F
    F --> G[Resolve earlier output references]
    G --> H[Allowlisted ToolSession]
    H --> I[Observe and record]
    I -->|Next step| G
    I -->|Eligible explicit fallback| G
    I -->|Complete or blocked| J[Result and trace]
```

## API and deterministic planning

```python
from leangraph_ai.agents import AgentEngine
from leangraph_ai.tools import create_registry

agent = AgentEngine(create_registry(), allowed=('calculate',))
result = agent.run('Multiply 6 by 7 then multiply previous result by 2')
assert result.status == 'completed'
assert result.outputs['step_2']['value'] == 84
```

`deterministic_plan` accepts `add A and B`, `subtract A from B`, `multiply A by B`, `divide A by B`, `list documents`, `how many indexed documents?`, and document questions beginning with who/what/which/when/where/how and ending in a question mark. Explicit ` then ` separates clauses. The metadata response contains a document list; the dependent multiplication command counts that list. It is not a free-form arithmetic parser. All clauses must be recognized before a task is executed.

`Action.create(name, **arguments)` creates a frozen action. `Step(step_id, action, fallback=None)` and `Plan(tuple_of_steps)` create immutable sequential workflows. `OutputRef(step_id, field, count=False)` reads a top-level field of a successful earlier step; `count=True` requires a list and returns its length. No arbitrary code, expression evaluation, nested attribute navigation, or filesystem access is offered. All static arguments, tool names and fallback schemas are validated before dispatch. Dynamic values are validated again immediately before execution.

## Adaptive execution

The document tool inherits existing GraphRAG auto routing (graph, literal role lookup or vector retrieval), citations and generation-disabled behavior. For a trusted caller-supplied plan, a failed arithmetic/custom tool can use an explicitly configured fallback. Document fallback is narrower: a vector-only unsupported/unresolved answer can try graph, auto or hybrid for the identical question. Conflicts, ambiguity, incomplete traversal, document errors and graph/auto abstention terminate instead of guessing. No automatic model-based retries or implicit fallback are performed.

The session keeps per-task observations, outputs, attempted tool count and replanning count. A repeated identical resolved action is blocked even when repetition might be legitimate. Observations preserve original tool JSON (including document citations and paths); successful outputs are decoded copies. No persistent cross-user memory, automatic knowledge writes or external side effects are introduced. A caller can inspect partial outputs but must check final status before treating the task as completed.

## Limits

| Setting | Default |
|---|---:|
| Planned steps | 8 |
| Tool calls | 8 |
| Explicit fallback attempts | 2 |
| Cooperative elapsed milliseconds | 30000 |
| Serialized observation budget | 262144 bytes |
| Per-tool output budget | 65536 bytes |
| Optional model proposal attempts | 1 |
| Reported planning token limit | 4096 |
| Concurrent tasks per engine | 1 |
| Model planning | Off |
| Model proposal execution | Off |

The Project 9 session also enforces an 8192-byte input limit and a caller-provided allowlist. These are cooperative limits, not hard process-level timeouts or exact RAM ceilings. Trusted Python handlers can allocate memory or block before returning; the agent cannot forcibly interrupt them. The trace budget bounds the serialized observation representation, not Python object overhead. Tool failures are redacted by the existing ToolSession. Document counters are aggregated from retained observations only (a discarded oversized observation can omit its counters).

## Optional BYOM planning

For an unsupported deterministic request, a caller may provide an existing ModelRegistry and enable `AgentConfig(allow_model_planning=True)`. The existing `propose_call` function uses its RAM admission check, one generation request with a 4096 context and 256 output-token limit, and validates a single JSON proposal against the allowlist. The result is `approval_required` unless `execute_model_proposals=True` is separately opted in. Proposal validation is structural, not semantic proof that the model chose the user's intended operation. The model receives the task and allowed schemas, not document observations. No automatic multi-step LLM replanning occurs. Reported token limits are checked after generation and before dispatch; they cannot undo tokens already spent. `planning_calls` counts proposal attempts, not guaranteed provider invocations. `planning_usage_known=False` indicates unknown usage after a failure. The application controls provider trust and network policy; the bundled optional example permits only local Ollama and the existing Qwen 1.5B/3B models. No cloud provider is configured by default.

## Verification commands

```powershell
uv run --offline pytest tests/test_agent_engine.py tests/test_agent_integration.py -v
uv run --offline pytest tests/ -q
uv run --offline python examples/33_agent_orchestration.py
uv run --offline python benchmarks/benchmark_agent_orchestration.py --rounds 1000
uv run --offline python examples/34_document_agent.py
```

The document demo uses the existing six-PDF isolated build and worker-process cleanup. It checks a metadata-to-calculator dependency, a multi-question document workflow, a stop on missing evidence and a trusted vector-to-graph fallback. The arithmetic benchmark compares a direct two-call session and a deterministic two-step agent, excluding document/model construction. No model server is needed for these commands.

Optional local proposal preview, only after intentionally starting Ollama:

```powershell
uv run --offline python examples/33_agent_orchestration.py --with-llm --model qwen2.5-coder:1.5b
```

No real Qwen run is claimed by the unit tests. Use explicit execution opt-in only after considering the proposal's semantic correctness.

## Local verification and remaining work

64 targeted agent tests passed in the Linux Python 3.13 sandbox using an import-only ChromaDB shim and mock vector/model components for the integration tests. The shim is not distributed. The arithmetic benchmark verified 2,000 requests (4,000 tool calls), with zero LLM calls. Production Windows Python 3.12, MiniLM and ChromaDB verification remains required. Existing Project 9 baseline: 1,073 passing tests; expected total: 1,137. This milestone is a bounded agent foundation, not a claim of unrestricted autonomous reasoning, general-purpose plan synthesis, durable agent memory, native provider tool calling, hard resource isolation or held-out task accuracy. Those extensions and broader observability remain future work.
