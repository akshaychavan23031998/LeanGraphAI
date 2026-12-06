
# LeanGraphAI Model Providers

## Overview

LeanGraphAI separates document retrieval from language
model generation through a provider-independent interface.

Ollama is the initial supported generation runtime.

Users are not restricted to a particular model family.

## Architecture

```mermaid
flowchart TD
    A[LeanGraphAI RAG Engine] --> B[Model Registry]
    B --> C[Base Model Provider]
    C --> D[Ollama Provider]
    D --> E[Local Ollama Server]
    E --> F[Selected Local Model]
    C -. Future .-> G[Other Providers]
```

## Model Registry

The registry supports:

- Registering providers
- Discovering installed models
- Registering application models
- Removing registrations
- Enabling and disabling models
- Assigning model roles
- Priority-based selection
- Custom model names
- Operation without registered generation models

Removing a registration does not delete model weights.

The initial registry is stored in application memory.

## Ollama Integration

| Endpoint | Purpose |
|---|---|
| GET /api/tags | Discover installed models |
| GET /api/ps | Inspect running models |
| POST /api/chat | Generate chat responses |

## Default Generation Configuration

| Setting | Default |
|---|---|
| Runtime | Ollama |
| Endpoint | http://127.0.0.1:11434 |
| Default model | qwen2.5-coder:1.5b |
| Context length | 4096 |
| Maximum output tokens | 256 |
| CPU threads | 2 |
| Temperature | 0 |
| Keep alive | 0 |
| Request timeout | 180 seconds |
| Remote endpoints | Disabled |

## Execution Metrics

The provider records:

- Total request latency
- Model loading duration
- Prompt processing duration
- Token generation duration
- Prompt token count
- Generated token count
- Total token count
- Generation tokens per second

## Privacy

The default provider connects to a loopback endpoint.

HTTP redirects and environment proxies are disabled.

No automatic model downloads are performed.

The local Ollama server and installed models must
also be configured to avoid cloud inference.

## Testing

```bash
uv run --offline pytest tests/test_model_provider.py -v
```

Automated tests mock inference responses.

## Local Integration

```bash
uv run --offline python examples/08_local_llm.py
```

## Known Limitations

- Ollama is the only implemented generation provider.
- Model registration is not persistent yet.
- Model capability verification is not implemented.
- Automatic model quality evaluation is pending.
- Model routing currently uses role and priority.
- Generation is serialized per provider instance.
- Process-wide resource scheduling is pending.
- RAM thresholds are configuration values and are not
  enforced by this initial provider implementation.
- Prompt token budgeting is handled in the upcoming
  context builder.
- Local endpoint validation alone does not guarantee
  that the model runtime never uses external services.
- Streaming generation is not implemented.
- No automatic model downloads or weight deletion.

## Next Phase

Context construction, execution routing, citation
validation and complete multi-document RAG.



## Verified Local Model Integration

Benchmark date: December 6, 2026

### Hardware and Environment

- Intel Core i5-7200U
- 2 physical CPU cores
- 4 logical CPU cores
- 16 GB installed RAM
- Windows 10
- Python 3.12.16
- Ollama 0.40.21
- CPU-only execution
- Available RAM before execution: 7.46 GiB
- Initial system RAM usage: 53%

### Automated Test Results

| Metric | Result |
|---|---:|
| Model provider tests | 30 passed |
| Model provider test duration | 0.72 seconds |
| Complete regression suite | 248 passed |
| Regression duration | 17.14 seconds |
| Failed tests | 0 |

### Verified Runtime Configuration

| Configuration | Value |
|---|---|
| Cloud inference | Disabled |
| Parallel generation requests | 1 |
| Maximum loaded models | 1 |
| CPU inference threads | 2 |
| Context window | 4096 tokens |
| Experiment output budget | 128 tokens |
| Temperature | 0 |
| Keep alive | 0 |

### Installed Models

| Model | Parameters | Quantization | Size |
|---|---:|---|---:|
| qwen2.5-coder:1.5b | 1.5B | Q4_K_M | 0.92 GiB |
| qwen2.5-coder:3b | 3.1B | Q4_K_M | 1.80 GiB |

### Generation Benchmark

Both models received the same question and system
instructions.

| Metric | Qwen 1.5B | Qwen 3B |
|---|---:|---:|
| Total latency | 12350.08 ms | 21428.87 ms |
| Model loading | 7146.56 ms | 12101.04 ms |
| Prompt processing | 828.97 ms | 1493.58 ms |
| Generation time | 4344.54 ms | 7826.74 ms |
| Prompt tokens | 37 | 37 |
| Output tokens | 78 | 76 |
| Total tokens | 115 | 113 |
| Generation speed | 17.95 t/s | 9.71 t/s |
| Finish reason | stop | stop |

The 1.5B output token count was reconstructed from
the total and prompt token counts and confirmed
against the Ollama runtime log.

Generation speed uses output tokens divided by
the API-reported generation duration.

### Inference Memory Buffers

| Component | Qwen 1.5B | Qwen 3B |
|---|---:|---:|
| CPU model buffer | 338.16 MiB | 569.19 MiB |
| CPU repacked weights | 596.53 MiB | 1265.63 MiB |
| KV cache | 112 MiB | 144 MiB |
| Compute buffer | 71.52 MiB | 88.52 MiB |
| Output buffer | 0.58 MiB | 0.58 MiB |
| Total listed buffers | 1118.79 MiB | 2067.92 MiB |

These measurements are reported buffer allocations,
not complete process RSS or peak RAM consumption.

### Preliminary Answer Quality

Question:

What is retrieval-augmented generation?

The 1.5B model incorrectly described RAG as
requiring training on an existing dataset.

The 3B model correctly described retrieving
relevant information and supplying it to a
language generation model.

These results are preliminary observations from
one question, not a comprehensive quality benchmark.

They motivate evidence-grounded generation and
deterministic execution paths.

### Model Lifecycle Verification

- Both installed models discovered successfully.
- Both models registered successfully.
- Model role selection verified through tests.
- Models executed sequentially.
- Enable and disable operations verified.
- Both generation requests completed successfully.
- Model unloading verified using ollama ps.
- No models remained loaded after the experiment.
- No additional model downloads were required.

### Engineering Observations

Model loading accounted for approximately
56 to 58 percent of total request latency.

The keep_alive=0 configuration minimizes idle
model residency but introduces repeated loading
overhead.

Future resource-aware execution may allow
bounded model residency when memory permits.

### Remaining Limitations

- Single-question generation benchmark.
- No grounded document generation yet.
- No comprehensive factual accuracy evaluation.
- No enforced application-level RAM admission control.
- No process-wide generation scheduler.
- No persistent model registry.
- No automatic model capability evaluation.
- No peak process memory measurement.
- Model-specific licenses require review before
  redistribution or commercial deployment.

### Conclusion

The provider-independent model interface and
Ollama integration are operational.

Both local models generated responses successfully
using CPU-only inference.

All 248 regression tests passed.

Checkpoint 7.3.1 is verified.




## Finalized Model Independence Policy

### Local Development Models

LeanGraphAI development and benchmarking use:

- qwen2.5-coder:1.5b
- qwen2.5-coder:3b

Larger models, including the previously tested
27B model, are excluded from local development
due to hardware and inference latency constraints.

### Bring Your Own Model (BYOM)

LeanGraphAI is a model-independent open-source SDK.

Users must have the freedom to:

- Add and register their own supported models.
- Remove default model registrations.
- Enable or disable individual models.
- Configure model roles and priorities.
- Replace default models.
- Configure inference parameters.
- Implement custom model providers.
- Operate without a generative language model.
- Use multiple models when hardware permits.

Default models are recommendations, not mandatory
application dependencies.

LeanGraphAI does not bundle model weights or
automatically download generation models.

### Local Resource Policy

The development environment uses:

- CPU-only inference.
- Two CPU inference threads.
- One concurrent generation request.
- One loaded generative model at a time.
- 4096-token context window.
- Maximum 256 generated tokens.
- Cloud inference disabled.
- Immediate model unloading by default.

### Architectural Principles

1. Retrieval before generation.
2. Deterministic execution when possible.
3. Avoid unnecessary model calls.
4. Evidence-grounded generation when required.
5. User-controlled model selection.
6. Hardware-aware resource management.
7. No mandatory paid API dependency.
8. No silent cloud inference.
9. Model-independent application architecture.

Advanced resource scheduling and multi-model
orchestration remain future implementation milestones.
