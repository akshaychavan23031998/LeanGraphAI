# Project 13 — Independent consumer acceptance evidence (commit 48)

## Evidence boundary

This is a record of developer-supplied Windows terminal logs, browser outputs and fixture tests on December 9, 2026. It documents the existing `c6831f87b5e5b2b7f15a5935ab468778ad3cd974` baseline, not the new Batch 4 regression results. It is not a controlled benchmark, broad held-out evaluation, security audit or production certification.

- Akshay: Windows, Intel i5-7200U, 15.87 GiB RAM. Built the original wheel and sdist and installed the wheel outside the checkout with locked runtime constraints. Offline dependency installation initially failed because onnxruntime was not cached; online installation succeeded with 104 packages and `uv pip check` passed.
- Nitin: separate Windows 11 consumer laptop, Intel i5-11400H (6 cores/12 logical processors), 15.73 GiB RAM, RTX 3050 Laptop GPU (4 GiB VRAM), Python 3.12.16, uv 0.13.13, CPU-only torch 2.15.0, Ollama 0.40.21. The exact wheel was installed outside a source checkout in a fresh non-editable virtual environment with 104 packages. Package imports resolved to installed `site-packages`.

Baseline distribution hashes (not hashes of the new Batch 4 build):

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `leangraph_ai-0.1.0-py3-none-any.whl` | 249853 | `f1ca68ff5cfea12603312120668a99f7f3c78f6309cf859257a72f31d1f39074` |
| `leangraph_ai-0.1.0.tar.gz` | 201286 | `55af28441b39d7bbc1b21c0a61501828504daa900ca9eb59acc5f1f6238f86a2` |

The consumer ZIP contained the wheel, exported runtime constraints, the SDK demo, three public Iris PDFs and SHA256SUMS. No engine source checkout, models, environment or private database was included. The independently constructed Studio adapter used the public SDK and separate local workspace; its source is not part of this patch or wheel.

## Observations

| Capability | Observed result |
|---|---|
| Empty workspace | Unresolved with zero LLM calls/tokens; calculator 42, deterministic agent 84; empty saved history |
| Model cache | First local-only load failed on Laptop 2; explicit MiniLM provisioning succeeded, then local-only encode returned shape `(1, 384)` |
| Iris ingestion | 3 PDFs, 6 pages/chunks, revision 1 |
| Factual question | “Who is the project owner?” → Nora Hale, literal route, zero LLM calls/tokens; `iris_system.pdf`, page 1, chars 127–158 |
| Diagnostic retrieval | 6 candidates, 2 returned; correct source ranked second (similarity ~0.2829 vs ~0.3575) |
| Graph | 8 nodes, 4 edges, 27 evidence records, 6 chunks |
| Source integrity | CLI/SDK hash verified; two Studio downloads matched original source hash `417bbba55e9bff1596f16810bc639fe3979ace05a48013bbff1545452c5eef6f` |
| Resource guard | SDK initially rejected ingestion under high memory pressure; guard reported 80.4% usage and 3.075 GiB available. Retry passed with 75.7% usage and 3.828 GiB available at preflight, without adjusting thresholds. |
| Direct local LLM | Llama3.2:3b Q4_K_M answered 42 via Ollama; reported 100% GPU placement, 2,048 context, ~2,297 MiB VRAM snapshot, unloaded afterward. |
| Optional generation | Direct factual question still used zero LLM calls with Llama registered and generation authorized. Contextual questions invoked local generation but were rejected by validation. |
| Studio | Browser ingestion, question answering, retrieval, graph inspection, verified source download, optional generation and safe unresolved results exercised. |
| Atlas ingestion | Additional one-page synthetic PDF indexed; revision 2, four documents, seven chunks, 13 nodes, four edges, 38 evidence records. |
| Restart | New server PID; revision 2, four documents, one registered model, unchanged graph; Arjun Mehta, Nora Hale and storage-owner conflict retained; saved history `[]`. |

The original 20 consumer-testing milestones were executed (not every answer-quality target passed). The pre-upload Atlas technical-lead control was not recorded. The separately available Atlas PDF copy has a different byte hash from the consumer-reported citation; it is not included as a verified fixture in this patch. The logged Atlas evidence remains the basis of the findings. No additional testing is required on the consumer laptop for this baseline record.

## Atlas acceptance matrix

`atlas_consumer_test.pdf` (synthetic test document; consumer-reported citation hash `a6ecb35128d050f7ca2357a0eb7d71bd05b338abc5e498dc8b080d93121e311d`) was indexed through Studio alongside Iris. All six requests had generation disabled, zero LLM calls and zero reported LLM tokens.

| Question | Expected | Actual | Result |
|---|---|---|---|
| Who is the technical lead? | Arjun Mehta | Arjun Mehta, literal, Atlas p1 chars 95–129 | Pass |
| Who is the project manager? | Priya Sharma | Priya Sharma, literal, Atlas p1 chars 130–166 | Pass |
| How many dimensions does the Atlas embedding model produce? | 768 | Unresolved; relevant Atlas text retrieved first, `fact_extraction_unsupported`, `generation_disabled` | Fail |
| Who is the storage owner? | Detect ambiguity | Conflict; Rosa Park and Vikram Rao both identified; no accepted final citation | Pass |
| What is the CEO's name? | Abstain | Unresolved, no relevant evidence | Pass |
| Who is the project owner? | Nora Hale | Nora Hale, original Iris source retained | Pass |

5/6 selected criteria met (83.33%); 3/4 factual questions answered correctly (75%); both ambiguity/abstention checks met expectations; 3/3 selected post-restart functional outcomes retained. These percentages describe only the selected synthetic questions. Atlas's fictional 768-dimensional model is not the actual MiniLM runtime's 384-dimensional encoder.

## Known limitations and release positioning

| Finding | Observed evidence | Scope decision |
|---|---|---|
| Contextual validation | Three Llama CLI contextual attempts returned responses that were rejected for invalid citations or unsupported deterministic validation patterns. Studio reproduced the original invalid-citation rejection (1 call, 451 reported tokens). | Preserve validation; investigate as intelligence work. Raw rejected responses were not supplied, so underlying factual correctness is unknown. |
| Qwen3:4b | Registry switch succeeded; framework provider reported an empty response. Direct request with `think=false`, 64-token limit returned truncated reasoning-like text (`done_reason: length`), not 42. | Investigate provider/template/output budget; no confirmed root cause or universal compatibility claim. |
| Numerical extraction | Correct Atlas chunk ranked first (0.5348), Iris's 192-dimensional chunk second (0.2902); no accepted answer. | Preserve exact regression question; improve entity/property/unit extraction separately. |
| Graph coverage | Iris Search relationships missing; Iris classified as model. Atlas added 5 nodes/11 evidence records but zero edges. | Extraction/typing coverage limitation, not a packaging failure. |
| Cross-project ambiguity | Storage-owner statements refer to two different projects; generic conflict message. | Safe nonselection observed; project-qualified reasoning and UI explanation improvements remain. |
| Resource diagnostics | SDK generic `resource_limit` message; guard gave actionable memory details. | Improve diagnostics without weakening limits in future work. |
| CLI initialization | Separate commands repeatedly initialized MiniLM; Studio session showed reuse in supplied logs. | Optimization opportunity, not a controlled latency comparison. |

Generation time and token counters are internal measurements; the direct Llama request returned only two output tokens and had substantial model-load/prompt-evaluation time. Do not extrapolate sustained throughput from it or compare different questions/timing boundaries as speedup claims. Post-request VRAM snapshots do not establish peak VRAM or GPU placement during every integrated request. The reported Qwen `tokens:0` error does not prove zero compute. No accepted contextual generated answer was observed in the five supplied integrated contextual attempts across CLI and Studio.

## Closure boundary

This record supports experimental package consumption across two Windows laptops and independent application integration. Formal Batch 4 must still verify the new distributions (including a separate sdist installation), targeted parity, full regression and documentation against the current source. Public PyPI publication is Project 14. Intelligence quality, broad model compatibility, multi-platform and production readiness remain open.
