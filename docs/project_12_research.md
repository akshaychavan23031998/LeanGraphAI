# Project 12.32 — Research, evaluation and reproducibility

**Evidence cutoff:** 8 December 2026. Implementation checkpoint `90b571c6b7412e0d4b2ac18c96be7a8118b84da9`. This report preserves automated scores and separates manual review, offline replay and live measurement.

## Research question

Can a local, CPU-friendly document-intelligence engine use verified source facts and bounded relationship reasoning to avoid unnecessary LLM generation while preserving evidence integrity? Experiments compare measured configurations, not all possible RAG systems.

## Methodology and datasets

Horizon comprises 30 questions (25 factual, five expected abstentions) on a synthetic renewable-energy project, evaluated in a workspace also containing Cedar: 12 PDFs, 30 pages, 41 chunks, revision 3. Lantern comprises 40 questions (34 factual, six abstentions) on a synthetic museum exhibition: eight PDFs, eight pages and eight chunks, revision 1. Lantern was unseen by the frozen Batch 3 engine at Experiment E, but was assistant-authored with intentionally overlapping question types. Both became development data after their failures informed Batch 4. Neither is a fresh post-Batch-4 holdout.

Final environment: Windows, i5-7200U CPU-only, 15.87 GiB usable RAM, cached all-MiniLM-L6-v2, Ollama Qwen2.5-Coder 1.5B Q4_K_M, two threads, context 4,096, output 256, prompt budget 3,200 bytes, temperature 0, keep-alive 0. Qwen 3B was separately evaluated in C. No model download was required for the final tests. Final adaptive requests used Auto, `allow_generation=true`, `save_history=false`. Expected answers were scored after responses; the benchmark does not feed them into production questions.

A PASS includes either a matching factual answer with the required evidence checks or a correct abstention. MISSED means answerable but unresolved; REVIEW_ANSWER requires adjudication. Factual accuracy divides correct facts by factual questions; overall accuracy includes correct abstentions. Citation audit counts are indexed-source checks, not standalone guarantees of semantic entailment. Reported tokens are the runner/provider counter, not an independently measured FLOP or energy cost.

## Historical and final measured scores

| Experiment | Factual correct | Factual accuracy | Overall accuracy | Abstentions | LLM calls | Reported tokens | API time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A — deterministic Horizon | 9/25 | 36.00% | 46.67% | 5/5 | 0 | 0 | — |
| B — adaptive 1.5B | 17/25 | 68.00% | 73.33% | 5/5 | 8 | 1,708 | 56.28 |
| C — adaptive 3B | 17/25 | 68.00% | 73.33% | 5/5 | 8 | 1,715 | 105.30 |
| D1 — adaptive | 17/25 | 68.00% | 73.33% | 5/5 | 8 | 1,708 | 59.99 |
| D1 — guarded forced | 11/25 | 44.00% | 53.33% | 5/5 | 25 | 4,822 | 162.11 |
| D2 — vector comparator | 6/25 | 24.00% | 36.67% | 5/5 | 30 | 6,477 | 196.75 |
| E1 — adaptive Lantern | 6/34 | 17.65% | 30.00% | 6/6 | 17 | 3,256 | 116.21 |
| E2 — vector comparator Lantern | 0/34 | 0.00% | 15.00% | 6/6 | 40 | 8,298 | 270.62 |
| Batch 4 — Horizon | 19/25 | 76.00% | 80.00% | 5/5 | 6 | 2,520 | 73.87 |
| Batch 4 — Lantern | 24/34 | 70.59% | 75.00% | 6/6 | 6 | 2,772 | 79.49 |

A used the historical deterministic Inspector benchmark, not the same timing path as B–E. B and C compare model sizes on the same development questions; neither produced an accepted additional factual answer via generation. D1 is a guarded post-proof generation ablation (17 verified cases forced, five safety gates, eight existing generation routes), not independent always-generate RAG. Its visible evidence matched in all 30 pairs but cache signatures only in 21. Six forced responses contained expected facts but were rejected by strict output formatting. D2 and E2 are particular vector generation comparators with different retrieval/validation paths and Inspector overhead. Their strict results are affected by citation and answer-format requirements; E2 rejected some semantically correct candidates and one incorrect candidate. Do not generalize these comparisons to all vector-RAG systems.

## Batch 4 final result and manual adjudication

Horizon Q9 expected `192`; returned `192 dimensions`. The source is `solar_monitoring.pdf`, page 2, characters 197–245: “Each archived embedding contains 192 dimensions.” The report marks the citation valid. The answer is semantically correct; preserve the original REVIEW_ANSWER result and count it separately in manual review. Strict Horizon 19/25 (76%) becomes reviewed 20/25 (80%); overall 24/30 (80%) becomes 25/30 (83.33%). Lantern is 24/34 (70.59%), overall 30/40 (75%). Combined strict 43/59 (72.88%) and overall 54/70 (77.14%); reviewed 44/59 (74.58%) and 55/70 (78.57%). No incorrect published answer was identified against these references after review; 15 factual misses remain.

| Category | Horizon B3 → B4 strict | Lantern B3 → B4 |
|---|---|---|
| Ownership / direct | 4/5 → 4/5 ownership; 4/5 → 4/5 direct | 4/10 → 8/10 direct |
| Numeric | 4/5 → 4/5 (5/5 reviewed) | 2/8 → 8/8 |
| Multi-hop | 2/5 → 3/5 | 0/10 → 8/10 |
| Contextual | 3/5 → 4/5 | 0/6 → 0/6 |
| Abstention | 5/5 → 5/5 | 6/6 → 6/6 |

## Efficiency trade-offs

| Metric | Horizon D1 adaptive → Batch 4 | Lantern E1 → Batch 4 |
|---|---:|---:|
| LLM calls | 8 → 6 | 17 → 6 |
| Reported tokens | 1,708 → 2,520 | 3,256 → 2,772 |
| Zero-LLM requests | 22 → 24 | 23 → 34 |
| Engine time | 54.88 → 68.00 s | 109.14 → 70.94 s |
| API time | 59.99 → 73.87 s | 116.21 → 79.49 s |
| Median engine latency | 109.15 → 181.06 ms | 229.74 → 192.09 ms |
| P95 engine latency | 7.09 → 11.45 s | 7.10 → 11.11 s |
| Indexed citation validity | 18/18 → 23/23 | 6/6 → 32/32 |

Combined: 25 → 12 LLM calls (52% reduction), 4,964 → 5,292 reported tokens (6.61% increase), 176.21 → 153.36 s API time (about 13% decrease). All 44 reviewed factual answers required no generation; all 12 generated requests abstained. The Lantern generation-dependent routes took about 65.43 of 70.94 engine seconds; this includes routing and validation, not isolated model inference. More complete prompts trade higher generation latency for evidence availability. The timing comparison is a single pass with different cache conditions; no energy, peak-memory or repeated-trial performance claim is made.

## Offline replay — separate from live evaluation

Forty historical E2 contexts reproduced. Full expected-value substring presence (casefold and whitespace normalization) improved from 18/34 to 33/34; 15 additional values, no losses. Average prompt bytes 830.1 → 1,908; maximum 1,308 → 2,120 (within 3,200). Standalone bounded proof matched 23 references with zero mismatch among published candidates; live Auto returned 24 correct factual answers. No actual LLM calls occurred in the context replay. Expected-value presence is not proof, semantic entailment, or factual accuracy.

## Failure analysis and limits

Horizon unresolved IDs 3, 13, 16, 18, 23. Lantern unresolved IDs 2, 4, 19, 27, 29–34. Contextual roles and indirect ownership remain difficult; some failures stop at proof or graph gates, others at model abstention. The sparse persistent Lantern graph (21 nodes, five edges) was not rewritten. The active-catalog proof path can compensate for some absent stored edges. There is no guarantee of arbitrary language understanding, correct extraction on scanned/encrypted PDFs, public-network safety, or generalization across large or new corpora. Correct abstention on six or five examples is not a guarantee of safety on all unsupported questions. Larger models alone did not improve B/C accuracy on these questions. A fresh holdout and repeated resource tests remain future work.

## Improvements and next research questions

The measured gains are concentrated in direct, numeric and multi-hop questions. Across the two development datasets, strict factual accuracy rose from 23/59 to 43/59 (+33.90 percentage points), with 44/59 after manual review. Lantern gained 18 correct facts and Horizon gained two strict matches plus one reviewed match. The 114 additional regression tests cover the integrated changes; test counts are not a substitute for unseen factual accuracy.

The next research priorities are contextual role binding, indirect ownership, graph extraction quality, independent held-out testing, semantic answer equivalence and adaptive context budgets. Compare each change with a frozen baseline under matched model, corpus, scoring and cache conditions, including repeated runs and peak RAM measurement. Report incorrect published answers, false abstentions and citation support separately. Keep new test answers out of development until evaluation is complete. A detailed proposed backlog and acceptance evidence appear in [Project 12 closure](project_12_closure.md#prioritized-future-improvements).

## Reproducibility and artifact provenance

The full app suite is reproducible from the committed tree with locked dependencies and cached assets (see [verification](project_12_verification.md)). The original benchmark reports and package scripts were kept outside the repository because they include source text and machine-specific paths. The table below records the exact input report filenames and SHA-256 values, so authorized reviewers can compare archived copies. This documentation does not redistribute the raw reports, PDFs or runtime databases. The application includes its earlier committed Project 11/12 benchmark entry points; those are not substitutes for the exact A–E/B4 runs.

Historical commands (as run before commit 44, from repository root with the correct workspace and package):

```powershell
# Batch 4 package extracted outside repo; original Batch 3 parent was still HEAD.
uv run --locked --offline python "$package\Replay-Batch4.py"
uv run --locked --offline python "$package\Test-Batch4.py" --dataset horizon --preflight
uv run --locked --offline python "$package\Test-Batch4.py" --dataset horizon
# Stop normal server, then in Terminal 1 launch isolated server:
uv run --locked --offline python "$package\Start-Batch4-Lantern.py"
# In Terminal 2, prepare and run:
uv run --locked --offline python "$package\Test-Batch4.py" --dataset lantern --prepare
uv run --locked --offline python "$package\Test-Batch4.py" --dataset lantern
```

**Important:** these are historical reproduction records, not directly runnable commands against the new committed HEAD. `Test-Batch4.py` calls `batch4_install.verify_installed`, which requires the original Batch 3 HEAD and origin/main plus the exact unstaged patch inventory. A separate reviewed reproducibility harness or isolated reconstruction of that historical state is needed to rerun exact benchmark arms. Do not reset the current main branch, change remote tracking refs, or bypass those checks. The archived packages are not a public reproducibility bundle. Full application regression commands remain valid at the current checkpoint. Original report bytes and frozen benchmark reference values are unchanged.

| Report | SHA-256 |
|---|---|
| `LeanGraphAI_Horizon_Evaluation_20261208_135027(1).json` | `ddebab960c07f29001b98720c249b2dcb616ec4350d27e78e6ab3ea90e89dcc1` |
| `LeanGraphAI_Horizon_ExperimentB_20261208_184142_700559.json` | `b9d23bf75dd545ad49c36c4b4fc0934ac4a659da006bdaf3ba15c9039ec8a376` |
| `LeanGraphAI_Horizon_ExperimentC_20261208_190229_072074.json` | `5c250373afb47e4bb8df3b7fcd23a864a4b8ec6b8d1e00368abf8a2ab3dcd0bc` |
| `LeanGraphAI_Horizon_ExperimentD_paired_20261208_193626_179915.json` | `ec74c4d4a73e462c60e572a60adb37e63d0149d780d06d5379562849b8656d7d` |
| `LeanGraphAI_Horizon_ExperimentD_vector_20261208_194247_491119.json` | `6f7b0ac1f9744062840fb25b754b957c1c049695c26e64164887a7fe7c4f5d35` |
| `LeanGraphAI_Lantern_ExperimentE_adaptive_20261208_195955_984498.json` | `1bd4c6ff74970e93e0c9f995ebe4967cddcedc435576b76a0ae5cf2a13dcca47` |
| `LeanGraphAI_Lantern_ExperimentE_vector_20261208_200434_494366.json` | `38c1363b8a3f7606f976a74bcb6d48eeee51e9daf1e13f3b40be503d8ee15af9` |
| `LeanGraphAI_Batch4_horizon_adaptive_20261208_212428_097234.json` | `11966506c40ff6b6714eb1435b25756a34928ebbdec7e072ef5f9370d3978120` |
| `LeanGraphAI_Batch4_lantern_adaptive_20261208_214707_022699.json` | `8b309f3df0cfd0c5293dbc3803d709cf7a42eaf5d3f07df196d0e5fa1757195a` |
| `LeanGraphAI_Batch4_ContextReplay_20261208_211927_958106.json` | `16cc57baf24727d06351e14660dbc8d2156b08d76973507c3e7f20e3149a370f` |

The two live Batch 4 reports agree on all 331 recorded normalized source hashes and the patch manifest SHA-256 `cfa123c80c38b64f4a39b3faa28c3fc5f9c83b379ee9dc28cd435969b9bbf620`. Both report valid runs with unchanged before/after snapshots, model registrations and catalog hashes. They were generated before commit 44 and identify the Batch 3 parent plus the verified patch manifest. The later commit records those changes. No raw report has been rescored or overwritten.
