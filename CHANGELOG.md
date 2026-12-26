# Changelog

## Phase 10.5 · Controlled cache-dominated parity

- Added experimental fixed-batch canonical adaptive and synchronized mixed-width verification. Published paired CUDA results, aligned numerical diagnostics, memory accounting and reproducibility artifacts. The expanded offline suite passed 148 tests. [Phase 10.5 report](research/phase10/phase10-5-final-report.md)

## Phase 10.4 · Cache-dominance feasibility

- Measured 269,107,200 occupied CUDA KV bytes against 269,030,016 resident parameter bytes with the local pretrained checkpoint. Published admission, crossover, chunking and preliminary numerical evidence. [Phase 10.4 feasibility report](research/phase10/phase10-4-feasibility-results.md)

## Phase 10.3.3 · Experimental consolidation

- Completed the 45-cell primary 128-output CUDA grid. Canonical matched cached in 45/45 cells and mixed width in 36/45. Added the final evidence package and a Phase 10.4 entry gate. [Closure](research/phase10/phase10-3-closure.md)

## Phase 10.3.2 · Guarded verification

- Formalized canonical state and streaming commitment. Assessed dual-cache, checkpoint replay, margin guards and width-invariant execution.
- Tested a research-only rowwise Q/K/V control. Retained KV and later logits still diverged. Canonical behavior remains the default. [Evidence](research/phase10/guarded-verification-results.md)

## Phase 10.3.1 · Numerical divergence diagnostics

- Reproduced all three archived Qwen failures and measured the first observed width-dependent difference at the layer-0 query projection. Added bounded tracing, retained-cache controls, a backend availability probe and offline logit-margin analysis.
- Preserved the prior Qwen evidence and recorded host staging rejections. The exact-tie flag missed a known failure, so no runtime fallback was enabled. [Results](research/phase10/numerical-divergence-analysis.md)

## Phase 10.3 · Pretrained Qwen2.5 validation

- Completed CPU BF16 and CUDA FP16 cached generation using the standard loader and unchanged memory policy.
- Recorded 15 canonical exact pairs and 12 mixed-width exact pairs in the frozen sequential CUDA grid. Preserved the three mixed-width divergences and the longer-context admission records. A separate fresh-process 2,048-input comparison matched across all three paths. [Results](research/phase10/qwen25-results-v2.md)

## Phase 10.3 · Qwen2.5 lightweight validation

- Verified and downloaded the pinned Apache-2.0 Qwen2.5-0.5B base snapshot. Froze five source families, added candidate selection and an offline Qwen2 three-arm regression. All 121 offline tests passed.
- Recorded CPU BF16 and CUDA FP16 host staging rejections under the unchanged admission policy. Preserved the earlier Llama and SmolLM2 results and added an analytical Qwen3-0.6B profile. [Results](research/phase10/qwen25-results-v1.md)

## Phase 10.3 · Authorized snapshot follow-up

- Verified the approved official checkpoint and tokenizer locally. CPU and CUDA probes rejected loading under the existing host staging allowance. [Evidence](research/phase10/phase10-3-results.md)

## Phase 10.3 · Cross-model feasibility

- Added official checkpoint identity checks, portable dense-cache admission and synthetic GQA coverage. The 120-test offline suite passed. Actual Llama execution remains blocked by checkpoint availability. [Feasibility evidence](research/phase10/phase10-3-results.md)

## Phase 10.2 · Controlled CUDA parity

- Froze a five-source, three-repetition grid. Both adaptive paths matched cached in all 15 admitted 2,048-token cells. Recorded the 4,096 and 8,064 input admission blocks and the partial fresh-process 4,096 retry. Published JSON, CSV and figures and updated the manuscript. [Research results](research/phase10/controlled-results.md)

## Phase 10.1 · Long-context parity infrastructure

- Added model-derived KV memory profiles, immutable resumption, three paired execution paths and bounded matched-prefix diagnostics. Passed 111 offline tests and four pinned CPU/CUDA smoke cells. [Validation](docs/phase10-validation.md)

## Manuscript layout update

- Moved the bibliography to the final page and kept Table 4 in Appendix A. Rebuilt and inspected the five-page manuscript.

## Manuscript authorship update

- Credited Panyam Siva and added author contact details. Recompiled and inspected the four-page manuscript.

## v1.0.0-rc1 · Phase 9

- Added the two-column research manuscript, primary-source citation ledger, claim ledger, release notes and reproduction guide. Reanalyzed the frozen v1 and v2 timing records byte for byte and verified all 155 inventoried local artifacts.
- Applied the owner-authorized Apache-2.0 source license. Built the package and expanded Windows and Ubuntu CI to include a clean locked install, wheel and CLI checks, archived evidence and documentation checks, and a hosted manuscript build.
- Preserved Phase 8's 99-test baseline and its separate pretrained CPU/CUDA and localhost integration record at base commit b5ac984. The 99-test Windows and Ubuntu release jobs and Ubuntu manuscript job passed at 358466b. The local four-page PDF passed visual review. The clean Windows environment passed all 99 offline tests, the dependency-free wheel smoke passed, and fresh pinned CPU/CUDA HTTP and live Streamlit replays passed. CUDA matched all 128 archived token IDs. The [release checklist](docs/release-checklist.md) links the validation evidence.

## 2026-12-08 · Phase 0

- Initialized Git on main and added an installable Python 3.12 package, smoke tests, default research configuration and Windows/Linux CI workflow.
- Established a local venv using the existing CPU stack. Inspected host resources and recorded the CPU-only PyTorch blocker for GPU profiling.
- Reviewed four primary papers, documented exactness and benchmarking protocols, and compared public tokenizer metadata and memory estimates for Qwen2.5 and SmolLM2.
- Recommended SmolLM2-360M/135M for local experiments. Phase 1 is reserved for user review and authorization. No model weights were downloaded.
- See [project state](PROJECT_STATE.md) for validation results and the command record.
- Fixed the editable install by using a brace-free temporary path and passed both initialization tests. Recorded inherited conflicts from the host package inventory in the project state.
- Verified an offline standard-wheel installation in a clean venv. Both tests passed, pip check found no broken requirements, and the separate tiny CPU model forward passed.

## 2026-12-08 · Phase 1

- Added the typed model/tokenizer adapter and uncached autoregressive engine, with greedy and seeded categorical sampling, explicit EOS/context boundaries, and shared streaming and collected generation.
- Added the CLI, locked isolated CPU environment, CUDA probe, and opt-in pretrained smoke harness. Revalidated the Phase 0 checkpoint locally and checked its successful Windows and Ubuntu CI jobs.
- Verified all 18 offline tests, including exact greedy token parity, stable sampling and split UTF-8 stream reconstruction. Inspected the two pinned SmolLM2 tokenizers and verified equivalent vocabularies, special IDs and round trips.
- The pinned target passed greedy, streaming, and seeded sampling checks on CPU BF16. Saved the three uncached smoke measurements as local machine-readable output.
- Installed and verified official CUDA PyTorch 2.11.0+cu128 in a separate environment. The RTX 2050 passed FP32, FP16 and BF16 tensor tests. The pinned target passed its uncached CUDA FP16 smoke checks at all three budgets. Phase 1 is complete.

## 2026-12-08 · Phase 2

- Added selectable uncached and request-local KV paths over the same sampler and stream. The cached path prefills once, forwards one pending token at a time, checks layer lengths and releases ownership on termination or cancellation.
- Added cursor and forward metadata, exact-ID workloads, optional synchronized profiling, cache payload estimation, and resource checks.
- Added paired exploratory profiling with a separate raw trial log and summary, plus explicit failure and parity diagnostics.
- Rechecked the published Phase 1 CI and tagged its checkpoint locally. All 30 offline tests passed. The pinned SmolLM2-360M passed real cached/uncached/Transformers greedy parity, streaming parity and same-seed repeatability on CPU BF16 and CUDA FP16.
- Completed all 20 CUDA profiling cases with three warmup pairs and five measured pairs per case. Exact parity and cache payload checks passed across all 200 measured runs. Recorded both latency gains and regressions. Phase 2 is complete.

## Phase 3

- Committed and tagged the verified Phase 2 checkpoint locally, after all 30 tests passed again.
- Added draft-only generation and compact CLI inspection. Probability capture records the exact masked and transformed sampling law and its selected mass, retaining full vectors on the draft device.
- Added independent model compatibility checks, request isolation and full conditional replay tests. The combined offline suite passed 37 of 37.
- Verified the pinned 135M draft on CPU BF16 and CUDA FP16, with both checkpoints co-resident on CUDA. Completed 84 measured pairs. The overall draft/target step-cost median was 0.971× with substantial variability. Phase 3 is complete.

## Documentation workflow

- Record the Markdown review, validation, and verified GitHub push as part of completing each change or phase.
- Reconcile the published Phase 3 status with its successful GitHub Actions run and update the roadmap for Phase 4.

## Phase 4

- Added exact fixed-length neural speculation with greedy matching, stochastic ratio tests, positive-residual correction, and target bonus sampling.
- Added target and draft transactions over public DynamicCache cropping, pending-token synchronization, verified streaming, and cooperative cancellation.
- Passed 50 offline tests, including 7,500 enumerated-law trials, plus pinned CPU/CUDA greedy parity and real stochastic smoke tests.
- Completed 84 paired CUDA measurements. Median performance was slower than cached target-only decoding for all four tested draft lengths. Phase 4 is complete.

## Phase 5

- Added deterministic bounded suffix indexing with document boundaries, source offsets, held-out screening, tokenizer fingerprinting, checksum-verified persistence, and build/inspect CLI commands.
- Added target-only greedy linear retrieval and a branch-isolated tree reference over request-cache transactions. Stochastic requests retain cached target sampling and disclose the fallback.
- Passed all 62 offline tests and the pinned CPU BF16 and CUDA FP16 target-only probes. The 420 measured CUDA trials matched cached target output across all 10 workloads. See [Phase 5 results](PROJECT_STATE.md#phase-5--rest-retrieval) and [reproduction commands](docs/phase5-benchmarking.md).

- Linear retrieval measured 1.02×–1.08× median paired speed across lengths 1, 2, 4 and 8 on the RTX 2050. The tree reference measured 0.70×–0.72×. Results varied with agreement and prompt; the forced-miss control measured 0.97×. Phase 5 is complete.
- Published a standalone Phase 5 results report with the full CUDA sweep, per-workload agreement and throughput, memory figures and correctness evidence. [Phase 5 results](docs/phase5-results.md)

## Phase 6

- Added adaptive cached, neural, and linear retrieval decoding with request-local estimates, hardware admission, calibrated lookahead, hysteresis, bounded telemetry, and a shared target cache.
- Passed 73 offline tests and pinned CPU/CUDA checks. All 72 held-out CUDA trials matched cached target output. The default controller measured 0.93× cached, with six method switches and three retrieval-miss fallbacks. Phase 6 is complete. [Results and reproduction](docs/phase6-benchmarking.md)

## Phase 7

- Added source-pinned preparation, frozen benchmark manifests, resumable paired evaluation, correctness gates, source-cluster confidence intervals, controller regret, and reproducible figures.
- Ran all 50 planned CUDA blocks and the pinned CPU BF16 validation. Length-four retrieval reached 1.080× in the mixed grid and 1.051× on the external-index subset. Seven of 270 measured fixed-budget adaptive arm records diverged. Replay reproduced a one-FP16-step ranking change. Phase 7 is partially validated. [Detailed results and limitations](research/phase7-results.md)

## Phase 7.1

- Reproduced the long-context adaptive divergence and traced the first difference to a width-nine target block. Canonical single-token target verification restores greedy parity without reconstructing the target cache.
- Passed all 60 v2 frozen-matrix arm executions and all 135 independent fixed-budget timing arms. Default adaptive measured 0.975× cached on the independent pairs. [Validation and results](docs/phase7-v2-validation.md)

## Phase 8

- Added a localhost-only inference API and Streamlit research dashboard, optional locked serving dependencies, bounded admission and SSE cancellation, and read-only benchmark provenance checks.
- Passed the offline suite and pinned CPU/CUDA HTTP validation, including exact 128-token adaptive greedy parity on the archived long-context request. [Validation](docs/phase8-validation.md)

## Phase 10.6 · Final research synthesis

- Consolidated the manuscript, claim matrix, figures, citation metadata, submission checklist, and communications package. Verified locked clean-source installation, 148 offline tests, and package builds. [Publication package](research/publication/README.md)
