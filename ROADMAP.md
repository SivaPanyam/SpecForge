# Roadmap and phase gates

| Phase | Deliverable | Gate |
| --- | --- | --- |
| 0 | Research, hardware, architecture, scaffold | Package/config smoke tests and report |
| 1 | Model adapter and uncached autoregressive decoding | Offline CPU integration, supported sampling modes, streaming parity, EOS/budget, controlled seeded runs |
| 2 | KV cache and profiling | Cached/uncached greedy parity, cache shape and memory, synchronized timings |
| 3 | Separate neural proposer | Tokenizer equivalence, proposal and probability alignment, draft resource profile |
| 4 | Exact speculative sampler | Enumerated toy distributions, empirical agreement, greedy parity, rollback and EOS |
| 5 | REST retrieval and verification | Provenance and leakage audit, parity, lookup/RAM profile |
| 6 | Hardware-aware controller | Correct switching, memory guardrails, fallback and controller overhead measurements |
| 7 | Benchmarking and ablations | Reproducible raw outputs, confidence intervals, correctness and matched baselines |
| 8 | FastAPI/SSE, Streamlit, hardening | API/stream contracts, cancellation, bounded resources and CI |
| 9 | Manuscript and release | Claims trace to logged runs, clean installation, artifact audit |

Phases 0–6 are complete. Phase 7 has historical measured results. Phase 7.1 closes the mixed-strategy greedy parity gate for the canonical v2 policy on the pinned stack. Phase 8 is validated for local serving. See [project state](PROJECT_STATE.md) for the validation record.

## Phase 3 prerequisites

The verified Phase 2 checkpoint established cached target parity. Phase 3 then validated the pinned draft, tokenizer compatibility, conditional proposal probabilities, and dual-model memory. See [Phase 3 results](PROJECT_STATE.md#phase-3--neural-drafting).

## Phase 4 starting prerequisites

- Carry the matched vocabulary mask and captured conditional q vectors into the same-prefix target comparison.
- Define how target and draft cache cursors advance or roll back at every acceptance, rejection, EOS and context-boundary outcome.
- Validate exact rejection and residual correction with deterministic distribution fixtures before comparing timings with the cached target baseline.

## Phase 5 objectives

- Implement a reproducible token suffix index and report its provenance, leakage controls, memory and lookup latency.
- Propose bounded continuations from retrieval and validate direct target matching and cache synchronization under the same greedy and stochastic semantics.
- Compare REST and cached target-only decoding with exact token or distribution checks and matched workloads, including retrieval and verification overhead.

Phase 5 meets this gate with target-only stochastic fallback and a branch-isolated tree reference. See the [validation and performance record](PROJECT_STATE.md#phase-5--rest-retrieval). Phase 6 starts from cached target-only as the safe default and should use the observed lookup, agreement, cache and transition costs before selecting an acceleration path.

## Phase 7 prerequisites

- Preserve the verified Phase 6 cache transition and stochastic gates, the pinned model pair, and the raw calibration/evaluation artifacts.
- Freeze independent test prompts and budget/context strata. Predeclare repeated paired methods, uncertainty intervals and ablation criteria.
- Include cached as the principal denominator and retain the fixed neural and retrieval arms. Investigate calibration drift, predictive value of agreement, and transition cost using measured rather than assumed benefits.

## Phase 8 prerequisites

The canonical v2 policy passed the full frozen greedy matrix and the archived mismatch replay. Carry that policy and its pinned runtime assumptions into deployment validation. Preserve stochastic verification, cache invariants, request cancellation and hard memory admission as regression gates. [Phase 7.1 validation](docs/phase7-v2-validation.md)

## Phase 9 research release candidate

Use the measured Phase 7 and 7.1 artifacts for research claims. Audit model and dataset provenance, package the local deployment instructions, and confirm that published claims remain within the validated numerical and operational scope. Keep the Phase 8 HTTP snapshots separate from the research timing dataset. [Validation](docs/phase8-validation.md)

The Phase 9 candidate adds the audited manuscript and reproducibility package. The [release checklist](docs/release-checklist.md) tracks validation and publication. The research release candidate closes the original roadmap. The extension below studies long-context numerical parity.


## Phase 10 research extension

The extension focuses exclusively on numerical parity as KV cache grows. Phase 10.1 provides the harness. Before Phase 10.2, freeze independent sources and nested prefixes, verify admission for every request, and require actual mixed-width coverage. Use the same pinned SmolLM2 FP16 CUDA SDPA configuration. [Phase 10 roadmap](research/phase10/research-plan.md)

Phase 10.2 entry requirements are the pinned CUDA FP16 SDPA model and tokenizer, a predeclared multi-source grid with exact source hashes and one fixed proposal schedule, and recorded live headroom for each cell. Start at 2,048 and 4,096 input tokens and test up to 8,064 with a 128-token generation budget only when admitted. Freeze a separately validated workspace estimate before lifting the conservative dense-attention allowance. Keep diagnostic passes separate from timing, retain all parity failures, and mark cells without a wide decode forward. [Phase 10.1 validation](docs/phase10-validation.md)

Phase 10.2 accounted for the 45-cell frozen grid. The 2,048-token cells completed and the longer cells have documented memory blockers. Phase 10.3 requires an authorized pinned checkpoint and a separately measured single-arm then paired admission check before claiming architecture transfer. [Phase 10.2 results](research/phase10/controlled-results.md)

Phase 10.3 met its pretrained Qwen gate. The standard loader admitted both CPU BF16 and CUDA FP16 smokes. The frozen sequential CUDA grid completed 15 three-arm cells with wide decode and retained three mixed-width divergences. A fresh-process comparison at 2,048 inputs extended coverage to one natural source. The subsequent Phase 10.4 stage used a locally admitted pretrained batch configuration. [Qwen results](research/phase10/qwen25-results-v2.md) · [Llama evidence](research/phase10/phase10-3-results.md)

Phase 10.3.1 studies width-dependent numerical divergence and cache contamination. All three archived failures reproduced, with a first observed projection difference before attention. Initial host staging rejections were preserved. The offline margin audit does not justify a runtime fallback. [Numerical divergence study](research/phase10/numerical-divergence-analysis.md)

Phase 10.3.2 found no guarded architecture with demonstrated exact parity and competitive acceleration. The rowwise projection control left retained KV differences. Dual cache and replay retain canonical verification on the commitment path, and the offline margin evidence supplies no deployable state certificate. Phase 10.4 remains separately gated. [Results](research/phase10/guarded-verification-results.md)

Phase 10.3.3 completed the primary and 2,048-input repeated timing grids. The 4,096-input boundary is analytically blocked on the tested device. [Final report](research/phase10/phase10-3-final-report.md) · [Closure matrix](research/phase10/phase10-3-closure.md) · [Phase 10.4 entry requirements](research/phase10/phase10-4-entry-requirements.md)

Phase 10.4 demonstrated occupied cache dominance for fixed batch 32. [Phase 10.4 feasibility report](research/phase10/phase10-4-feasibility-results.md)

Phase 10.5 completed the fixed-batch primary evaluation across weight-dominated and occupied-cache-dominated conditions. Phase 10.6 is reserved for publication synthesis. [Phase 10.5 report](research/phase10/phase10-5-final-report.md) · [Phase 10.6 entry requirements](research/phase10/phase10-6-entry-requirements.md)

## Research roadmap closed

Phase 10.6 completes the evidence, manuscript, reproducibility and release-candidate consolidation. Future directions remain documented limitations rather than another planned phase. [Publication package](research/publication/README.md)
