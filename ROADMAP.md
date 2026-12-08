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

Phases 0–6 are complete. Phase 7 has measured results and an open mixed-strategy greedy parity gate. See [project state](PROJECT_STATE.md) for the validation record.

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

- Reproduce and resolve the archived 1,024-token mixed-strategy greedy divergence under the pinned CUDA FP16 stack.
- Require exact cached token parity on the entire frozen evaluation matrix and rerun stochastic, cancellation, and resource-admission regression coverage. Version any corrected policy and remeasure it independently.
- Preserve the phase's source-pinned manifest, paired evidence and resource limits as the reference for deployment validation.
