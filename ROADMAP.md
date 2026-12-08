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

Phase 0 was accepted. Phase 1's offline core, pretrained CPU/GPU runs, and CUDA runtime are recorded as separate gates in [project state](PROJECT_STATE.md). Phase 2 begins only after review. It adds cache state and cache positions, establishes cached/uncached token parity, and measures synchronized prefill/decode timing and memory on matched workloads.

Phase 1 was accepted and checkpointed locally. Phase 2 is tracked in [project state](PROJECT_STATE.md), including the correctness checks and profiling results.

## Phase 3 prerequisites

- Preserve the uncached and cached target baselines and the tested pending-token and position semantics.
- Verify draft checkpoint provenance, tokenizer vocabulary, BOS/EOS and other special IDs against the pinned target. Check RAM and VRAM headroom for both weights and their separate KV states before loading both models.
- Build and validate independent draft generation with request-owned state and proposal IDs plus the exact sampling law needed by Phase 4. Measure draft latency, target latency and memory before attempting verification.
- Keep exact speculative acceptance, target-side verification and rollback for Phase 4.

## Phase 4 prerequisites

- Carry the matched vocabulary mask and captured conditional q vectors into the same-prefix target comparison.
- Define how target and draft cache cursors advance or roll back at every acceptance, rejection, EOS and context-boundary outcome.
- Validate exact rejection and residual correction with deterministic distribution fixtures before comparing timings with the cached target baseline.
