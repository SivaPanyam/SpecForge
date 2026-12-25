# Phase 10 research plan

The sole objective is to test whether canonical greedy verification preserves exact token parity as observed KV storage grows. Phase 7.1 restored parity after a retained-cache difference at predictor position 1,027 preceded the first output mismatch at index 66. [Historical diagnosis](../../docs/phase7-parity-investigation.md)

| Stage | Gate |
| --- | --- |
| 10.1 | Validate the configurable harness on offline fixtures and small pinned SmolLM2 CPU/CUDA smoke cases. |
| 10.2 | Freeze SmolLM2 source clusters, fixed proposal schedule and context/budget grid, then test increasing context lengths on the pinned runtime. |
| 10.3 | Qualify pinned Qwen2.5-0.5B as the primary live cross-model condition. Preserve the host-memory-limited Llama 3.2 1B evidence. |
| 10.4 | Establish a memory-feasible Llama 3.1 8B configuration with a pinned representation and placement. |
| 10.5 | Measure parity in a cache-dominated memory domain, targeting 64K and 128K where admitted. |
| 10.6 | Publish the research evidence and limits. |

Context length, architecture, backend, kernel, precision, placement and memory pressure are distinct factors. Change one deliberately per comparison. The 10.1 smoke results do not establish long-context or cross-model generalization.
