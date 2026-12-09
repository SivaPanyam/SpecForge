# Phase 10 hypotheses

- Width-dependent rounding can alter aligned logits or retained KV entries while leaving greedy IDs unchanged. Compare first sampled numerical differences separately from first emitted-token mismatch.
- Canonical greedy verification should match the cached target on the same deterministic execution schedule. Any emitted-token mismatch is a correctness result and must be retained.
- A longer cache may change numerical sensitivity, but length, backend selection and memory pressure need separate controls. Report measured KV-to-weight ratios within each memory domain.
- Changed quantization, offloading or kernel policy defines a new configuration. Compare each configuration to its own paired cached reference before comparing configurations.

[Research plan](research-plan.md) · [Methodology](methodology.md)
