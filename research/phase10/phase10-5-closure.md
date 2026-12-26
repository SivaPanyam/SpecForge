# Phase 10.5 closure

| Gate | Outcome |
| --- | --- |
| A  |  Reference | Historical digests, crossover and control reproduced before experimental evaluation. |
| B  |  Canonical | 36/36 primary whole batches matched the cached reference. |
| C  |  Memory regimes | Fixed-batch, same-device occupied and physical backing recorded, with a 364/365-input boundary comparison. |
| D  |  Numerics | Aligned full-logit and sampled layer-wise KV measurements; operation-level localization and the specific kernel mechanism remain unresolved. |
| E  |  Controls | Fixed-context and matched-occupancy controls recorded. Context and batch geometry remain confounded. The 8-row, 1,536-input matched condition failed the VRAM gate. |
| F  |  Performance | Paired latency, throughput, target-forward counts and peak VRAM recorded. Fine-grained overhead and continuous memory telemetry remain partial. |
| G  |  Publication | Public manifest, reports, manuscript and release checks in this change. |

The study remains fixed-batch and fixed-budget. No single-request cache-dominance or variable-length serving claim follows. Phase 10.6 has not started.

[Final report](phase10-5-final-report.md)  |  [Public summary](../../experiments/phase10/cache-dominated-parity-v1/summary.json)
