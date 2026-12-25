# Guarded verification

Canonical greedy decoding remains the default. Experimental mixed-width decoding can match a cached token while retaining different numerical KV state. A valid guard must verify final output before streaming and preserve a canonical or observationally equivalent boundary for later scoring.

Phase 10.3.2 keeps the candidate controls in the benchmark harness. No deployable margin trigger, dual cache, checkpoint replay policy or production kernel change is enabled. Use the frozen local study for correctness and timing, with separate instrumentation runs.

[Contract and architecture assessment](../research/phase10/guarded-verification-analysis.md) · [Cost model](../research/phase10/guarded-verification-cost-model.md) · [Results and commands](../research/phase10/guarded-verification-results.md)
