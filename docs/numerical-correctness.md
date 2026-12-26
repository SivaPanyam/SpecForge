# Numerical correctness contracts

| Guarantee | Contract |
| --- | --- |
| Semantic state correctness | The committed history is coherent, positions and masks align, and provisional rejected tokens do not remain committed in cache. Cache transactions fail closed if they cannot restore the declared resident boundary. |
| Target probability law | Stochastic neural decoding uses the existing aligned target law, exact acceptance and residual correction, and request-local RNG. Floating-point differences between valid forwards can perturb the computed laws. |
| Exact adaptive greedy parity | The v2 adaptive greedy path uses the same target prompt prefill and subsequent single-token forwards as canonical cached target-only on the same model, checkpoint, dtype, and deterministic execution environment. Parity compares token IDs directly. |

The greedy verifier first scores the same pending committed token that cached decoding would score, or uses the prompt prefill logits. When the next proposal token matches the target, the verifier scores that accepted token only if it needs another decision. A rejected proposal never enters the target cache. This preserves each successive token forward by induction on the committed history. The same sampler resolves greedy ties. A terminal accepted token stays pending, exactly as in the cached path. All nonempty greedy rounds preserve one pending committed token and fail closed if the resident cursor disagrees.

The policy can still pick cached, neural or retrieval rounds. Greedy neural and retrieval proposals still incur proposal and decision costs. The repair forgoes the throughput benefit of packed target verification in adaptive greedy mode. It has no target cache reconstruction step. Stochastic speculation retains its existing block verification and does not share v1 greedy timing estimates. The standalone fixed neural and retrieval paths retain their previous schedules and are tested on the frozen cells, with no general cross-schedule parity guarantee.

The guarantee is relative to canonical cached decoding on the same backend and precision. It does not assert that a different GPU, attention backend or precision computes identical logits, or that an uncached full forward gives bit-identical probabilities. Exact token discrepancies remain failures, including near-ties. [Investigation](phase7-parity-investigation.md)

The serving API invokes the same inference engines and identifies the loaded runtime and v2 adaptive greedy policy. HTTP and SSE parity test the serving adapter and transport. They do not extend the numerical guarantee across other checkpoints, dtypes, backends or standalone block schedules. [Serving validation](phase8-validation.md)

## Manuscript evidence

The release paper reports the aligned long-context diagnosis and independent repaired-policy measurements. Its claim ledger distinguishes mathematical exactness, measured FP16 token parity and serving smoke validation. [Evidence audit](../research/evidence-audit.md)

## Final research record

[Research index](../research/README.md) | [Final synthesis and evidence](../research/publication/README.md) | [Clean-source audit](../research/final-reproducibility-audit.md)
