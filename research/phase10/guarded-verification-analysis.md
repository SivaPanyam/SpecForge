# Numerical guarded-verification contract

Fix checkpoint, prompt IDs, greedy selection including tie behavior, prefill, model and cache precision, backend, software and hardware realization, EOS policy and output budget. The canonical state contains resident numerical KV, the committed history, its pending suffix, the cache cursor and current predictor scores when those are already computed. The fixed prefill constructs the initial state. A canonical decode transition consumes the pending token at its absolute position with the canonical mask, updates KV, and supplies logits to the same selection function. A selection may advance the committed cursor while leaving one token pending. The EOS token and the last budgeted token may remain pending when the request finishes. Context admission applies to all processed positions, including provisional positions.

## Preservation argument

Assume the same prefill state, deterministic canonical transitions in the fixed realization, and equivalent stopping criteria. Induct on final committed tokens. At each boundary the verified state equals the canonical one, or satisfies a sound observational equivalence for all remaining steps. Score the same pending token at the same position with the same visible prefix. Identical logits and selection rules give the same next token. A candidate may commit it only after verification and must preserve or reconstruct a related state for the next boundary. Accordingly, committed tokens and stopping decisions agree. This argument permits a weaker relation than bitwise state equality if that relation is closed under the remaining transitions and explains identical token and stop decisions.

Mathematical equivalence over real arithmetic does not establish equal floating-point transitions. Identical output tokens do not establish equal retained KV. Equal greedy outputs do not establish distributional equality under stochastic sampling. No claim extends to arbitrary software, kernels, batching or devices.

The executable [deterministic fixtures](../../tests/test_phase10_3_guarded.py) expose the distinction. The first token agrees, but a discarded speculative calculation writes a numerical residue. Both states share a cursor and even processing the same next token at width one keeps the residue. The next greedy decision then differs. Valid reconstruction starts from an independently established canonical boundary and uses the reference transition and reference selection to check each proposed token in sequence. Replaying an invalid prefix can reproduce a self-consistent but incorrect history. Archived Qwen crop comparisons and the SmolLM2 Dracula width-one mismatch demonstrate concrete versions of this mechanism. [Qwen diagnostics](numerical-divergence-analysis.md) · [Dracula investigation](../../docs/phase7-parity-investigation.md)

## Candidate decisions

| Design | State condition | Decision |
| --- | --- | --- |
| Canonical adaptive | Advance target at canonical width before commitment | Existing correctness baseline |
| Dual cache | Keep mutually independent canonical and speculative states, check every committed token with canonical | Analytical. Full serial canonical work remains on the commitment path. A second cache and speculative work add resource cost. |
| Checkpoint and replay | Save independent canonical numerical state and cursor, validate replay token-by-token, reject bad branches | Analytical. With no sound certificate, replay remains mandatory before streaming, and adds checkpointing or repeated prefill. |
| Margin guard | A sound bound must cover both the token decision and future cache state | Offline assessment only. Historical exact-tie flag misses a known failure. No fitted threshold is validated. |
| Width-invariant numerical execution | Restore all affected operations and retained state, including causal mask behavior | Research-only projection control. Rowwise Q/K/V with math SDPA tests an isolated mechanism without changing inference defaults. |

Rollback of a proposal restores the cursor and removes positions beyond the boundary. It cannot restore different values at positions that remain resident. A checkpoint needs the numerical tensors, cursor, pending token and associated scoring state, with independent backing storage or a proven immutability and copy-on-write contract. Keeping a tensor view into storage that the speculative path may mutate is insufficient. Cancellation and interruption can discard provisional states but cannot retract already streamed tokens. Consequently, a commitment delay is required until verification or a state certificate succeeds.

## Certification limits

For canonical logits z, candidate logits z′, and a valid uniform bound E on the absolute error, the top-two margin of either vector exceeding 2E establishes the same unique argmax. Near ties are inconclusive, exact ties require the fixed tie rule, and nonfinite values are outside this finite perturbation argument. An empirical maximum measured on archived rows is no substitute for E.

A candidate sound bound would need rounding and accumulation bounds for the actual backend and dtype, norms bounding the input and activation ranges, attention and normalization sensitivity over the admitted domain, and limits on residual and cache perturbation growth across layers and requests. The earliest observed projection difference provides a local sample rather than such a bound. Even a valid current-token certificate does not bound the perturbation of retained KV or certify future transitions. No useful deployable state certificate was derived. [Offline margin analysis](logit-margin-stability.md)

[Cost and memory model](guarded-verification-cost-model.md) · [Measurements and reproduction](guarded-verification-results.md)
