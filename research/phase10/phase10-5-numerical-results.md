# Phase 10.5 numerical results

| Inputs | Canonical rows / whole batches | Mixed rows / whole batches | Unique mixed failing cohort-row pairs |
| ---: | --- | --- | ---: |
| 128 | 192/192  |  6/6 | 174/192  |  0/6 | 6 |
| 256 | 192/192  |  6/6 | 177/192  |  0/6 | 5 |
| 358 | 192/192  |  6/6 | 174/192  |  0/6 | 6 |
| 364 | 192/192  |  6/6 | 186/192  |  3/6 | 2 |
| 365 | 192/192  |  6/6 | 183/192  |  0/6 | 3 |
| 384 | 192/192  |  6/6 | 177/192  |  0/6 | 5 |

## Extended generation and fixed-context batch controls

| Tier | Inputs | Batch | Budget | Canonical exact rows | Mixed exact rows | Prefill occupied ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| extended | 128 | 32 | 32 | 32 | 25 | 0.350786 |
| extended | 128 | 32 | 64 | 32 | 25 | 0.350786 |
| extended | 384 | 32 | 32 | 32 | 27 | 1.052357 |
| extended | 384 | 32 | 64 | 32 | 27 | 1.052357 |
| batch-control | 384 | 8 | 16 | 8 | 8 | 0.263089 |
| batch-control | 384 | 16 | 16 | 16 | 14 | 0.526178 |
| batch-control | 384 | 24 | 16 | 24 | 23 | 0.789267 |

### Matched aggregate prefill occupancy

| Batch | Inputs | Cached outcome and occupied ratio | Canonical exact rows | Mixed exact rows |
| ---: | ---: | --- | ---: | ---: |
| 16 | 768 | 1.052357 | 16 | 15 |
| 24 | 512 | 1.052357 | 24 | 24 |
| 32 | 384 | 1.052357 | 32 | 32 |
| 8 | 1536 | rejected; 988,925,132 byte GPU shortfall | rejected | rejected |

[Matched-occupancy records](../../experiments/phase10/cache-dominated-parity-v1/matched-occupancy.json)


## Aligned replay

The first changed greedy decision is included because its prior token history is aligned; later predictions for that row are excluded. Retained KV is sampled across all layers, at one head and eight channels for the retained predecessor. A zero sample leaves unsampled state unconstrained. The margin test uses the strict bound from the protocol.

| Diagnostic arm | Aligned predictors | Certified | Largest full-logit error | Largest sampled KV error | Changed aligned decisions |
| --- | ---: | ---: | ---: | ---: | ---: |
| diagnostic-0-32-128-16-0/canonical | 512 | 495 | 0 | 0 | 0 |
| diagnostic-0-32-128-16-0/mixed | 449 | 417 | 0.65039062 | 0.1796875 | 5 |
| diagnostic-0-32-364-16-0/canonical | 512 | 502 | 0 | 0 | 0 |
| diagnostic-0-32-364-16-0/mixed | 512 | 475 | 0.1171875 | 0.041015625 | 0 |
| diagnostic-0-32-365-16-0/canonical | 512 | 505 | 0 | 0 | 0 |
| diagnostic-0-32-365-16-0/mixed | 484 | 452 | 0.14135742 | 0.05078125 | 2 |
| diagnostic-0-32-384-16-0/canonical | 512 | 499 | 0 | 0 | 0 |
| diagnostic-0-32-384-16-0/mixed | 479 | 448 | 0.15625 | 0.061035156 | 3 |
| diagnostic-1-32-128-16-0/canonical | 512 | 504 | 0 | 0 | 0 |
| diagnostic-1-32-128-16-0/mixed | 499 | 471 | 0.15625 | 0.022949219 | 1 |
| diagnostic-1-32-364-16-0/canonical | 512 | 507 | 0 | 0 | 0 |
| diagnostic-1-32-364-16-0/mixed | 498 | 467 | 1.1132812 | 0.12890625 | 2 |
| diagnostic-1-32-365-16-0/canonical | 512 | 508 | 0 | 0 | 0 |
| diagnostic-1-32-365-16-0/mixed | 498 | 470 | 0.1640625 | 0.0625 | 1 |
| diagnostic-1-32-384-16-0/canonical | 512 | 502 | 0 | 0 | 0 |
| diagnostic-1-32-384-16-0/mixed | 497 | 458 | 0.3984375 | 0.1328125 | 2 |

## Alternating-width follow-up

- 128 inputs: maximum aligned error 0.56640625 during wide execution and 0.296875 on later width-one transitions. First changed aligned output index: 1.
- 358 inputs: maximum aligned error 0.09375 during wide execution and 0.109375 on later width-one transitions. First changed aligned output index: 2.
- 384 inputs: maximum aligned error 0.087890625 during wide execution and 0.1875 on later width-one transitions. First changed aligned output index: 1.

[Alternating-width evidence](../../experiments/phase10/cache-dominated-parity-v1/width-one-followup.json)

At 364 inputs in cohort 1, an aligned changed decision occurred at output index 15 during a width-one forward, with the reference cache ratio already 1.038654 after earlier wide forwards. Prefill had started below crossover at 0.997546. This demonstrates a delayed width-one mismatch in a run that traversed the crossover. The condition changed sequence position and numerical history alongside residency.

Across the eight diagnostic cells, the mixed arm certified 3,658 of 3,916 aligned predictors. Its maximum aligned error was 1.11328125 and maximum sampled KV error was 0.1796875. All 24 diagnostic arm output digests matched their corresponding primary repetition. Canonical aligned full logits and sampled KV matched exactly at all 4,096 checked predictors. The strict margin rule can leave exact ties uncertified even when scores match.

All mismatch indices are zero-based. Differences across contexts are descriptive, and deterministic repetitions are correlated. The width-one follow-up intentionally changes the schedule and remains separate from the primary comparison.

[Aligned diagnostics](../../experiments/phase10/cache-dominated-parity-v1/numerical-diagnostics.json)  |  [Per-cell evidence](../../experiments/phase10/cache-dominated-parity-v1/cells.json)

[Numerical figures](../../experiments/phase10/cache-dominated-parity-v1/numerical-panels.svg)
