# Phase 10.2 controlled CUDA parity results

The frozen validation grid was fully accounted for. Fifteen paired cells completed at 2,048 input tokens. All 30 longer cells were initially rejected by the unchanged live memory gate. A fresh-process retry at 4,096 completed the cached arm and failed the mixed-width adaptive prefill admission check. There are no paired results at 4,096 or 8,064 tokens.

[Protocol and commands](controlled-protocol.md) · [Manifest](../../experiments/phase10/controlled/manifest.json) · [Cell ledger](../../experiments/phase10/controlled/cells.json) · [Metrics CSV](../../experiments/phase10/controlled/metrics.csv) · [Summary JSON](../../experiments/phase10/controlled/summary.json)

## Paired results at 2,048

The target was SmolLM2-360M at revision `f8027fd0eaeea54caa13c31d31b9fdc459c38b49`, using CUDA FP16 SDPA on the Windows RTX 2050 with driver 610.88. Five independently identified sources each ran three repetitions. Each method emitted 128 tokens. Exact parity is measured relative to the paired cached output.

| Method | Exact pairs | Wide decode coverage | Median TTFT (s) | Median tokens/s | Final KV backing (MiB, max) | Peak CUDA allocation (MiB, max) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cached | 15/15 | 0/15 | 1.293 | 14.01 | 84.961 | 1,400.707 |
| Canonical adaptive | 15/15 | 0/15 | 1.295 | 13.37 | 84.961 | 1,400.705 |
| Experimental mixed-width | 15/15 | 15/15 | 1.378 | 14.98 | 85.000 | 1,400.705 |

The final logical KV payload was 84.961 MiB at 2,175 resident positions in every inspected cache. Mixed-width backing capacity was up to one position larger after cropping. The maximum CUDA reservation was 1,472 MiB and maximum process working set was 2,416.434 MiB. The inspected logical cache was about 12.3% of measured target parameter storage.

Both adaptive paths accepted 615 of 5,169 proposed tokens (11.90%) over the 15 timing cells, with zero fallbacks. The mixed-width diagnostic replays recorded 126, 128, 119, 7, and 7 transactions that cropped provisional positions across natural, technical, code, repetitive, and low-overlap sources respectively. On the first repetitive and low-overlap cells, the cached continuation became constant after output index 15. Low-overlap describes the input fixture. The resulting repetitive continuation helps explain its high suffix-proposal acceptance.

Medians pool descriptive repeat observations from five sources and are not ratios of pair medians or a claim of general-purpose speedup. No inference about context-dependent throughput is available from a single admitted length.

## Numerical differences

All 128 prediction histories aligned in each of the five first-repeat diagnostics. The canonical path had zero differences in the full logit rows and sampled KV slices. The mixed-width arm first differed in both at absolute zero-based predictor position 2,048 for all five diagnostic cells. This is the first decode-block predictor after the final prefill score at position 2,047. The first wide decode forward had width four in those five cells.

The maximum mixed-width absolute sampled KV error was 0.205078125. The maximum relative infinity-norm discrepancy was 13.4296% over sampled KV slices. For aligned full logits the maximum absolute error was 0.449951171875 and the maximum relative error was 2.7400%. Relative error uses the matched reference slice or row magnitude. A zero denominator is omitted. These maxima need not come from the same position.

There was **no first mismatched output token** in any completed pair, including diagnostic cases where the cached minimum top-two margin was zero. No token-divergence replay was required. The onset aligns with the changed width. The experiment does not identify a particular SDPA kernel or establish that cache rollback or memory pressure caused the numerical differences. KV equality is limited to eight channels of head zero in each layer at the observed positions.

## Admission outcomes

| Input | Initially measured | Initially rejected | Required incremental device headroom incl. reserve | Initially observed free VRAM |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 15 | 0 | 858 MiB | See per-cell ledger |
| 4,096 | 0 | 15 | 1,930 MiB | 1,805.7 MiB |
| 8,064 | 0 | 15 | 5,372.938 MiB | 1,805.7 MiB |

A fresh process retried `natural:4096:0` with its original method order. With 2,571.7 MiB initially free after model loading, the cell passed the estimate. Cached decoding completed at a peak of 3,204.978 MiB allocated and 3,334 MiB reserved. The subsequent snapshot reported **0 MiB free**. The mixed-width adaptive prefill then failed its existing live memory check. The canonical arm did not start. The recovery record is linked to the original rejected cell and remains excluded from paired parity and timing summaries. The observed result limits this sequence on this host, while leaving other execution configurations untested. The 8,064-token estimate exceeds total device capacity, so the gate rejected it before generation.

```powershell
.\.venv-cuda\Scripts\python.exe -m benchmarks.long_context.phase10_2 --replay natural:4096:0
```

## Conclusions and next gate

Canonical greedy scheduling preserved exact output IDs in the measured 2,048-token workload, and mixed widths changed numerical state and scores there without changing token IDs. The experiment did not establish how parity, error magnitude, or throughput changes with increasing context because no longer pair completed. The next architecture validation needs a pinned checkpoint and tokenizer, a separate feasibility and runtime record, permission for any checkpoint acquisition, and a preflight that admits every paired arm. A controlled longer-context claim requires a configuration with sufficient measured headroom under this policy or a separately validated admission protocol. Phase 10.3 was not started.

![Eight panels covering parity, sampled numerical differences, memory, throughput, margin, and mixed-width coverage](../../experiments/phase10/controlled/controlled-parity.svg)
