# Phase 10.4 cache-dominance results

**Experimentally demonstrated.** On an RTX 2050 with the pinned dense FP16 SmolLM2-135M resident on CUDA, a batch of 32 distinct natural prompts reached 365 occupied positions per row. Physical and logical cache both reached **269,107,200 bytes**, against **269,030,016 bytes** of unique parameter backing on the same device. The ratio was **1.000287**. At the same condition before decode the ratio was 0.981103. With 384 prompt positions the prefill ratio was 1.052357. One emitted token remains pending at the end of each eight-token continuation. The result applies to this aggregate batch and its fixed greedy schedule.

[Model selection](phase10-4-model-selection.md) · [Memory analysis](phase10-4-memory-analysis.md) · [Frozen manifest](../../experiments/phase10/cache-dominance-feasibility-v1/manifest.json) · [Measurements](../../experiments/phase10/cache-dominance-feasibility-v1/summary.json)

## Context sweep

| Inputs per row | Occupied per row | Physical KV bytes | Occupied KV / weight | Peak allocated MiB | Peak reserved MiB | Minimum sampled free MiB | Prefill s | TTFT s | Decode tokens/s, aggregate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 39 | 28,753,920 | 0.106880 | 386.2 | 438.0 | 2823.7 | 2.012 | 2.061 | 139.4 |
| 128 | 135 | 99,532,800 | 0.369969 | 745.8 | 870.0 | 2391.7 | 0.630 | 0.654 | 138.0 |
| 256 | 263 | 193,904,640 | 0.720755 | 1221.8 | 1528.0 | 1733.7 | 0.771 | 0.789 | 170.6 |
| 358 | 365 | 269,107,200 | 1.000287 | 1609.9 | 2172.0 | 1089.7 | 1.282 | 1.296 | 153.6 |
| 384 | 391 | 288,276,480 | 1.071540 | 1708.4 | 2360.0 | 901.7 | 1.390 | 1.406 | 137.9 |


At 512 inputs the full-prefill estimate plus reserve required 3,551,788,056 bytes incremental, with 3,118,150,452 bytes free. The configuration was rejected before prefill, a shortfall of 433,637,604 bytes at that admission point. The largest completed prompt in this sweep was 384. Cold loading took 2.350 s and peaked at 1,302,679,552 bytes process working set. The largest process working set in the published run was 1,912,582,144 bytes. Windows private bytes and endpoint free memory are recorded separately. The 32-input operator trace observed math SDPA. Timing is descriptive and includes one profiled smoke and cold initialization.

## Preliminary numerical checks

Fresh width-one cache repetitions matched both original output digests at 128 and 384 inputs. The width-five retained-state control runs a pending token and four provisional tokens in one forward, then crops the four provisional positions. It matched 31/32 rows at each length, including at 384 inputs where the cache was already dominant. The first mismatch for each condition is retained in the summary using zero-based row and output indices. This isolated control differs from the production adaptive engine, which accepts a single request per cache. Batched canonical adaptive parity remains unevaluated.

| 384-input prefill method | Exact continuations | Final prefill logit max abs difference | Peak allocated MiB |
| --- | ---: | ---: | ---: |
| last-logit | 32/32 | 0 | 1088.7 |
| chunk-128 | 32/32 | 0.1484375 | 645.9 |
| chunk-256 | 32/32 | 0.1640625 | 727.3 |
| chunk-512 | 32/32 | 0 | 1088.7 |
| chunk-1024 | 32/32 | 0 | 1088.7 |


The 512 and 1,024 chunk caps each run one 384-token chunk. Both smaller chunks changed prefill logits despite matching all eight-token continuations. These controls leave the admission policy and full-prefill reference in place.

## Reproduction

Run from the repository root with the verified local weights and archived Gutenberg plaintext edition identified by the manifest.

```powershell
$env:HF_HUB_OFFLINE='1'
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase10_4 --checkpoint models/tokenizers/SmolLM2-135M --output results/phase10-cache-dominance-reproduction
.\.venv-phase9\Scripts\python.exe -m unittest discover -s tests -q
.\.venv-phase9\Scripts\python.exe scripts/check_release.py --local
```

The run excludes generated IDs from public artifacts. Checkpoint weights and corpus bytes stay in ignored local storage. The public summary records digests, input identity, admission decisions, scope, storage and comparison results.

## Independent diagnostic replay

The second process reproduced the 365-position crossover and the original reference output digests for all admitted sweep contexts. Diagnostic arms compared the full vocabulary only while predictions shared the same prior emitted history.

| Input positions | Aligned predictors | Largest aligned full-logit error | First mismatch (row, output index) | Error at mismatch | Cached top-two margin |
| ---: | ---: | ---: | --- | ---: | ---: |
| 128 | 253 | 0.09375 | 11, 4 | 0.029296875 | 0 |
| 384 | 251 | 0.1328125 | 2, 2 | 0.03515625 | 0.0078125 |

The sampled layer-zero key and value differences were both zero for the first retained decode position at each length. This measurement covers one layer and position. It leaves deeper and later KV differences open.

## Acceptance

| Gate | Outcome |
| --- | --- |
| A · Analytical feasibility | Passed. Candidate geometry, native limits, and corresponding memory domains are inventoried. |
| B · Runtime feasibility | Passed for the pinned dense CUDA FP16 checkpoint and the cached smoke. Batched canonical adaptive smoke remains open. |
| C · Cache-dominance feasibility | Passed. Two processes measured occupied KV backing above same-device weight backing. |
| D · Preliminary numerical evaluation | Partial. Cached repeats, experimental widths and aligned diagnostics ran. A batched canonical adaptive comparison remains open. |
| E · Research publication | Research artifacts, reproducibility commands, and manuscript update included in the Phase 10.4 change. |

[Phase 10.5 entry requirements](phase10-5-entry-requirements.md)
