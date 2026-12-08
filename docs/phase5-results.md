# Phase 5 retrieval benchmark results

On the RTX 2050, linear retrieval measured **1.02×–1.08× median paired speed** across the four lookahead lengths. Individual length-one comparisons ranged from **0.49× to 3.15×**. The strongest length-four case was code at **2.79×**. The tree reference measured **0.70×–0.72×** across lengths.

## Correctness and setup

| Check | Result |
| --- | --- |
| Offline tests | 62 passed, 0 failed, 0 skipped |
| Pinned CPU BF16 | Linear and tree-reference greedy parity, plus same-seed stochastic fallback parity |
| Pinned CUDA FP16 | The same target-only checks passed before loading the neural draft |
| CUDA sweep | 420/420 measured runs matched cached target token IDs |
| Published Phase 5 CI | Windows and Ubuntu passed |

The sweep used SmolLM2-360M as target and SmolLM2-135M for the neural comparison, with PyTorch 2.11.0+cu128 and Transformers 5.6.2. Both models stayed resident during the timed comparison. Each arm ran one warmup and three measured repetitions per prompt across 10 synthetic workloads. Each run generated eight tokens with EOS disabled for timing. The long CUDA prompt contained 512 input tokens. [Benchmark commands and protocol](phase5-benchmarking.md) · [Phase 5 CI](https://github.com/SivaPanyam/SpecForge/actions/runs/48066530178)

## Full CUDA comparison

| Method | Lookahead | Hit rate | Accepted per round | Tokens/s | Paired speedup | Lookup ms | Verification ms | Peak allocated MiB | Index KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cached target | — | — | — | 6.01 | 1.00× | — | — | 1039.4 | — |
| Neural speculation | 1 | — | 0.83 | 4.93 | 0.83× | — | 730.15 | 1050.3 | — |
| Neural speculation | 2 | — | 1.36 | 4.55 | 0.77× | — | 540.18 | 1050.3 | — |
| Neural speculation | 4 | — | 2.00 | 3.96 | 0.72× | — | 396.45 | 1050.3 | — |
| Neural speculation | 8 | — | 2.83 | 3.07 | 0.52× | — | 307.27 | 1050.3 | — |
| Linear retrieval | 1 | 46.4% | 0.17 | 5.85 | 1.08× | 3.53 | 1188.86 | 1039.4 | 26.5 |
| Linear retrieval | 2 | 43.9% | 0.23 | 6.14 | 1.06× | 2.99 | 1142.89 | 1039.4 | 26.5 |
| Linear retrieval | 4 | 43.9% | 0.24 | 6.06 | 1.05× | 3.51 | 1138.20 | 1039.4 | 26.5 |
| Linear retrieval | 8 | 43.1% | 0.26 | 6.14 | 1.02× | 2.97 | 1110.33 | 1039.4 | 26.5 |
| Tree reference | 1 | 46.4% | 0.17 | 4.31 | 0.72× | 2.91 | 1608.00 | 1039.4 | 26.5 |
| Tree reference | 2 | 43.9% | 0.23 | 4.28 | 0.72× | 3.04 | 1677.90 | 1039.4 | 26.5 |
| Tree reference | 4 | 43.1% | 0.26 | 4.32 | 0.70× | 3.07 | 1651.82 | 1039.4 | 26.5 |
| Tree reference | 8 | 42.2% | 0.28 | 4.33 | 0.70× | 3.12 | 1680.99 | 1039.4 | 26.5 |
| Forced miss | — | 0.0% | 0.00 | 5.99 | 0.97× | 0.14 | 1160.50 | 1039.4 | 26.5 |

Speedup is the median of cached latency divided by method latency within each matched pair. Tokens/s is the median per run. Lookup and verification are summed across rounds per run, then reported as medians. Neural verification counts target block forwards after prefill. Retrieval verification includes scoring and greedy decisions. The tree reference also replays the accepted path, and forced-miss verification consists of cached target steps.

## What changed by workload

These are the length-four linear retrieval results. Each row represents three measured pairs.

| Workload | Input tokens | Hit rate | Accepted per round | Tokens/s | Paired speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Repetition | 6 | 0.0% | 0.00 | 4.63 | 0.82× |
| Common | 4 | 42.9% | 0.14 | 3.76 | 1.08× |
| Unseen | 13 | 28.6% | 0.14 | 6.14 | 1.09× |
| Code | 7 | 100.0% | 3.50 | 18.08 | 2.79× |
| Short | 1 | 37.5% | 0.00 | 5.49 | 0.85× |
| Long | 512 | 75.0% | 1.25 | 9.86 | 1.77× |
| No match | 8 | 42.9% | 0.14 | 6.24 | 1.09× |
| Ambiguous | 5 | 37.5% | 0.00 | 6.13 | 0.95× |
| Multiple documents | 1 | 75.0% | 0.00 | 5.90 | 0.97× |
| Boundary | 5 | 57.1% | 0.14 | 7.96 | 1.17× |

The code fixture accepted **3.50 tokens per round** at a 100% hit rate. The multiple-document fixture had a 75% hit rate and accepted **zero**, illustrating why agreement matters when judging a lookup's value. The held-out duplicate screen excluded the repetitive build fixture, so the repetition workload recorded zero hits. The prompt named “No match” could still match short suffixes later in decoding. The forced-miss arm had zero hits by construction.

At length four, linear retrieval moved median time to first token from **178 ms to 310 ms** and increased median target positions from **12.5 to 23.5**, with eight median target calls in both paths. The tree reference reached **394 ms**, 37.5 median target positions, and 11.5 median calls. Lookup took only a few milliseconds per request. The extra target work and the number of accepted tokens mattered more for these fixtures.

## Memory, index size, and limits

| CUDA-session index probe | Indexed tokens | Serialized bytes | Estimated index RAM | Build time | 200 lookups | Hits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Small | 54 | 3,820 | 3.93 KiB | 3.07 s | 27.4 ms | 60 |
| Large | 1,046 | 26,107 | 26.48 KiB | 2.22 s | 50.0 ms | 140 |

The generation sweep used the larger index. Estimated retained index RAM covers the arrays, a manifest-size proxy and the boundary list. Peak host working set for the benchmark process was **2,741.7 MiB**. Peak PyTorch CUDA allocation was **1,050.3 MiB**, peak reservation was **1,142.0 MiB**, and minimum observed free VRAM was **2,135.7 MiB**. Model loading took **4.52 s** for the target and **1.26 s** for the draft, outside the timed decoding loop.

The workloads are small synthetic fixtures on one GPU. The results characterize this model pair, runtime, and workload mix. The tree timings cover the branch-by-branch reference, and stochastic validation covers cached fallback. [Provenance policy](retrieval-provenance.md) · [Decoder design](rest-decoding.md)

The underlying runs are stored locally in `results/phase5-cuda.json`, `results/phase5-cuda.summary.json`, and `results/phase5-cpu.json`. [Project validation record](../PROJECT_STATE.md#phase-5--rest-retrieval)
