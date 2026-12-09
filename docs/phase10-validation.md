# Phase 10.1 infrastructure validation

The paired smoke uses the pinned SmolLM2-360M checkpoint `f8027fd0eaeea54caa13c31d31b9fdc459c38b49`, the retained Gutenberg 345 edition, greedy decoding with EOS disabled, a 16-token output budget, one repetition per cell, and a four-token fixed history-tail proposal. CUDA used the RTX 2050 with FP16 SDPA. CPU used BF16 SDPA. Both used Python 3.12, Transformers 5.6.2 and PyTorch 2.11.0 with their respective CPU and CUDA builds. Four predictor rows were sampled per method after a separate timing pass. Timing is descriptive for an infrastructure check. [Commands](long-context-benchmarking.md)

The preliminary CPU run at 64 inputs matched all token IDs and observed a sampled mixed-width difference. Its queued 1,024-input case was interrupted to avoid overlap with the final GPU run. The record remains local. The final smoke prioritizes distinct CPU and GPU validation workloads and does not treat either as the Phase 10.2 sweep.

At 1,024 inputs on CUDA, the final cache held 1,039 positions and its logical payload agreed exactly with the formula. The mixed-width path retained storage for one additional position after crop. At the first sampled mixed-width KV difference, predictor position 1,024, the largest sampled absolute difference across layers and key/value slices was 0.00439453125. At position 1,026, a sampled top-two logit difference also appeared. Every generated token still matched the cached baseline in that cell. The canonical trace showed no sampled difference. These are sampled observations over four predictors and eight channels in one KV head per layer.

Longer history, greater memory pressure, and different kernels remain separate variables. This smoke used 690.12 MiB of measured target parameter storage. Even the longer CUDA canonical cache was under 6% of that same-device weight storage. The analytical Llama 3.1 profile describes a future cache-dominated regime. [Feasibility and estimates](phase10-model-feasibility.md)

## Completed smoke cells

| Runtime | Input | Cached positions | Logical KV MiB | Canonical storage MiB | Mixed storage MiB | First sampled mixed difference | Peak CUDA allocated / reserved MiB | Peak host working set MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| CPU BF16 | 64 | 79 | 3.086 | 3.086 | 3.125 | 65 | — / — | 1064.473 |
| CPU BF16 | 256 | 271 | 10.586 | 10.586 | 10.625 | 256 | — / — | 1100.340 |
| CUDA FP16 | 64 | 79 | 3.086 | 3.086 | 3.125 | 64 | 721.076 / 754.000 | 2333.496 |
| CUDA FP16 | 1024 | 1039 | 40.586 | 40.586 | 40.625 | 1024 | 917.542 / 1052.000 | 2391.555 |

Both adaptive arms matched all 16 cached-reference token IDs in each cell. The mixed arm executed wider decode forwards in all four cells. The canonical arm had no sampled KV or top-two logit differences. The logical payloads matched theory for every method. CPU and CUDA each use one source cluster, so these measurements carry no confidence interval.

The baseline passed 99 tests. The expanded suite passed 111 tests with zero failures or skips. The first targeted suite exposed a Windows sandbox hard-link failure under the temp path. Windows now uses its exclusive rename semantics, and POSIX keeps exclusive hard-link publication. GitHub Actions passed Windows, Ubuntu and the manuscript build at implementation commit `ed306dc`. [CI](https://github.com/SivaPanyam/SpecForge/actions/runs/48282996856)

[CPU manifest](../experiments/phase10/manifests/smoke-cpu.json) · [CPU summary](../experiments/phase10/summaries/smoke-cpu.json) · [CUDA manifest](../experiments/phase10/manifests/smoke-cuda.json) · [CUDA summary](../experiments/phase10/summaries/smoke-cuda.json)
