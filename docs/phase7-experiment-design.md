# Phase 7 experiment design

The [frozen manifest](../experiments/phase7/manifest.json) was written before the first Phase 7 GPU benchmark. Its SHA-256 is `8cb49c2e3b4e34bf1ed4d2f24122ec3155bcb1d00bd6af8478efc5ff1eb92673`. The timestamp in the file records the local freeze in UTC. The Phase 6 controller and pinned model pair are reused. The primary endpoint is the median paired latency ratio against cached target-only decoding.

| Question | Planned comparison | Null reference |
| --- | --- | --- |
| RQ1 · Workload and budget | Fixed length-four retrieval versus cached across the stratified primary grid. Neural lengths and tree reference are secondary comparisons on selected cases. | Median paired ratio equals 1.0 |
| RQ2 · Retrieval behavior | Rank association of accepted tokens per round, hit rate, and verification time with paired speedup for B7 | Rank association equals 0 |
| RQ3 · Adaptive benefit | Default adaptive versus cached, plus a paired cached/linear hindsight oracle | Median paired ratio equals 1.0; median regret equals 0 |
| RQ4 · Policy changes | No-hysteresis and no-soft-cap ablations versus the default on shared pairs. Examine entry cost and signed prediction error separately. | Median paired ratio versus default equals 1.0 |
| RQ5 · Latency and resource cost | Compare TTFT, elapsed generation, throughput and allocated/reserved memory under common residency | Descriptive comparison |
| RQ6 · Corpus mismatch | Compare B7 on external, controlled high-overlap and low-overlap conditions. Probe prompt-only on two fixtures. | Exploratory; estimates confound corpus condition with workload |

The primary arms are B0 cached, B7 fixed linear length four, B10 adaptive, and B11 adaptive with hysteresis disabled. Five measured repetitions and one warmup are used per fixed-budget cell. B12 removes the extra soft memory cap while retaining hard admission. B13 and the other unexecuted ablations are listed in the manifest. The partial factorial covers all four prespecified contexts and budgets across eight prompts. A separate natural-EOS check uses two prompts, three methods, and one repetition each. Fixed budgets use greedy generation with EOS disabled.

## Provenance and grouping

| Source | Partition | Use |
| --- | --- | --- |
| Project Gutenberg #1342, Pride and Prejudice | Build | First 6000 words of the delimited body, divided into six source slices |
| Project Gutenberg #84, Frankenstein | Calibration | Separate 32- and 512-token windows for online calibration |
| Project Gutenberg #11, Alice's Adventures in Wonderland | Validation | CPU smoke input; production thresholds carried forward unchanged |
| Project Gutenberg #1661, The Adventures of Sherlock Holmes | Test | Two continuation windows |
| Project Gutenberg #345, Dracula | Test | Two continuation windows |
| SpecForge MIT fixtures | Test | Code, mathematics, repetition, and technical low overlap |

All five Gutenberg editions are labeled public domain in the United States. The manifest pins their exact downloaded bytes via SHA-256 and gives the edition URL. The splits use separate works. Model pretraining overlap is unknown. Source bytes and derived token fixtures remain local. [Gutenberg license](https://www.gutenberg.org/policy/license.html) · [#1342](https://www.gutenberg.org/ebooks/1342) · [#84](https://www.gutenberg.org/ebooks/84) · [#11](https://www.gutenberg.org/ebooks/11) · [#1661](https://www.gutenberg.org/ebooks/1661) · [#345](https://www.gutenberg.org/ebooks/345)

The external corpus is fixed independently of evaluation outputs. Held-out excerpts and their following source tokens participate in exact-hash and word-trigram near-duplicate screening at Jaccard 0.8. Only build slices contribute tokens. The experimental controls use a small independent synthetic code/pattern corpus and a separate symbols-only low-overlap corpus. The prompt-only arm builds its index from each committed input before timing. It is a distinct diagnostic. Code and math are controlled fixtures, and no task-quality or real-world code benchmark is claimed.

Each source document defines an independent bootstrap cluster, including both windows from the same book. The fixed-budget test has six source clusters. The analysis resamples whole sources with replacement, pooling the contained matched repetitions and calculating the trial median. It uses 5000 draws with seed 702. Intervals are marginal and unadjusted. With few clusters they are exploratory, especially for the secondary methods and strata. A single source produces no interval.

Parity, equal fixed output budget, finite elapsed time, and allocation ceiling are eligibility checks. A failed record remains in the archive, including exact output divergence position when available. Estimation uses valid paired records only. A missing record remains missing. Hardware phases run sequentially with a 256 MiB reserve, a 3 GiB observed allocation ceiling, and a two-hour cap for the GPU invocation. The resource estimates were 90,000 target positions, 18,000 target forwards, 4,000 draft forwards, 64 MiB of artifacts and 55 minutes for the selected grid. Both checkpoints stay resident across the paired comparisons.
