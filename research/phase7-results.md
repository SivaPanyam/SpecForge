# Phase 7 · Paired decoding evaluation

Phase 7 evaluates cached, neural, retrieval and adaptive decoding with fixed model weights and measured runtime conditions. The protocol was frozen locally before GPU evaluation. The run identity is SHA-256 `8cb49c2e3b4e34bf1ed4d2f24122ec3155bcb1d00bd6af8478efc5ff1eb92673`. [Manifest](../experiments/phase7/manifest.json) · [Experiment design](../docs/phase7-experiment-design.md) · [Reproduction](../docs/phase7-reproduction.md)

## Questions and protocol

The primary question was whether length-four linear retrieval, default adaptive decoding, or adaptive decoding without hysteresis reduced latency relative to cached target decoding. We expected retrieval gains to depend on accepted tokens and expected short budgets to make adaptive entry and decision costs harder to recover. The null paired speedup reference was 1.0×. Augmented analyses cover fixed neural and retrieval lookahead lengths, a selected tree reference, soft memory admission, prompt-only retrieval, prediction error, and hindsight regret.

The frozen test comprises eight prompts and six source clusters. Four prompts come from two public-domain Gutenberg works. The other four are independent MIT-licensed controlled fixtures. The external retrieval index comes from a third work. Calibration and validation come from two further works. The manifest records source editions and content hashes, fixed offsets and token lengths, and exact index digests. Prompt offsets identify token windows in delimited source bodies. EOS-disabled comparisons use 32, 128, 512 and 1,024 input tokens with output budgets of 16, 32, 64 and 128, in the specific stratified combinations listed in the manifest. A separate natural-EOS check uses two prompts.

Five paired repetitions and one warmup are scheduled per fixed-budget cell. Each block uses randomized deterministic method order and the same cached baseline, prompt, sampling configuration and model residency. The principal comparison uses both model weights resident. Every published speedup is gated on exact greedy token-ID parity, valid timing, equal fixed output budget and the measured allocation ceiling.

Speedups are per-request paired ratios. The main estimate is their median. The published summary also contains arithmetic and geometric means, median latency differences, TTFT, throughput and memory peaks. Percentile intervals use 5,000 resamples of original source-document clusters with seed 702. Several independent contexts from a work share its cluster. These marginal intervals do not adjust for multiple comparisons. The oracle picks the faster cached or fixed linear length-four elapsed time within each eligible primary block after the run.

## Execution and correctness

The RTX 2050 had 4,096 MiB of VRAM and used Windows, driver 610.88, Python 3.12.10, PyTorch 2.11.0+cu128, Transformers 5.6.2 and FP16. Both pinned SmolLM2 models passed their local weight-hash checks. The run recorded all **50/50 planned blocks**, including eight warmups and two natural-EOS blocks. Total CUDA invocation time was 32.1 minutes. Calibration took 244.3 seconds across the three conditions. Model loading and index setup were outside timed requests.

**263 of 270 fixed-budget measured arm runs passed the exact token gate.** All fixed arms passed. Default adaptive passed 36/40 and adaptive without hysteresis passed 37/40. All seven failures occurred on the 1,024-input, 128-output Dracula case at output index 66 (the 67th token). One additional mismatch occurred during warmup. The seven measured divergences are preserved in the raw records and excluded from speedup estimates. All six natural-EOS arm runs matched, and all six reached their budget before EOS. This natural-EOS probe did not observe a model-triggered stop.

## Statistical results

| Method | Valid pairs | Sources | Median tokens/s | Median speedup | 95% interval | Median latency ms | Peak allocated MiB |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| B0 Cached | 40/40 | 6 | 6.47 | 1.000× | [1.000, 1.000] | 4083.5 | 1175.1 |
| B1 Neural 1 | 10/10 | 2 | 6.23 | 0.906× | [0.902, 0.960] | 2568.1 | 975.7 |
| B2 Neural 2 | 10/10 | 2 | 6.02 | 0.906× | [0.878, 0.935] | 2661.5 | 975.7 |
| B3 Neural 4 | 15/15 | 3 | 4.75 | 0.711× | [0.677, 0.748] | 4562.8 | 990.1 |
| B4 Neural 8 | 10/10 | 2 | 4.05 | 0.606× | [0.449, 0.709] | 4092.0 | 976.0 |
| B5 Linear 1 | 10/10 | 2 | 7.32 | 1.064× | [0.759, 1.068] | 2185.2 | 974.9 |
| B6 Linear 2 | 10/10 | 2 | 6.93 | 1.072× | [0.926, 1.150] | 2342.1 | 974.9 |
| B7 Linear 4 | 40/40 | 6 | 7.20 | 1.080× | [1.017, 1.422] | 4140.6 | 1175.1 |
| B8 Linear 8 | 10/10 | 2 | 7.29 | 1.164× | [0.902, 1.212] | 2240.5 | 974.9 |
| B9 Tree reference 4 | 10/10 | 2 | 4.00 | 0.626× | [0.273, 0.943] | 5864.9 | 974.9 |
| B10 Adaptive | 36/40 | 6 | 6.33 | 1.001× | [0.950, 1.024] | 3323.3 | 1175.1 |
| B11 Adaptive no hysteresis | 37/40 | 6 | 6.73 | 1.020× | [0.958, 1.170] | 4402.5 | 1175.1 |
| B12 Adaptive no soft cap | 15/15 | 3 | 6.85 | 1.004× | [0.846, 1.037] | 3194.3 | 987.3 |
| B13 Adaptive validation tuned | Not run | — | — | — | — | — | — |
| B14 Prompt only linear 4 | 10/10 | 2 | 16.37 | 2.789× | [2.637, 3.429] | 977.6 | 1175.1 |

Fixed length-four retrieval measured **1.080×** (95% interval **[1.017, 1.422]**) in the combined workload. On the external-index subset its median dropped to **1.051× [0.972, 1.200]** over 25 pairs and three sources. The synthetic high-overlap subset reached **1.878× [1.086, 3.357]** over 10 pairs from two sources. The five low-overlap pairs from one source gave **0.973×**. The interval is unavailable for a one-source subgroup. The prompt-only arm reached **2.789×** over two synthetic requests repeated five times. These probes use shared or repetitive prompt content and support a controlled comparison only. The paired-ratio medians differ from ratios of median latencies because they preserve pairing.

For B7, descriptive Spearman correlations with speedup were **0.689** for accepted tokens per retrieval round, **0.516** for hit rate, and **−0.338** for verification time. These associations pool repeat timings and do not establish independent correlation estimates. Acceptance tracked gains more closely than hits in this data.

Fixed neural lengths had median ratios between **0.606× and 0.906×** on their selected cells. The tree reference measured **0.626×** on two sources. Default adaptive beat cached at the median on the 512-token Holmes case (**1.141×**) and lost on short Holmes (**0.904×**), math (**0.916×**) and low overlap (**0.946×**). The workload matrix is stratified rather than factorial. Context, task and output budget can vary together.

Across measured arm runs the maximum allocated GPU memory was **1175.1 MiB**, maximum reservation was **1396.0 MiB**, and process peak host working set was **2413.9 MiB**. Process working-set and CUDA reservation metrics retain earlier allocator history. The baseline used the same dual-model residency as the comparison arms.

![Paired speedup and source-cluster confidence intervals](../experiments/phase7/figures/02-paired-speedup.png)

## Adaptive regret and ablations

On the **36** complete primary blocks, median elapsed times were **2,670.9 ms** for the paired oracle, **3,584.7 ms** for cached, and **3,323.3 ms** for default adaptive. Median adaptive regret was **13.28%** (95% interval **[7.58%, 35.96%]**), versus **8.47%** for cached and **8.55%** for adaptive without hysteresis. The dominant planned strategy matched the faster fixed family in **14/36** blocks, and measured adaptive latency matched or beat the oracle in **3/36**. It was slower than cached in **18/36**, and stayed away from retrieval on 15 blocks where fixed retrieval was faster. Two switched requests showed no observed gain over cached. These comparisons are descriptive and omit blocks with invalid output in any primary arm.

Among valid fixed-budget default adaptive trials, the controller selected cached on **682/1,039 rounds**, switched methods **96** times, and recorded **124** fallbacks. Median controller overhead was **49.98 ms/request**. Median absolute predicted-round error was **13.70 ms**, with mean signed bias **−8.81 ms** (predicted minus observed). Cached predictions were less accurate than retrieval predictions when aggregated across adaptive variants. Timing bias, hysteresis and poor acceptance all remain plausible contributors to missed opportunities, and the experiment does not isolate their causal shares.

On the 36 pairs valid for both B10 and B11, removing hysteresis measured **1.022× [1.004, 1.091]** relative to default adaptive. This interval applies only to shared valid trials. Both configurations had parity failures. Removing the extra soft memory cap measured **1.027× [0.993, 1.041]** versus default on 15 shared pairs. The hard ceiling remained in force. The validation-tuned variant, alternative hysteresis thresholds, acceptance-history, context-bucket, transition-estimate and telemetry ablations, matched index-volume comparison, and matched external-versus-prompt-only experiment remain unmeasured in this grid. The prompt-only evaluations used the repetition and technical fixtures, whose other indexes were synthetic controls.

## Threats to validity

The sample has six held-out source clusters, one model pair, one GPU and one process-residency setup. Secondary arms use as few as two sources. Repeated timing samples chiefly estimate local variability, and the bootstrap cannot create independent source diversity. Fixed-budget throughput does not establish long-form task quality. Pretraining overlap for Gutenberg works was not established. The corpus-size and condition comparisons do not causally isolate corpus scale. For adaptive performance, the correctness gate removes mostly long-context failures, so the valid-run estimate is conditional and can differ from an unconditional deployment result.

## Figures and artifacts

- [Throughput](../experiments/phase7/figures/01-throughput.png) · [Paired confidence intervals](../experiments/phase7/figures/02-paired-speedup.png) · [Context](../experiments/phase7/figures/03-context.png) · [Budget](../experiments/phase7/figures/04-budget.png)
- [Retrieval acceptance](../experiments/phase7/figures/05-retrieval-acceptance.png) · [Neural costs](../experiments/phase7/figures/06-neural-costs.png) · [Strategy selections](../experiments/phase7/figures/07-selections.png) · [Prediction error](../experiments/phase7/figures/08-predictions.png)
- [GPU memory](../experiments/phase7/figures/09-memory.png) · [Ablations](../experiments/phase7/figures/10-ablations.png) · [Oracle regret](../experiments/phase7/figures/11-oracle-regret.png)
- [Machine-readable summary](../experiments/phase7/summary.json) · [CUDA setup](../experiments/phase7/cuda-setup.json) · [Artifact checksums](../experiments/phase7/checksums.json)

The raw paired blocks, ledger, output IDs, and diagnosed replay stay under `results/phase7-v1/`. Dataset bytes stay under `data/phase7/`. The repository publishes the frozen metadata, calibration snapshots, aggregate analysis, and figures.

## Divergence replay and phase gate

The BF16 CPU validation block passed 4/4 arms. The offline suite retains the stochastic distribution checks and all Phase 6 transition tests. The GPU replay reproduced the archived adaptive mismatch at output index 66 while confirming the same preceding tokens. Standalone cached and cached-only adaptive both produced a tie at logits 23.59375 and selected the same token. Fixed length-four retrieval also produced a tie at 23.578125 for the matching history and selected that token. The archived adaptive schedule instead separated the two logits by **0.015625**, one FP16 representable step at this magnitude, and chose the other token. The final scoring call in that replay had width one. This is consistent with earlier mixed speculative and cached forwards having changed the numerical KV state. The probe identifies the numerical decision boundary without isolating a particular kernel or proving a cache implementation fault. [Replay command](../docs/phase7-reproduction.md)

Phase 7 is **partially validated**. The frozen matrix, artifacts, statistical analysis and fixed-method greedy checks are complete. Mixed-strategy long-context greedy parity is an open acceptance gate. Before Phase 8, turn this reproduced case into a validation gate, verify exact cached parity under a safe mixed-path policy on the complete frozen matrix, and retain the stochastic, cancellation and resource-admission regression checks. Keep any corrected policy's performance results under a separately frozen version.

## Phase 7.1 addendum · Canonical adaptive greedy

The historical v1 outcome above remains the record of the original experiment. The v2 adaptive greedy path uses the canonical cached target forward schedule. The original divergence reproduced and the strict repaired replay matched all 128 tokens. The v2 parity grid passed all 60 arm executions. The independent fixed-budget timing grid passed all 135 arm executions and recorded a default adaptive ratio of **0.975× [0.947, 0.984]**. [Investigation](../docs/phase7-parity-investigation.md) · [Independent validation](../docs/phase7-v2-validation.md)
