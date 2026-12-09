# Experimental methodology

Compare uncached and cached autoregression, HF assisted generation with explicit schedule, fixed-length exact neural speculation, REST, a confidence lookahead baseline (and DISCO if trained), and the hybrid controller. Hold target revision, precision, backend, prompts, token limits, processor order and sampling settings fixed within each comparison. Treat CPU, GPU and quantized-target runs as separate strata. Use held-out natural language and code prompts stratified by context and output length.

Use disjoint train/validation/test IDs for classifier and policy tuning. Hash the datastore source documents and remove exact and near duplicates of evaluation prompts, solutions and derivative documents before indexing. Record the deduplication method and exclusions. Freeze revisions, splits and all tuning before final evaluation. Label prompt-only retrieval separately from external datastore runs.

Gate on greedy token parity under matched settings and investigate any near-tie differences. Use enumerated toy distributions for zero-support, full-overlap, residual and rollback cases. For real stochastic models compare seeded independent draws on selected prefixes and short sequences, with prespecified tolerances and confidence bounds on total variation for finite grouped categories. Report sample size and test power. Matching one seed across algorithms is not a distribution test. Verify termination, zero budget, EOS, truncated drafts and multi-round cache alignment.

Warm every path, use repeated paired runs and randomize method order within each prompt block. Report prompt-cluster bootstrap 95% intervals for throughput ratios and latency differences using a fixed bootstrap seed. Record TTFT (request to first emitted token), TPOT ((last−first emission)/(generated tokens−1), undefined for ≤1 token), generated tokens/s, end-to-end latency, peak torch allocated/reserved and external GPU memory, peak process RSS, attempted/accepted/committed tokens, target forward calls, retrieval and controller time. Synchronize device timers appropriately and account for instrument overhead. Report prefill and decode separately, and report tail latency and failures.

Store one machine-readable record per run with config snapshot, prompt ID, model/data revisions, software/hardware metadata, output length, timings and errors. Use cached target-only decoding as the primary speedup denominator; retain uncached results to quantify the cache benefit. Ablate memory gating, context/acceptance signals, retrieval size, method switching and length selection. Measure controller overhead including transitions and profile cold load separately from steady-state.

## Phase 2 paired cache profiling

The exploratory workload uses exact token prefixes of lengths 8, 32, 128, 256 and 512 from a fixed repeated passage and requests 8, 16, 32 and 64 outputs. EOS is disabled for the timed workload so budgets remain comparable. A separate real-model check exercises ordinary model EOS configuration and compares both SpecForge methods with separately configured Transformers generate() references.

For each feasible prompt/budget pair, run three warmup pairs and five measured pairs by default. Each pair uses a seeded random ordering of methods. Keep batches and benchmark processes sequential. Record the prompt IDs, model revision, precision, active attention backend and device. Exclude cases with failed greedy parity from speedup summaries. Preserve failure details and, for sequence divergence, inspect both top contenders at the exact shared prefix.

Forward durations measure dispatch through completion, including a CUDA synchronization after each forward for both paths. Prefill is the first full-prompt forward and decode is the sum of subsequent forwards. Decode seconds per output after the first divides by M−1. First-token latency includes generation setup and sampling/decoding the first text delta. Total timing includes request setup, sampling, Python and text decoding. Exact-ID workloads exclude tokenization, model checksum/load, peak memory counter setup and disk writes. CUDA timings characterize the synchronized instrumentation path. Report the median paired latency ratio and range; preserve each method's median and range. Reserved GPU memory can include allocator segments retained across pairs, while the final KV tensor payload is observed directly and compared with its theoretical size.

## Phase 3 neural-draft cost and quality

Compare the independently operating draft and target on the same seven prompt categories: general language, technical explanation, code, mathematics, repetition, a short prompt, and a 512-token prefix. Evaluate proposal lengths 1, 2, 4 and 8 with EOS disabled for fixed-length timing. Warm one pair and measure three pairs per case in seeded interleaved order. The timed sampler uses temperature 0.8, top-k 32 and top-p 0.9 for both models. Seeds are local to each request. Model load time is separate.

Report synchronized prefill and completed post-prefill forward durations. Divide the latter by length minus one for decode step cost. The length-one case has prefill and end-to-end timings with null post-prefill step cost and cost ratio. Compute each measured ratio as draft step time divided by target step time, and retain medians and ranges. The draft latency includes probability retention during the generation loop; compact summary serialization happens after generation.

Quality uses an independent greedy continuation from each model. The longest common prefix measures agreement while histories match. Positionwise agreement after a divergence is descriptive only. Selected probabilities in timed runs are the draft's actual sampled masses, and they do not estimate target acceptance. This experiment evaluates the cost of draft proposal generation and independent target decoding. Complete speculative-loop performance requires target verification and is a later experiment.

## Phase 4 speculative verification

Gate performance reporting on exact cached and Transformers greedy parity and on the predeclared finite-vocabulary stochastic tolerance. For timed CUDA runs, compare fixed draft lengths with the cached target baseline under identical EOS-disabled output budgets. Retain every run, pairing cached and speculative timings by prompt, budget, and repetition. See [profiling protocol](../docs/phase4-benchmarking.md) and [verification mathematics](../docs/verification-math.md).

## Phase 5 retrieval

Keep the [REST paper](https://aclanthology.org/2024.naacl-long.88/) and the [branch-isolated reference](../docs/rest-decoding.md) distinct when reporting. Compare cached, neural, linear retrieval, tree reference and forced miss arms on the same token prefixes. Gate any performance interpretation on exact output parity for that arm and workload. Measure index build and load outside generation, and report paired latency ratios alongside hit, suffix length and accepted-token metrics. Document synthetic overlap controls and source partitions before evaluating external corpora. [Benchmark protocol](../docs/phase5-benchmarking.md) · [Provenance](../docs/retrieval-provenance.md)

## Phase 6 policy evaluation

Freeze a short/medium calibration set before evaluating the controller on held-out prompts. Compare the whole adaptive runtime, including policy polling and transitions, with fixed methods. Analyze TTFT and method selection alongside overall paired ratios. Keep the hard device limit in memory ablations. Explore broader budget strata and confidence intervals in Phase 7. [Calibration](../docs/controller-calibration.md) · [Phase 6 results](../docs/phase6-benchmarking.md#measured-results)

## Phase 7 formal paired evaluation

The frozen Phase 7 manifest assigns source-level partitions and a compute-bounded stratified matrix. Primary comparisons use the same cached request, exact input IDs, fixed output budget and model residency. Source-cluster percentile intervals use 5000 resamples and are reported with their cluster counts. Failed parity checks invalidate performance claims while preserving the original records. [Design](../docs/phase7-experiment-design.md) · [Results](phase7-results.md)

## Phase 7.1 parity and timing

Preserve the frozen v1 run identity and record the canonical greedy policy as a separate implementation. Replay the failing input and archived choices against cached, equivalent-width and fresh cache controls. Require exact output equality on every original cell before collecting new repeated adaptive timings. A new bootstrap interval concerns only the new independent pairs. [Investigation](../docs/phase7-parity-investigation.md) · [V2 validation](../docs/phase7-v2-validation.md)

## Release reanalysis

The release audit reprocessed retained v1 and v2 timing traces separately. Archive verification checks file bytes and aggregate regeneration. A reproduction of timing on new hardware or a refreshed corpus edition requires a new experiment identity. [Evidence audit](evidence-audit.md) · [Reproduction](../docs/reproducibility.md)
