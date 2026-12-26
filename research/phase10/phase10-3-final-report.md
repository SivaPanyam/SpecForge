# Phase 10.3 final research report

## Abstract and research questions

Phase 10.3 tests whether target-forward scheduling changes exact greedy output and whether retaining the reference numerical execution can preserve it on a laptop GPU. The series combines pretrained Qwen validation, width and retained-cache diagnostics, guarded verification feasibility and a separate 128-output evaluation. Performance is paired against the cached arm within each measured cell. The question of cache-dominated inference is outside the measured regime.

## Hardware, provenance and method

The experiment uses the existing RTX 2050 on Windows, the pinned base Qwen2.5-0.5B snapshot, PyTorch 2.11.0+cu128, Transformers 5.6.2, CUDA FP16 and SDPA. SmolLM2 controls tokenize the same text independently and compare outputs only within a model and configuration. The [final manifest](../../experiments/phase10/final-consolidation-v1/manifest.json) pins the earlier source and checkpoint manifests, nested contexts, greedy schedule, timing order and exact-output comparison. Per-request caches are independent. Timings are synchronized and exclude loading and the release of unused allocator reservations. The timing and diagnostic executions have separate ledgers. Diagnostic replay captures full logits and eight KV channels per sampled head and layer. A replay can be associated with a timing arm only when its generated token sequence and forward widths match.

Natural, technical, code, repetitive and low-overlap inputs retain their historical provenance and tokenized identities. The independent generated hex input uses a distinct declared seed and is reported separately. It is one deterministic source and cannot support generalization. No margin policy was fitted.

## Numerical correctness contract

A fixed checkpoint, tokenizer, device, precision, backend, prefill, input IDs, pending-token semantics and stop rules define the cached reference. Exact output parity, equality of sampled KV, equality of aligned full logits and equality of complete numerical state are distinct claims. To commit final tokens, a guarded procedure needs the canonical decision and a valid numerical boundary for the next transition. A rollback crop removes provisional positions but cannot repair retained values. A current-token margin condition certifies an argmax only under its stated bound and does not certify future KV. [Formal contract](guarded-verification-analysis.md)

## Historical pretrained, width and cache results

Qwen cached inference was validated in CPU BF16 and CUDA FP16. In Phase 10.3, canonical matched 16/16 and mixed matched 13/16 across the sequential and separately identified fresh-process observations. The three known mixed failures had first mismatch indices 3, 1 and 1. Phase 10.3.1 reproduced all three. In the aligned CUDA FP16 traces, the first observed difference appeared at the layer-zero query projection. Retained KV perturbations survived cropping and affected subsequent width-one scoring. These results identify the earliest observed boundary and do not establish the full kernel causal chain. [Pretrained results](qwen25-results-v2.md) · [Divergence artifacts](../../experiments/phase10/numerical-divergence-v1/summary.json)

The 256-input failure survived forced math SDPA. Eager and cuDNN preserved outputs in one tested case while still changing intermediate values. CPU BF16 and the SmolLM2 controls add precision and backend observations with separate references, rather than interchangeable baselines. See the [backend and cross-model analysis](numerical-divergence-analysis.md).

## Margin analysis and guarded verification

The historical offline bound certified 189/200 aligned predictor positions. The exact-tie screen caught two known first mismatches, missed one, and flagged two unchanged selections. A historical observed maximum is insufficient as a deployable error bound. The rowwise Q/K/V experiment moved the first differing operation but did not eliminate retained KV error or the subsequent logit perturbation. Dual cache and checkpoint replay require canonical verification on the serial commitment path under the current evidence and were analyzed without claiming runtime measurements. In the earlier 32-token timing experiment, canonical matched 15/15 at 0.943× median paired speedup and mixed matched 12/15 at 0.983×. [Margin audit](logit-margin-stability.md) · [Guarded study](guarded-verification-results.md)

## Memory and cache dominance

At batch one with FP16/BF16 keys and values, per-position payload is two tensors times layers, KV heads, head width and bytes per value. Compare same-domain resident parameter bytes against unique physical backing for live KV. Logical shapes do not expose retained capacity or aliases. Allocator reservation does not equal live KV bytes. The three tested unquantized configurations have crossover positions beyond their native limits based on their observed dense parameter storage. [Prior SmolLM2 storage](../../experiments/phase10/numerical-divergence-v1/) · [Qwen storage](../../experiments/phase10/loading-feasibility-v1/cuda-smoke.json)

| Model | Resident FP16 parameter bytes | KV bytes per position | Native context | Analytical first position exceeding weights |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M | 269,030,016 | 23,040 | 8,192 | 11,677 |
| SmolLM2-360M | 723,642,240 | 40,960 | 8,192 | 17,668 |
| Qwen2.5-0.5B | 988,065,536 | 12,288 | 32,768 | 80,409 |

The 4,096-input and 128-output Qwen boundary projects 4,167,041,024 bytes of incremental workspace, logits and cache copies, plus a 268,435,456-byte reserve. At 4,435,476,480 bytes the estimate exceeds the 4,294,443,008 bytes reported for the device even before weight residency. The condition is analytically rejected without a forward attempt. [Admission record](../../experiments/phase10/final-consolidation-v1/admission.json)

## Extended 128-token evaluation

The three primary contexts schedule 45 cells and 135 arms. The separately tabulated 2,048-input extension schedules 15 more cells. Figures describe the resident-model timing protocol only.

| Input | Complete cells | Rejected | Unstarted or interrupted | Canonical exact | Mixed exact | Mixed wide |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 15 | 0 | 0 | 15/15 | 12/15 | 15 |
| 512 | 15 | 0 | 0 | 15/15 | 12/15 | 15 |
| 1024 | 15 | 0 | 0 | 15/15 | 12/15 | 15 |
| 2048 | 15 | 0 | 0 | 15/15 | 9/15 | 15 |

### Diagnostics and aligned margins

One replay per context and source provides the margin and KV samples. Output and target-width agreement links a timing arm to the diagnostic replay. Identical generated IDs and widths do not establish full numerical-state equality.

| Input | Aligned predictors | Certified | Uncertified | Changed argmax | Exact mixed ties |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 516 | 513 | 3 | 1 | 1 |
| 512 | 514 | 505 | 9 | 1 | 1 |
| 1024 | 514 | 507 | 7 | 1 | 3 |
| 2048 | 430 | 417 | 13 | 2 | 3 |

### Measured performance and memory

Paired speedup is the median of per-cell cached latency divided by arm latency. The timing estimates retain incorrect outputs, and the correct-only subset is reported separately in the machine-readable summary.

| Input | Method | Median seconds | TTFT seconds | Decode tok/s | Target forwards | Paired speedup |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 256 | Cached | 14.292 | 0.181 | 9.13 | 128 | 1.000× |
| 256 | Canonical | 14.182 | 0.198 | 9.39 | 128 | 1.008× |
| 256 | Mixed | 12.111 | 0.365 | 11.27 | 87 | 1.361× |
| 512 | Cached | 19.420 | 0.328 | 6.75 | 128 | 1.000× |
| 512 | Canonical | 17.481 | 0.354 | 7.68 | 128 | 0.987× |
| 512 | Mixed | 19.247 | 0.515 | 6.98 | 121 | 0.970× |
| 1024 | Cached | 36.715 | 0.560 | 3.55 | 128 | 1.000× |
| 1024 | Canonical | 37.148 | 0.556 | 3.57 | 128 | 0.910× |
| 1024 | Mixed | 32.172 | 0.763 | 4.18 | 99 | 1.350× |
| 2048 | Cached | 24.398 | 1.165 | 5.53 | 128 | 1.000× |
| 2048 | Canonical | 21.450 | 1.167 | 6.45 | 128 | 0.939× |
| 2048 | Mixed | 20.644 | 1.306 | 6.83 | 125 | 1.081× |

### Divergence cases

| Input | Source | First mismatch index | Timing repetitions |
| ---: | --- | ---: | ---: |
| 256 | low_overlap | 3 | 3 |
| 512 | low_overlap | 1 | 3 |
| 1024 | low_overlap | 1 | 3 |
| 2048 | low_overlap | 4 | 3 |
| 2048 | natural | 40 | 3 |

![Measured exact parity by context](../../experiments/phase10/final-consolidation-v1/parity-by-context.svg)

![Measured paired latency ratios](../../experiments/phase10/final-consolidation-v1/paired-speedups.svg)

[Timing and diagnostic index](../../experiments/phase10/final-consolidation-v1/cells.json) · [Per-context statistics](../../experiments/phase10/final-consolidation-v1/summary.json)

## Threats, limitations and claim audit

The experiment uses one device, a fixed proposal schedule, a small source panel and fixed model/backend realizations. Repetitions are repeated measurements of the same source, so we report descriptive paired speedups and dispersion. Correct-only subsets are selected observations. Width differences and cache divergence are observed within these conditions. They do not establish monotonic error growth or cache size as the cause. The formal claims are the conditional state-preservation argument and the strict margin implication. The crossover and architecture work models are analytical. A universal parity guarantee, verified general CUDA kernel cause, deployable margin policy, cache dominance and Llama 3.1 8B validation remain outside the measured claims.

## Reproduction and handoff

The repository preserves Phase 10.3 through 10.3.2 ledgers separately. Reproductions are not pooled with original cohort counts. Start in the repository with verified local weights and source files under the existing paths. The CUDA runner hashes checkpoint and source assets before generating, and checks per-arm admission live. Keep a run directory exclusive to one writer. Resume with the same command and runtime. Completed results are kept, and abandoned start markers and partial files are archived on resumption.

```powershell
$env:HF_HUB_OFFLINE = '1'
$ck = 'models/qwen2.5-0.5b/060db6499f32faf8b98477b0a26969ef7d8b9987'
$raw = 'results/phase10-final-v1'
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase10_3_final --checkpoint $ck --output $raw
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase10_3_final_controls --models models/tokenizers --qwen $ck --output $raw
.\.venv-phase9\Scripts\python.exe -m benchmarks.phase10_3_final_export $raw experiments/phase10/final-consolidation-v1
.\.venv-phase9\Scripts\python.exe -m unittest discover -s tests -q
.\.venv-phase9\Scripts\python.exe scripts/check_release.py --local
```

Run tests after the live processes exit. Follow the [manuscript build instructions](../manuscript/README.md). Phase 10.4 remains unstarted and needs separate authorization and a measured feasible pinned configuration. [Entry requirements](phase10-4-entry-requirements.md)

An interrupted initial session left 33 completed timing cells and one started 1,024-input repetitive cell. The continuation retained the completed cells and archived the abandoned start marker before re-executing that cell. The resumed model passed the same host, VRAM and runtime checks. The study retains the original warm-up record, so the first resumed measured cell can carry a cold-process effect. Each ratio remains paired within one cell and the reported dispersion includes timing variability across the interruption. [Resume admission](../../experiments/phase10/final-consolidation-v1/admission-resume-1.json)

The targeted 2,048-input natural-source replay matched the exact output and forward-width sequence of all three timing repetitions. Aligned sampled KV and full logits first differed at predictor position 2,048. Output first differed at index 40, decided at predictor 2,087, which was covered by width-five forwards. At that predictor the cached top-two margin was zero, the mixed margin was 0.015625, and the maximum full-logit perturbation was 0.02734375. The strict bound did not certify the changed decision. The replay excluded 87 predictor rows with different histories. This is a delayed token consequence after earlier numerical differences, rather than evidence that divergence grows monotonically. [Natural replay](../../experiments/phase10/final-consolidation-v1/diagnostics-2048-natural.json)

All 20 matched diagnostic cells completed. Each of the 180 timed arms matched its diagnostic replay's exact generated IDs and target-width sequence. Canonical had zero observed aligned full-logit error and zero sampled KV error in these replays. Mixed width reached 0.08984375 maximum aligned full-logit error at 256 inputs and 0.037109375 maximum sampled KV error at 512 inputs. The maxima do not increase monotonically with context. Across the four contexts, the strict offline bound certified 1,942 of 1,974 aligned mixed predictors. It covered none of the five changed argmax rows. Exact mixed ties flagged eight rows, two with a changed argmax. The screen would miss three changed argmax rows in this profile. These results are descriptive predictor counts rather than independent measurements of guard reliability. [Per-source margins and diagnostic peaks](../../experiments/phase10/final-consolidation-v1/summary.json)

The independent seeded hex source was evaluated once at 256 inputs and 128 outputs, outside the repeated timing panel. Canonical matched cached. Mixed first differed at output index 5, its first aligned full-logit difference appeared at predictor 256, and maximum sampled KV error was 0.0087890625. This supplies another deterministic input instance with a mixed-width divergence. It does not establish a rate on independent text domains. [Independent replay](../../experiments/phase10/final-consolidation-v1/independent-256.json) · [Source and prefix digests](../../experiments/phase10/final-consolidation-v1/load.json)

The timing ledger's highest peak allocation, peak reservation and peak process working set were 1,657,631,744, 2,332,033,024 and 2,803,945,472 bytes. Minimum free VRAM across per-arm endpoints was 1,104,884,532 bytes. It is an endpoint observation rather than a continuously sampled minimum. The largest mixed retained backing was 26,738,688 bytes at 2,048 inputs, about 2.71% of the resident FP16 parameter bytes. Cached and canonical backed 26,726,400 logical bytes at that context. No observed configuration approaches same-domain cache dominance.

![Measured parity by separate generation budget](../../experiments/phase10/final-consolidation-v1/parity-by-budget.svg)

![Measured cached allocator peaks by context](../../experiments/phase10/final-consolidation-v1/peak-memory-by-context.svg)

The earlier reports remain the source for [layer-wise and width sensitivity figures](numerical-divergence-analysis.md) and the [guarded verification trade-off](guarded-verification-results.md). Their measurements are kept separate from the extended budget.

## Matched cross-model controls and projection dispatch

SmolLM2-135M completed five 256-input, 32-output CUDA FP16 diagnostic comparisons using the same source texts independently tokenized. Both adaptive paths matched all five cached token sequences. Canonical showed zero sampled KV and aligned full-logit difference in these controls. Mixed differed at predictor 256 in both sampled KV and aligned logits on every source, with maximum aligned logit error 0.1796875. The earlier same-source 32-output Qwen timings remain a distinct cohort with three repetitions per source. Model comparisons use within-model cached references. [SmolLM2-135M inputs and storage](../../experiments/phase10/final-consolidation-v1/smol-draft-inputs.json) · [Repetitive control](../../experiments/phase10/final-consolidation-v1/smol-draft-repetitive.json)

The first SmolLM2-360M attempt, after the 135M control, measured 1,602,605,056 available host bytes against 1,715,785,280 required. It preserved the rejection without running the model; the earlier low-overlap and Phase 10.2 evidence remains available. [Initial admission](../../experiments/phase10/final-consolidation-v1/smol-target-admission.json)

The isolated projection probe used the pinned Qwen layer-zero query weights and bias, FP16, and a shared synthetic first input row. Input shapes were 1 by 1 by 896 and 1 by 5 by 896, both contiguous, with recorded strides of 4,480, 896 and 1. Both used ATen linear and addmm. CUDA profiling recorded a CUTLASS WMMA tensor-op kernel at width one and a distinct Ampere FP16 GEMM kernel at width five. The compared output row was exactly equal in this probe. This directly establishes width-dependent dispatch in the isolated condition. It leaves the kernel-level cause of the actual pretrained divergence unresolved because the controlled input does not reproduce that divergence. [Operator trace](../../experiments/phase10/final-consolidation-v1/operator-probe.json)

An isolated SmolLM2-360M retry had 2,828,664,832 available host bytes and passed the unchanged admission gate. All five 256-input, 32-output controls completed on that retry. Both adaptive paths matched cached on every source within the model. Mixed still produced nonzero aligned logits and sampled KV errors at predictor 256 in all five controls. [Retry admission](../../experiments/phase10/final-consolidation-v1/smol-target-admission-retry.json) · [SmolLM2-360M inputs and storage](../../experiments/phase10/final-consolidation-v1/smol-target-inputs.json)

| Model and 32-output cohort | Canonical exact | Mixed exact | Maximum mixed full-logit error | Maximum sampled KV error | Maximum mixed physical KV |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M diagnostic | 5/5 | 5/5 | 0.1796875 | 0.046875 | 6,635,520 bytes |
| SmolLM2-360M diagnostic | 5/5 | 5/5 | 0.15625 | 0.05078125 | 11,796,480 bytes |
| Qwen2.5-0.5B historical timing | 15/15 | 12/15 | Separate projection and replay conditions | Separate projection and replay conditions | Separate replay conditions |

The SmolLM2 backing maxima were about 2.47% and 1.63% of their respective resident weight storage. The Qwen 128-output grid and earlier 32-output timing cohort describe separate settings. Changes in intermediate state appear in more than one model, while token divergence remained source and configuration dependent.

To reproduce an isolated 360M retry after a documented material increase in host headroom, add `--role target --skip-operator` to the controls command and supply a fresh output directory. Publish the first admission observation and successful retry separately.

## Conclusion and closure

The extended sweep preserves the canonical output results and exposes a repeatable delayed mixed-width divergence. Mixed-width median paired latency varied by context, so a speed figure is not a numerical safety claim. The projection control shows shape-dependent CUDA dispatch on a synthetic activation with equal output. The exact kernel cause in the divergent pretrained forwards remains unresolved. The tested configurations remained weight dominated, and the guarded verification negative result still holds for the evaluated designs. [Closure matrix](phase10-3-closure.md) · [Phase 10.4 entry requirements](phase10-4-entry-requirements.md)
