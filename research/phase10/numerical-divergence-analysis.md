# Phase 10.3.1 numerical divergence analysis

This investigation uses the existing RTX 2050 and pinned Qwen2.5-0.5B checkpoint. The [protocol](../../experiments/phase10/numerical-divergence-v1/manifest.json) identifies the frozen sources, widths, backend conditions, and resource floor. The [Phase 10.3 evidence](qwen25-results-v2.md) remains the reference archive. All positions below are zero-based.

## Reproduction and alignment

The first independent 256-input CUDA FP16 automatic-SDPA replay reproduced all three archived output sequences byte-for-byte in local token records. Canonical matched cached and mixed-width diverged at output index 3. The initial 512- and 1,024-input processes stopped at host staging. The later resident-model retry reproduced all nine archived method outputs across 256, 512 and 1,024 inputs. Mixed-width first differed at indices 3, 1 and 1. Canonical matched cached in all three replays. The first provisional mixed-width block at predictor position 256 contained a different token than the cached block. The first hook replay correctly rejected that comparison and verified that instrumentation preserved the output sequences. The corrected hook matches the predictor token before taking an operation-level sample.

## Controlled width comparison

The 256-token automatic-SDPA sweep processed equivalent first predictors after fresh prefills with identical tokens. The sampled prefill-cache positions agreed. Embeddings, RoPE tables and layer-0 input normalization agreed at the compared row. At width two, the first unequal observed tensor was the layer-0 query projection. It had 173 differing values out of 896 and a maximum absolute difference of 0.015625. Widths three through five also first differed at that projection. The query projection precedes attention. The observation locates the first measured difference within the instrumented execution order and does not attribute it to a particular linear-algebra kernel.

| Forward width | First-row full-logit error | Appended KV error after crop | Subsequent width-one full-logit error |
| ---: | ---: | ---: | ---: |
| 1 | 0 | 0 | 0 |
| 2 | 0.02001953125 | 0.03125 | 0.0166015625 |
| 3 | 0.0166015625 | 0.03125 | 0.01953125 |
| 4 | 0.0166015625 | 0.03125 | 0.01953125 |
| 5 | 0.0166015625 | 0.03125 | 0.01953125 |

Cropping did not alter the retained values in any width. The wider arms already held different KV values before the crop, retained those differences, and still produced different logits when the next forward used width one and the same history. The profiler recorded math SDPA at width one and efficient SDPA at widths two through five. Because the earliest measured difference precedes attention, this dispatch change cannot explain the observed first difference. Later numerical contributions can involve both effects.

![Measured forward-width error](../../experiments/phase10/numerical-divergence-v1/width-error.svg)

![Measured query-projection error across layers](../../experiments/phase10/numerical-divergence-v1/layer-query-error.svg)

## Margin and selective verification

The immutable sequential archive has 200 aligned mixed-width predictor rows. The strict cached-margin bound certifies 189 rows, with 47/48 natural, 47/48 technical, 45/48 code, 48/48 repetitive, and 2/8 low-overlap. All three first output mismatches fall outside the sufficient bound. The mixed top-two margin at the first mismatch was 0.015625 at 256 inputs and zero at both 512 and 1,024. A zero-margin flag misses the 256 divergence. The low-overlap source contains the only three known first divergences, so it cannot support a held-out fit with this sample. The [margin analysis](logit-margin-stability.md) gives the proof and cache reconstruction implications.

## Historical comparison

The Phase 7.1 SmolLM2-360M Dracula replay first showed aligned logit divergence at predictor 1,027 in a width-nine block. It first changed output token 66 after an immediately preceding width-one forward. The earlier wider block and the retained cache implicated numerical history. The Qwen controlled result independently demonstrates that a width-one forward after crop can still differ when the retained numerical state differs. Layer-level evidence from this Qwen test cannot locate the first divergent operation in the historical SmolLM2 run. [Phase 7.1 record](../../docs/phase7-parity-investigation.md)

## Reproduction commands

Each process reads only the verified local checkpoint. Use a fresh directory and wait for tests and any previous inference process to exit.

```powershell
$env:HF_HUB_OFFLINE = '1'
$raw = 'results/phase10-3-divergence-v1'
$pin = 'models/qwen2.5-0.5b/060db6499f32faf8b98477b0a26969ef7d8b9987'
New-Item -ItemType Directory -Force $raw | Out-Null
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase10_3_divergence --checkpoint $pin --length 256 --output "$raw/cuda-fp16-auto-256.json"
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase10_3_divergence --checkpoint $pin --length 256 --matrix --output "$raw/cuda-fp16-resident.json"
$archive = (Get-ChildItem 'results/phase10-3-loading-v1' -Recurse -Filter manifest.json | Select-Object -First 1).DirectoryName
.\.venv-phase9\Scripts\python.exe -m benchmarks.phase10_3_divergence_export $raw experiments/phase10/numerical-divergence-v1 --archive $archive
```

The resident matrix loads one standard model, resets unused allocator blocks between conditions, and keeps cache ownership request-local. It uses the original admission bounds. Backend-forced cells are separate from automatic dispatch. [Diagnostic semantics](../../docs/numerical-diagnostics.md)

## Cross-model and precision controls

The same low-overlap source was tokenized independently for each SmolLM2 checkpoint. These controls compare only cached and mixed-width behavior within the same model, dtype, and device. Each tested 256 input tokens with a 16-token decoding budget and controlled widths one and five.

| Control | First observed width-five difference | First-row full-logit error | Retained KV error | Subsequent width-one full-logit error |
| --- | --- | ---: | ---: | ---: |
| SmolLM2-135M CUDA FP16 | Layer-0 key projection | 0.03125 | 0.015625 | 0.03125 |
| SmolLM2-360M CUDA FP16 | Layer-0 key projection | 0.015625 | 0.0166015625 | 0.03125 |
| SmolLM2-135M CPU FP32 | Layer-0 query projection | 0.00003814697265625 | 0.0000095367431640625 | 0.0000171661376953125 |

Every listed first difference precedes attention. These comparisons support the existence of projection-level width sensitivity across the tested configurations. They do not identify the same underlying implementation across models or devices. The CPU FP32 SmolLM2 comparison changes both backend and precision relative to CUDA FP16.

![Measured archived margins and perturbations near the stability boundary](../../experiments/phase10/numerical-divergence-v1/archived-margin-perturbation.svg)

## Backend and memory feasibility

The initial isolated Qwen replays at 512 and 1,024 inputs had 2,064,781,312 bytes and 1,854,631,936 bytes available in the in-process host check, respectively, as preserved in the machine-readable records. The unchanged load threshold was 2,244,631,104 bytes. The isolated forced-math Qwen attempt and the new resident matrix were also rejected at host staging. The successful 256-input FP16 run had 3,183,104,000 available host bytes and 3,466,277,684 free VRAM bytes before loading. These are retained failed attempts. The later resident-model retry separated checkpoint staging from per-arm admission and reused the admitted model while constructing fresh request caches.

A separate FP16 CUDA operator probe used synthetic 14-head tensors with head width 64, widths one and five, and at most 261 key positions. The math, efficient and cuDNN forced conditions executed their corresponding profiled ATen operators at both widths. Flash returned no available kernel on the tested runtime and tensor conditions. Automatic dispatch selected efficient attention for the isolated tensors, including width one, whereas the measured pretrained Qwen replay selected math at width one. The synthetic dispatch therefore characterizes availability without predicting the selected backend in the model. The device reports native BF16 support. [Synthetic backend record](../../experiments/phase10/numerical-divergence-v1/synthetic-backend.json)

The successful CUDA Qwen process took 4.52 seconds for checkpoint loading and placement. It recorded 1,088,050,176 peak allocated CUDA bytes, 1,153,433,600 peak reserved CUDA bytes, and a peak process working set of 2,537,275,392 bytes. At completion it had 2,266,706,740 free VRAM bytes and 1,081,430,016 available host bytes. These counters describe the diagnostic run and do not measure deployment throughput. The CUDA BF16 checkpoint attempt had 1,861,042,176 available host bytes and stopped before loading.

The measured controls used PyTorch 2.11.0+cu128 and Transformers 5.6.2 for CUDA on driver 610.88. Re-run the synthetic availability probe or measured SmolLM2 configurations in separate processes:

```powershell
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase10_3_backend_probe --output "$raw/synthetic-backend.json"
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase10_3_divergence --checkpoint models/tokenizers/SmolLM2-135M --smol draft --length 256 --output "$raw/smol135-cuda-fp16.json"
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase10_3_divergence --checkpoint models/tokenizers/SmolLM2-360M --smol target --length 256 --output "$raw/smol360-cuda-fp16.json"
.\.venv-phase9\Scripts\python.exe -m benchmarks.phase10_3_divergence --checkpoint models/tokenizers/SmolLM2-135M --smol draft --length 256 --device cpu --dtype float32 --output "$raw/smol135-cpu-fp32.json"
```

Qwen CPU BF16 completed the standalone 256-input condition after passing admission with 2,349,916,160 available host bytes. All three paths produced the same 16 tokens in that precision. In the width sweep, widths two through five first differed at the input to the layer-zero attention output projection, after the Q/K/V projections. Each showed a maximum aligned full-logit perturbation of 0.125 at the first predictor, 0.125 retained KV error, and 0.125 perturbation on the following width-one predictor. Both widths dispatched the CPU Flash SDPA ATen operator. This is a CPU BF16 result and establishes neither a GPU Flash test nor numerical parity with CUDA FP16.

Qwen CPU FP32 was rejected before loading. Its dtype-adjusted staging estimate required 4,220,826,752 host bytes, and the process measured 2,734,264,320 available. The pinned SmolLM2-135M CPU FP32 control above supplies a smaller, safely admitted high-precision comparison.

When host headroom recovered, the resident CUDA retry passed staging with 2,756,984,832 host bytes available. In the corrected 256-input replay it excluded the one mismatched provisional history and aligned the actual width-five forward with the width-one cached reference. Both instrumented output sequences remained unchanged. The first observed difference again occurred in layer-zero query projection, with one of 896 FP16 values differing by 0.00000095367431640625. The controlled width-two case had a larger projection error than widths three through five. The measured width effect was therefore nonmonotonic in this case.

The corrected actual-width replays located the first observed difference at the layer-zero query projection at all three lengths. Each comparison excluded one unaligned provisional forward and verified that its own instrumented outputs matched the corresponding baseline. At widths one versus five, one of 896 query projection values differed by 0.00000095367431640625, 0.00048828125, and 0.000030517578125 for 256, 512, and 1,024 inputs, respectively. The controlled width sweeps agreed on the first observed operation. At width five, retained KV error was 0.03125, 0.015625, and 0.015625 across the three lengths, and the following width-one full-logit error was 0.01953125, 0.015625, and 0.017578125.

Forced math SDPA executed the math ATen operator at both controlled widths. It preserved the first mixed output mismatch at index 3 and the first measured width-five query projection difference. The automatic switch from math to efficient SDPA is therefore unnecessary for the reproduced 256-input failure.

The resident 256-input eager and forced cuDNN conditions both matched their own cached outputs for all 16 generated tokens. Both still showed a width-five query projection difference and a first-row full-logit difference of 0.015625. The cuDNN operator was observed at both widths. The eager condition emitted no SDPA operator in either profile. Forcing efficient SDPA or Flash for the entire pretrained request returned “No available kernel,” although automatic dispatch used efficient SDPA in eligible wider forwards. These are separate within-backend comparisons. A backend that preserved output on this prompt can still change intermediate values.
