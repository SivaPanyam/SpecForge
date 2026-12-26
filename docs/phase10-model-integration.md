# Phase 10.3 model integration

The runnable adapter uses the existing cache, tokenizer, greedy sampler and verification engines. It checks full checkpoint digests before local loading, then compares the observed layer geometry, context, vocabulary, precision, placement and attention backend. File availability alone does not establish authorized access or model readiness.

Run the no-checkpoint feasibility path from the checkout. The output path must be fresh.

```powershell
New-Item -ItemType Directory -Force results/phase10-3 | Out-Null
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase10_3 --device cuda --output results/phase10-3/cuda.json
.\.venv-phase9\Scripts\python.exe -m benchmarks.phase10_3 --device cpu --dtype bfloat16 --output results/phase10-3/cpu.json
```

For an already authorized local snapshot at the pinned revision, provide `--checkpoint <directory> --authorized-local --smoke`. Confirm actual load and cached smoke outcomes before running another process with `--paired`. Never use a third-party repack as a pinned official file. These commands use the verified local artifact only and do not download weights. Output including generated token IDs and diagnostic traces belongs under the ignored results directory.

The CPU model-load estimate provisions two copies of the published weight file for staging and residency plus 256 MiB. CUDA device admission also requires the weight floor and reserve. After load, each arm and diagnostic pass is independently preflighted using observed free memory. The measured process snapshot can vary with OS and allocator state. Model loading and diagnostic timing are separate from the paired timing measurements.

For Qwen2.5, pass `--candidate experiments/phase10/qwen25-v1/checkpoint.json` with its verified local snapshot. CPU smoke uses `--device cpu --dtype bfloat16`. CUDA smoke and paired evaluation use `--device cuda --dtype float16`. The default candidate remains Llama 3.2 1B. [Qwen protocol](../research/phase10/qwen25-protocol-v1.md) · [Pretrained results](../research/phase10/qwen25-results-v2.md) · [Memory profiling](model-loading-memory.md) · [Numerical diagnostics](numerical-diagnostics.md) · [Guarded verification](guarded-verification.md)

[Protocol](../research/phase10/cross-model-protocol.md) · [Feasibility outcome](../research/phase10/phase10-3-results.md)

[Phase 10.3 final report and reproducibility package](../research/phase10/phase10-3-final-report.md).
