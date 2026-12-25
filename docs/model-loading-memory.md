# Model-loading memory

Phase 10.3 uses the standard Transformers local Safetensors loader and keeps its verified host and device admission rules. For the pinned Qwen checkpoint, host admission requires two weight-file equivalents plus a 256 MiB reserve. This estimate applies to weight staging. Runtime checks separately cover cache, logits, dense attention workspace and available memory. Available physical RAM, process working set and private commit measure different resources.

Use an isolated process for each runtime and let the offline tests exit before loading. The [loading investigation](../research/phase10/low-memory-loading.md) records startup, import, tokenizer, configuration, weight, generation and exit measurements. The [pretrained report](../research/phase10/qwen25-results-v2.md) gives reproduction commands and numerical scope.
