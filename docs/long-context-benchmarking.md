# Phase 10 long-context benchmarking

Run from the repository root with the existing pinned weights and local Gutenberg edition. Verify acquisition and provenance using the [Phase 7 source instructions](phase7-reproduction.md). The smoke uses raw UTF-8 source prefixes, including the edition header, so it has a different prompt identity from the Phase 7.1 Dracula replay.

```powershell
$base = @('--model','models/tokenizers/SmolLM2-360M',
  '--model-id','HuggingFaceTB/SmolLM2-360M',
  '--revision','f8027fd0eaeea54caa13c31d31b9fdc459c38b49',
  '--weights-sha','7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f',
  '--source','data/phase7/345.txt',
  '--source-sha','96cd16eacdbfebae8fdda5591f66e0cc8ee76be18e0cd1aca02bc00615782d28',
  '--source-id','Gutenberg 345','--license','US public domain; Gutenberg terms',
  '--budgets','16','--diagnostic-rows','4',
  '--output','results/phase10-validation')
.\.venv-phase9\Scripts\python.exe -m benchmarks.long_context.runner @base --lengths 64 256 --device cpu --dtype bfloat16
.\.venv-cuda\Scripts\python.exe -m benchmarks.long_context.runner @base --lengths 64 1024 --device cuda --dtype float16
.\.venv-phase9\Scripts\python.exe -m benchmarks.long_context.analysis $run --output "$run/summary.json"
```

Set `$run` to the hashed run directory printed by the runner. Reuse the same options and repository state to resume unclaimed cells. A started cell with no complete JSON stays marked incomplete. Use a fresh output root to repeat failed or interrupted attempts without replacing evidence. The manifest records frozen configuration and tokenizer/source hashes; cell records retain local exact prompt and output token IDs. Pass `--diagnostic-rows 0` for timing-only runs. Set `--kind` to natural, technical, code, repetitive, or low_overlap so conditions remain visible. Pass both `--index` and `--index-sha` for a pinned index. The output schema is paired by prompt, context, budget and repetition. [Methodology](../research/phase10/methodology.md)

Tokenizing the full source may emit a tokenizer context warning. Only the validated prefix is forwarded to the model. [Measured smoke results](phase10-validation.md)

## Phase 10.2 controlled sweep

Use the dedicated driver to freeze exact nested prefixes across the five source clusters and execute in length-major order. One fresh-process retry preserved the original admission rejections. [Frozen protocol](../research/phase10/controlled-protocol.md) · [Measured results](../research/phase10/controlled-results.md)

## Phase 10.3 cross-model feasibility

The local-only driver verifies the candidate checkpoint and records analytical admission when no authorized snapshot is provided. [Integration guide](phase10-model-integration.md)

### Qwen2.5 replacement condition

Use the separate pinned candidate and five-source protocol. Run admitted CPU BF16 and CUDA FP16 feasibility smokes before any paired study. The CUDA grid starts at 256 and 512 inputs, with the same per-arm checks at longer lengths. [Protocol](../research/phase10/qwen25-protocol-v1.md) · [Results and reproduction](../research/phase10/qwen25-results-v1.md)
