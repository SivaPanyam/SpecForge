# Phase 10.2 controlled protocol

## Frozen configuration

The runner uses the locally verified SmolLM2-360M checkpoint revision `f8027fd0eaeea54caa13c31d31b9fdc459c38b49`. The runtime is Windows, RTX 2050, PyTorch 2.11.0+cu128, Transformers 5.6.2, FP16 and PyTorch SDPA. The driver and SDPA backend enable flags are recorded. Flags describe allowed kernels, not the kernel chosen for each forward. All cells use greedy decoding, EOS disabled, a 128-token generation budget, and a four-token fixed lookahead that proposes a suffix of its own previously seen history. All methods use the same target weights and exact prefix IDs.

Each of the five source clusters supplies nested 2,048-, 4,096-, and 8,064-token prefixes. Three repetitions yield 45 paired cells. Each cell contains cached target-only, canonical adaptive, and experimental mixed-width adaptive requests in a frozen seed-derived order. The driver executes by increasing input length, with repetition outside the source loop. Repetitions are within-source measurements.

| Cluster | Source and terms |
| --- | --- |
| Natural | Pinned Project Gutenberg 345 Dracula edition, U.S. public domain subject to Gutenberg terms |
| Technical | Fixed ordered SpecForge documentation corpus, Apache-2.0 |
| Code | Local CPython `Lib/argparse.py` and PSF-2.0 license, with the exact text and license hashes recorded |
| Repetitive | Phase 10.2 periodic color-token fixture, Apache-2.0 |
| Low overlap | Deterministic independent hex records using a separate fixed seed, Apache-2.0 |

The source kinds are deliberately distinct and the synthetic clusters are controls. The manifest pins each source byte hash, tokenizer fingerprint, nested token hash, case order, and implementation source hashes. The driver saves exact prefix IDs locally before any measured generation. Reproductions require matching source bytes, including the local CPython source version. Neither source text nor raw output token IDs are included in the published summary.

## Admission and measurement

The existing reserve and conservative dense attention workspace are retained. Starting from live free device and host memory after weights load, admission accounts for two full logical caches, prompt logits, and the FP32 allowance of attention heads × input positions² × 4 bytes. Each cell takes a fresh snapshot. Rejected cells retain the requested configuration and its admission inputs. There is no automatic quantization, offload, or kernel change.

Timing uses the existing synchronized runner. First repeats at each source/length get a separate diagnostic replay. A token mismatch in any repeat also requests diagnostics. The diagnostic records full vocabulary logits and samples eight channels of KV head zero in every layer for each output predictor. For a re-scored position the final observation is retained. Compare only equal causal histories. The first observed numerical difference is defined over matched recorded predictors. The relative statistic is the infinity norm of the difference divided by the infinity norm of the reference slice or logit row. A zero reference norm yields an unavailable ratio. Top-two margins, excluded histories, cache backing storage, and transaction crop counts live in the diagnostic record. Raw records preserve committed token IDs and replay repeatability. The GPU timing records have no instrumentation hooks.

## Commands

Run from the repository root with the same pinned checkpoint, source edition and Python installations. The runner prints the content-addressed directory.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
.\.venv-cuda\Scripts\python.exe -m benchmarks.long_context.phase10_2 --freeze
.\.venv-cuda\Scripts\python.exe -m benchmarks.long_context.phase10_2
python -m benchmarks.long_context.report10_2 $run results/phase10-2-export
.\.venv-phase9\Scripts\python.exe -m unittest discover -s tests -q
```

Set `$run` to the printed directory. The freeze-only command is optional because the runner freezes the plan and exact prefixes before the first measurement. An unclaimed cell resumes on the same plan. Started, rejected, incomplete, and failed records are preserved. For an independent mismatch replay, pass `--replay natural:2048:0` with the original source, length, and zero-based repeat substituted. Replay output is written as a new local record. Export uses Matplotlib and emits JSON, CSV, and an SVG composite. Reported throughput is local and workload-specific.
