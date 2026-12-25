# Phase 10.3 Qwen2.5 lightweight cross-model validation

## Checkpoint and admission policy

The primary live candidate is [Qwen2.5-0.5B base](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987), an ungated Apache-2.0 checkpoint at `060db6499f32faf8b98477b0a26969ef7d8b9987`. The 988,097,824-byte weight artifact has official SHA-256 `88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342`. The [checkpoint identity](../../experiments/phase10/qwen25-v1/checkpoint.json) records the tokenizer, configuration, license, and related file digests from the pinned official revision.

The configuration declares 24 full-attention layers, 14 query heads, two KV heads, head width 64, 151,936 output logits, and a 32,768-position limit. Expected batch-one dense FP16 or BF16 KV is 12,288 bytes per position, or 384 MiB at the configured limit. The unchanged host load threshold is 2,244,631,104 bytes (2.09 GiB), twice the weight-file size plus 256 MiB. The CUDA load check also requires 1,256,533,280 bytes of free device memory. Each arm and diagnostic replay must pass the existing per-context check using a fresh memory sample.

The [frozen protocol](qwen25-protocol-v1.md) describes the multi-source treatment. [Historical Llama 3.2 1B evidence](phase10-3-results.md) retains its original checkpoint and measured rejection. [Qwen3-0.6B feasibility](qwen3-0.6b-feasibility.md) is analytical. Phase 10.4 remains unstarted.

## Reproduction

Use the downloaded snapshot locally and a fresh output path under ignored results. Repeat the smoke in separate processes. Begin the paired run only after the CUDA smoke completes.

```powershell
$pin = 'experiments/phase10/qwen25-v1/checkpoint.json'
$snapshot = 'models/qwen2.5-0.5b/060db6499f32faf8b98477b0a26969ef7d8b9987'
$out = 'results/phase10-3-qwen25-v1'
New-Item -ItemType Directory -Force $out | Out-Null
$env:HF_HUB_OFFLINE = '1'
.\.venv-phase9\Scripts\python.exe -m benchmarks.phase10_3 --candidate $pin --checkpoint $snapshot --authorized-local --device cpu --dtype bfloat16 --smoke --output "$out/cpu-smoke.json"
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase10_3 --candidate $pin --checkpoint $snapshot --authorized-local --device cuda --dtype float16 --smoke --output "$out/cuda-smoke.json"
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase10_3 --candidate $pin --checkpoint $snapshot --authorized-local --device cuda --dtype float16 --paired --output "$out/cuda-paired.json"
.\.venv-phase9\Scripts\python.exe -m unittest discover -s tests -q
.\.venv-phase9\Scripts\python.exe scripts/check_release.py --local
```

## Local feasibility and validation

The complete local snapshot passed upstream identity checks. Transformers loaded the tokenizer and configuration in isolation. The tokenizer exposes 151,643 base entries and 151,665 total tokens, with EOS and PAD both at 151,643 and no configured tokenizer BOS. Its advertised 131,072-position limit exceeds the pinned model's 32,768-position limit, which governs admission. The [frozen input manifest](../../experiments/phase10/qwen25-v1/inputs.json) records its backend fingerprint, source hashes, and tokenized prefix hashes for all five lengths.

| Initial probe | Available host RAM | Free CUDA VRAM | Load decision |
| --- | ---: | ---: | --- |
| CPU BF16 | 1.75 GiB | — | Rejected by host staging |
| CUDA FP16 | 1.42 GiB | 3.23 GiB | Rejected by host staging |

The CPU and CUDA reports retain all file digests, projected context costs and process working-set snapshots. [CPU record](../../experiments/phase10/qwen25-v1/cpu-smoke.json) · [CUDA record](../../experiments/phase10/qwen25-v1/cuda-smoke.json)

The offline suite passed 121 tests with zero failures and zero skips. The added synthetic Qwen2 regression exercised three arms, verified a wide decode forward, checked canonical token parity, and checked the logical payload and physical tensor geometry. The existing model adapter required no changes.

A fresh CUDA process retried after the tokenizer validation process exited. It reported 1.50 GiB of host RAM and the same 3.23 GiB of free VRAM. The retry again stopped before checkpoint loading. [CUDA retry](../../experiments/phase10/qwen25-v1/cuda-retry.json)

The pretrained completion gate remains open. No arm ran at 256 inputs or above, so generated-token parity, aligned KV and logit changes, top-two margins, physical cache storage, inference peak memory, and throughput remain unmeasured. The next admissible step is a cached smoke in each precision with at least 2.09 GiB of host RAM available at the in-process load check, followed by the frozen CUDA comparison. The projected admission matrix in the probe files is analytical.
