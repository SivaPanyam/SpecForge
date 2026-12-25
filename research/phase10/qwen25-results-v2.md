# Phase 10.3 pretrained Qwen validation

The [loading investigation](low-memory-loading.md) qualified the verified Qwen2.5-0.5B snapshot under the standard loader and unchanged admission policy. The CUDA cached smoke generated 16 tokens at 256 inputs. Its cache held 271 resident positions and used 3,330,048 bytes in both logical KV and backing storage. The load, initial cached smoke, paired timing, and numerical diagnostic replays are separate observations.

## Frozen sequential grid

The [manifest](../../experiments/phase10/qwen25-v2/manifest.json) preserves the v1 tokenizer and every source/prefix digest. The grid used RTX 2050, CUDA FP16 SDPA, seed 1001, EOS disabled, 16 generated tokens, and one run per source and length. Each cell timed cached, mixed-width, and canonical in that order, then independently replayed them for diagnostics. Eight KV channels from the first head of each layer and full logits were compared at aligned histories. The raw local ledgers retain exact generated IDs. The public [cell ledger](../../experiments/phase10/qwen25-v2/cells.json) records output hashes, mismatch positions, margins, and admitted and rejected arms.

| Input tokens | Evaluated | Canonical exact | Mixed-width exact | Maximum mixed decode width |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 5 | 5/5 | 4/5 | 5 |
| 512 | 5 | 5/5 | 4/5 | 5 |
| 1,024 | 5 | 5/5 | 4/5 | 5 |
| 2,048 | 0 | — | — | — |
| 4,096 | 0 | — | — | — |

All 15 completed cells reproduced the outputs within each arm's separate diagnostic replay. All 15 canonical pairs preserved exact greedy output and showed no sampled aligned KV difference. Mixed-width generation diverged only on the low-overlap source in this grid.

| Input tokens | First output mismatch, zero-based | First aligned sampled KV and full-logit difference, absolute position | Largest aligned sampled KV absolute error | Largest aligned full-logit absolute error |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 3 | 256 | 0.0048828125 | 0.0166015625 |
| 512 | 1 | 512 | 0.005615234375 | 0.015625 |
| 1,024 | 1 | 1,024 | 0.00439453125 | 0.015625 |

At 2,048 inputs, the first cached arm finished before the mixed-width arm encountered the VRAM gate. The later cells had 930,820,916 free device bytes against 1,646,133,248 required. At 4,096 inputs the gate required 4,432,723,968 free device bytes, above the card's reported total. The probe preserves both the first partial cell and the later rejected cells.

The [summary](../../experiments/phase10/qwen25-v2/summary.json) reports per-length medians and memory maxima. For example, at 1,024 inputs median cached, canonical and mixed-width decode rates were 16.33, 17.14 and 18.73 tokens/s, with median TTFT 0.332, 0.334 and 0.404 seconds. This fixed-order, one-repetition grid includes mixed-width correctness failures. These rates are descriptive. At 1,024 inputs the maximum logical KV payload was 12.19 MiB, about 1.29% of resident parameter bytes. The 128-token, three-repetition extension was outside this completed grid.

## Reproduction

Run from the repository with the verified snapshot already present. Use fresh output paths and run each subprocess sequentially after the previous one exits.

```powershell
$env:HF_HUB_OFFLINE = '1'
$dest = 'results/phase10-3-loading-v1'
New-Item -ItemType Directory -Force $dest | Out-Null
$opts = @('--candidate','experiments/phase10/qwen25-v1/checkpoint.json','--checkpoint','models/qwen2.5-0.5b/060db6499f32faf8b98477b0a26969ef7d8b9987','--authorized-local')
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase10_3_profile "$dest/cuda-trace.jsonl" run @opts --device cuda --smoke --output "$dest/cuda-smoke.json"
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase10_3 @opts --device cuda --paired --output "$dest/cuda-paired.json"
.\.venv-phase9\Scripts\python.exe -m benchmarks.phase10_3_profile "$dest/cpu-trace.jsonl" run @opts --device cpu --dtype bfloat16 --smoke --output "$dest/cpu-smoke.json"
.\.venv-phase9\Scripts\python.exe -m benchmarks.phase10_3_export $dest experiments/phase10/loading-feasibility-v1 experiments/phase10/qwen25-v2 --frozen-inputs experiments/phase10/qwen25-v1/inputs.json
```

The result extends pretrained evidence for this Qwen configuration in a weight-dominated regime. Phase 10.4 has a separate authorization and feasibility gate for a pinned Llama 3.1 8B representation and placement. Qwen3-0.6B remains [analytical](qwen3-0.6b-feasibility.md).

The mixed-width arm had an aligned sampled KV and full-logit difference in every evaluated sequential cell. Across the whole grid, the maximum sampled KV error was 0.0341796875 and the maximum full-logit error was 0.05078125. At the first output divergence for 256, 512, and 1,024 inputs, the cached versus mixed top-two margins were respectively 0 versus 0.015625, 0.015625 versus 0, and 0 versus 0. The last comparison has tied top scores in both arms and different selected IDs. Canonical showed no sampled KV or aligned full-logit difference in this grid.

## Fresh process boundary probe

One natural-source cell at 2,048 inputs was frozen separately. Start a fresh subprocess for every arm of each pass, with the standard loader and the same memory and diagnostic policy. This targets allocator residency observed in the sequential grid. The [fresh protocol](../../experiments/phase10/qwen25-v2/fresh-protocol.json) fixes source identity, order, budget, and stop rule. Keep this timing separate from the sequential medians.

```powershell
$fresh = "$dest/fresh"
New-Item -ItemType Directory -Force $fresh | Out-Null
$freshOpts = @('--protocol','experiments/phase10/qwen25-v2/fresh-protocol.json','--candidate',$opts[1],'--checkpoint',$opts[3])
foreach ($pass in 'timing','diagnostics') {
    foreach ($arm in 'cached','experimental_mixed_width','canonical_adaptive') {
        $file = "$fresh/$pass-$arm.json"
        .\.venv-cuda\Scripts\python.exe -m benchmarks.phase10_3_fresh @freshOpts --method $arm --pass $pass --output $file
        if ($LASTEXITCODE -ne 0 -or (Get-Content $file -Raw | ConvertFrom-Json).status -ne 'measured') { return }
    }
}
```

Re-run the export command after the boundary probe. Intermediate diagnostic tensors stay within the ignored results directory.

All six fresh subprocesses passed admission. The natural-source 2,048-input outputs matched across all three arms and in each arm's independent diagnostic replay. The mixed-width arm executed width-five decode forwards. This single-source result has its own [evidence record](../../experiments/phase10/qwen25-v2/fresh-results.json). Cached, canonical and mixed-width decode rates were 7.52, 5.77 and 5.95 tokens/s in that order. Separate process starts, model loads, and cold caches preclude combining these rates with the sequential timings.

At 2,048, the first mixed-width sampled KV and aligned full-logit differences both appeared at predictor position 2,048. Canonical replay showed neither difference. The sampled numerical differences in the mixed-width arm did not change its 16 generated IDs in this cell.
