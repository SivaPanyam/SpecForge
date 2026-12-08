# Phase 6 benchmark

The harness compares cached target-only, fixed length-four neural speculation, fixed length-four linear retrieval, the adaptive controller, adaptive without the extra CUDA memory cap, and adaptive without switching hysteresis. The hard free-memory ceiling and reserve remain in both ablations.

```powershell
.\.venv-phase1\Scripts\python.exe -m benchmarks.phase6_adaptive --device cpu --cpu-smoke --output results/phase6-cpu.json
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase6_adaptive --device cuda --output results/phase6-cuda.json
```

The default CUDA run warms every path once and measures three repetitions per held-out prompt. It calibrates on distinct short and medium prompts. Method order is shuffled within each comparison block with seed 610. Generation emits eight tokens, with EOS disabled for the timing workload. Targets share the same local checkpoint, dtype and sampling settings. Both models stay resident throughout the comparison. CUDA synchronizes during profiling and resets allocator peaks before each measured request. Tests exercise EOS and context edges separately.

Per-run JSON records token parity, elapsed time, TTFT, method selection, controller and transition cost, accepted and committed counts, fallback reasons, prediction absolute errors and measured memory. Paired speedup uses cached latency from the same prompt and repetition. Controller errors compare the selected arm's predicted round time with actual elapsed round time. Calibration and the condensed hardware/performance summary are saved separately. Run-level artifacts stay under the ignored `results/` directory. [Project results](../PROJECT_STATE.md)

## Measured results

The RTX 2050 run used Windows, PyTorch 2.11.0+cu128, Transformers 5.6.2 and FP16 weights. The snapshot contains 18 arm/bucket estimates from 214 finalized calibration rounds. Neural entry estimates ranged from **79.2 to 189.2 ms** across the calibrated lengths and contexts. The snapshot round-trip preserved all values.

| Arm | Tokens/s | Median paired speed | Median first token ms | Median controller ms/request | Switches | Fallbacks | Peak allocation MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0 · Cached | 16.27 | 1.00× | 70.33 | — | 0 | 0 | 989.91 |
| B1 · Neural, length 4 | 11.47 | 0.79× | 368.72 | — | 0 | 0 | 992.86 |
| B2 · Linear retrieval, length 4 | 22.92 | 1.33× | 127.61 | — | 0 | 0 | 989.79 |
| B3 · Adaptive | 15.33 | 0.93× | 73.83 | 7.37 | 6 | 3 | 989.79 |
| B4 · Adaptive, no soft memory cap | 15.80 | 0.95× | 73.38 | 7.77 | 6 | 3 | 989.79 |
| B5 · Adaptive, no hysteresis | 16.69 | 1.04× | 73.82 | 6.97 | 9 | 3 | 989.79 |

All 72 measured trials matched cached target token IDs, 12 trials per arm. Peak reservation was 1022 MiB and peak host working set was 2492.25 MiB. Both models remained resident. The gated and ungated arms made the same choices at this memory footprint. Unit tests independently force rejection under the hard ceiling.

B3 selected cached for 87 of 96 rounds and length-two retrieval for nine. Three retrieval lookups missed and used cached steps. The six successful lookups accepted zero proposals. Median absolute round prediction error was 42.45 ms. B3's paired ratios ranged from 0.64× to 1.05×. The B3 median over the three repeats was below cached for every prompt. The default policy missed the favorable code case, where fixed retrieval reached 2.63×. On the long case, fixed retrieval reached 1.65×, default adaptive reached 0.94×, and adaptive without hysteresis reached 1.59×. B5 selected cached 75 times and retrieval 12 times, and its median absolute prediction error was 34.81 ms. Median transition time per request across all held-out adaptive runs rounded to 0 ms because most requests never switched.

The conservative policy avoided neural drafting on this held-out grid but failed to identify the best retrieval opportunities in time. The 8-token budget makes both transition delay and time to first token visible. This four-prompt speed comparison is exploratory. Phase 7 should predeclare larger disjoint prompt groups and budget strata, quantify paired confidence intervals, and test whether agreement signals predict when retrieval can repay transition and controller cost.

Use the generated `results/phase6-cuda.calibration.json` and `results/phase6-cuda.index.sfi` together with both pinned checkpoint revisions when reproducing a calibrated CLI request. The measured sweep preceded the additional executed-arm and proposal-count fields and index export. Final pretrained smoke checks exercise the same engine with those fields. Raw per-run logs, snapshot and summaries remain under `results/`.
