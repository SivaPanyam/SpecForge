# Phase 4 hardware validation

Use the locked local CPU and CUDA environments with both pinned checkpoints. The harness verifies both weight digests and checks free host RAM and VRAM before loading. The target loads first and both models use the same precision within a run. Reference checks compare raw IDs across cached autoregression, SpecForge speculation and Transformers greedy on short, repetitive, code and long contexts. The real stochastic check verifies repeatability and streaming within the speculative path, and compares aligned processed probabilities on a small block against independent uncached forwards.

```powershell
$t = 'models/tokenizers/SmolLM2-360M'
$d = 'models/tokenizers/SmolLM2-135M'
.\.venv-phase1\Scripts\python.exe -m benchmarks.phase4_speculative --target $t --draft $d --device cpu --validate-only --output results/phase4-cpu.json
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase4_speculative --target $t --draft $d --device cuda --output results/phase4-cuda.json
```

The exploratory CUDA sweep uses seven fixed prompts spanning one-token, 128-token and 512-token contexts, general language, code, math and repetition. Each case pairs cached target-only decoding with one fixed draft length. It uses one warmup and three measured pairs, with mode order randomized from a fixed seed. The measured requests sample at temperature 0.8, top-k 24 and top-p 0.9. EOS is disabled for an identical 12-token budget. Stochastic sequences can differ by method. Compare within-pair end-to-end ratios and show the range. The same non-profiled model and allocator remain resident between trials; CUDA synchronization at profiled forward/stage boundaries is included in latency. Model loading and warmup are separate. The cached target comparison runs while both models are resident, so the cached baseline memory includes draft weights.

Raw JSON captures each run, stage timings, rollback cursor metadata, memory, round counts, and scored positions. The separate summary contains medians, variability, accepted proposal fraction, correction and bonus frequencies, and peak memory. The accepted fraction includes proposals discarded after the first rejection for this throughput analysis. Validation and benchmark results are summarized in [project state](../PROJECT_STATE.md).

## Observed results

The full RTX 2050 sweep completed 84 measured pairs. Median paired throughput ratios were 0.825×, 0.711×, 0.708× and 0.542× for lengths 1, 2, 4 and 8. At length eight, the aggregate median draft time was 2.73 s per request, versus 0.438 s for target verification and 2.04 ms for cache synchronization. Lower target call counts did not offset the serial draft work on this workload. [Detailed figures and interpretation](../PROJECT_STATE.md#real-model-validation-and-timing)
