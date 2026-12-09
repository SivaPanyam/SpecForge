# Phase 7.1 independent v2 validation

The new policy is `phase7-parity-v2` and rejects v1 greedy calibration estimates because target execution cost changed. The v2 manifests retain the original SHA-256 `8cb49c2e3b4e34bf1ed4d2f24122ec3155bcb1d00bd6af8478efc5ff1eb92673`, record the repair Git revision and source hashes, and keep the pinned model revisions, CUDA FP16, SDPA, prompt IDs, token budgets and index bytes.

The parity check evaluates each of the originally planned prompt/arm cells, including the two natural-EOS blocks. It uses one run per cell for correctness. After the full gate passes, the independent timing grid reruns cached and every enabled adaptive arm with five paired repetitions and one warmup per fixed-budget cell, plus the two original EOS checks. The fixed comparison arms were exercised in the parity grid. V2 calibration is collected before parity and reused byte-for-byte for timing. The frozen Phase 7 v1 raw records and results remain historical.

```powershell
$old = 'results/phase7-v1'
$parity = 'results/phase7-v2-parity'
$timing = 'results/phase7-v2-performance'
.\.venv-phase1\Scripts\python.exe -m benchmarks.phase7_v2 --source $old --output $parity
$sha = (Get-FileHash "$parity/manifest.json").Hash.ToLower()
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase7_run --directory $parity --manifest-sha256 $sha
.\.venv-phase1\Scripts\python.exe -m benchmarks.phase7_run --directory $parity --manifest-sha256 $sha --cpu-smoke
.\.venv-phase1\Scripts\python.exe -m benchmarks.phase7_v2 --source $old --parity $parity --output $timing
$sha = (Get-FileHash "$timing/manifest.json").Hash.ToLower()
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase7_run --directory $timing --manifest-sha256 $sha
python -m benchmarks.phase7_analysis --directory $timing --output "$timing/summary.json"
```

Preparation of the timing grid refuses a missing or invalid parity cell. The runner checks the versioned engine source and backend before using the new manifest. The timed comparison uses cached target-only as its paired denominator. Percentile intervals use 5,000 bootstrap draws from the same six source clusters. The raw outputs, ledgers, and diagnostic traces stay in the ignored local results directories. [Numerical contract](numerical-correctness.md)

## Frozen-matrix parity results

The parity run used the tested repair checkpoint `93f0c8b4a8e8bf56ae86cc9fed52aa2cbc8312a9`. Its manifest SHA-256 is `141042eafa30d571e8ee18ce62b2060bbe49e940ab9c447f82209ce0c9f9d550`. Preparation completed locally at 2026-12-08 14:31:38 UTC. The retained `frozen_utc` field describes the original workload freeze. The v2 timing manifest separately records its own creation timestamp.

All **10/10 planned blocks** passed. The exact token comparison covered **54 fixed-budget arm executions** and **six natural-EOS arm executions**, with zero invalid records. The natural-EOS runs matched and reached their budget. A separate deterministic test terminated on an accepted EOS token and checked that it remained pending. All **21 adaptive parity executions** matched cached target-forward counts, processed positions and final committed/resident cursors. The repaired adaptive runs on the original Dracula case generated all 128 matching tokens, with 128 target forwards and 1,151 processed positions each.

The [parity manifest](../experiments/phase7-v2/parity-manifest.json), [setup](../experiments/phase7-v2/parity-setup.json), and [summary](../experiments/phase7-v2/parity-summary.json) document the validation. Historical v1 failures are unchanged.

## Independent timing results

The independent timing manifest SHA-256 is `f339cea9ce17c1f94483d681f98eec1827dfec01d5c3814274a0e6494d7c242b`. All 50 blocks completed in 34.27 minutes. All 135 measured fixed-budget arms and four EOS-enabled arms passed exact token parity. Every measured adaptive arm matched its paired baseline's target forward count, processed positions, and final cache cursor.

| Method | Valid pairs | Tokens/s | Paired speedup | 95% interval | Latency ms | TTFT ms | Controller ms | Switches | Fallbacks | Peak allocated MiB |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cached | 40/40 | 2.86 | 1.000× | [1.000, 1.000] | 6866 | 438 | — | 0 | 0 | 1175.1 |
| Default adaptive | 40/40 | 2.75 | 0.975× | [0.947, 0.984] | 8345 | 407 | 85.28 | 171 | 159 | 1175.1 |
| No hysteresis | 40/40 | 2.65 | 0.949× | [0.881, 0.998] | 7438 | 417 | 89.00 | 400 | 278 | 1175.1 |
| No soft cap | 15/15 | 4.71 | 0.902× | [0.800, 0.959] | 6048 | 237 | 64.04 | 36 | 35 | 987.3 |

Latency, TTFT, throughput and controller time are request medians. Paired speedup is the median of within-pair ratios. The soft-cap ablation ran on the three original eligible sources. Peak CUDA reservation was 1790.0 MiB and peak host working set was 2322.1 MiB. Default adaptive added a median 227.8 ms against its paired cached baseline. Its median transition time was 0.191 ms per request. It selected 1,039 cached, 15 neural and 445 retrieval rounds. No target cache reconstruction occurred. The historical default adaptive ratio was 1.001× over 36 valid pairs. The independent v2 comparison includes every pair, so the difference between the two pooled ratios cannot isolate an implementation-only cost.

[Timing manifest](../experiments/phase7-v2/performance-manifest.json) · [Timing setup](../experiments/phase7-v2/performance-setup.json) · [Timing summary](../experiments/phase7-v2/performance-summary.json) · [Checksums](../experiments/phase7-v2/checksums.json)

All 89 offline tests passed, including the previous 85. The separate pinned CUDA stochastic smoke passed three-way greedy parity, seeded streaming repeatability, and target-probability alignment. The largest observed alignment error at the two checked positions was 0.000812 against the existing 0.03 tolerance. Both checked residual distributions normalized to 1.0. The stochastic checks compare laws and same-engine repeatability.
