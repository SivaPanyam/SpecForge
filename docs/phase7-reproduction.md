# Phase 7 reproduction

Use the pinned SmolLM2 checkpoints and existing CPU/CUDA environments. Retrieve only the five small plaintext editions listed in the [manifest](../experiments/phase7/manifest.json). A mutable upstream file must match the manifest's content hash before it can reproduce the frozen run.

```powershell
New-Item -ItemType Directory -Force data/phase7 | Out-Null
foreach ($id in 11,84,1342,1661,345) {
    curl.exe --fail --location --output "data/phase7/$id.txt" "https://www.gutenberg.org/cache/epub/$id/pg$id.txt"
}
.\.venv-phase1\Scripts\python.exe -m benchmarks.phase7_design --output results/phase7-reproduced
```

Preparation saves fixed token windows and integrity-checked indexes. A reproduction receives a new timestamp. Verify every source revision, prompt hash and index digest against the published manifest, then use the original manifest bytes in the reproduced folder to reproduce the original run identity.

```powershell
$run = 'results/phase7-reproduced'
Copy-Item experiments/phase7/manifest.json "$run/manifest.json"
$sha = (Get-FileHash "$run/manifest.json" -Algorithm SHA256).Hash.ToLower()
.\.venv-phase1\Scripts\python.exe -m benchmarks.phase7_run --directory $run --manifest-sha256 $sha --cpu-smoke
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase7_run --directory $run --manifest-sha256 $sha
.\.venv-phase1\Scripts\python.exe -m benchmarks.phase7_analysis --directory $run --output "$run/summary.json"
python -m benchmarks.phase7_figures --directory $run --output "$run/figures"
```

Plotting uses Matplotlib 3.10.9 in a separate Python environment from the benchmark. Run CUDA serially on the declared hardware. Resume by repeating the command with the same directory and hash. Each completed prompt/repetition block is checkpointed with its full arm order and matched baseline. Existing blocks and checksummed calibration snapshots are reused. A positive `--runtime-minutes` can stop at a block boundary, after which the ledger identifies missing blocks. The runner never changes the frozen workload matrix to fit a shortened invocation.

Raw `raw/*.json` records are grouped by prompt and repetition. Warmup blocks remain archival and are excluded from analysis. Request elapsed time includes cache work, sampling, streaming reconstruction, and device synchronization from engine entry through final event. With fixed token-ID inputs, tokenization is outside this duration. TTFT is time until the first committed token. TPOT is remaining request time after first emission divided by output tokens after the first, and includes final text work. Throughput is committed tokens divided by elapsed seconds. Draft and verification times sum their recorded round components. Forward counts and target positions include prefill. Unsupported draft position metrics are null where the adaptive engine lacks forward traces. End-to-end duration includes text reconstruction but the existing engine does not independently time its final decode call.

Record pass/fail and missingness by planned block. Confidence intervals resample by original source document. The hindsight oracle compares only B0 and B7 on identical blocks because those two fixed arms are present on the full primary grid. It uses observed paired latencies and never feeds decisions back into inference. [Frozen protocol](phase7-experiment-design.md) · [Research report](../research/phase7-results.md)

To replay the recorded calibration instead of fitting a fresh snapshot, copy `experiments/phase7/calibration-*.json` into the reproduced run directory before running CUDA. The runner validates each snapshot against the models, runtime, index and sampling identity. The retained [CUDA setup record](../experiments/phase7/cuda-setup.json) pins the snapshots' hashes and records the initial model, index and calibration durations.

For an adaptive mismatch, run the untimed diagnostic after the primary sweep. It replays the archived schedule, captures the two competing logits at the first divergent position, and compares standalone cached, fixed linear and cached-only adaptive paths. The diagnostic loads the pinned target alone and writes a local file.

```powershell
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase7_diagnose --directory $run --block dracula-long--00 --arm B10 --output "$run/diagnosis.json"
```

A nonzero runner exit indicates missing blocks or invalid arm records. Recorded blocks remain available for analysis and are never overwritten on resume.

## Historical checkout

Reproducing the original v1 timing and calibration policy requires the Phase 7 implementation at commit `3c45789ff81e309eb194c162b89678ff810cd556`. The current adaptive greedy engine uses a different target schedule and rejects historical greedy calibration identities. Use the [separate Phase 7.1 procedure](phase7-v2-validation.md) for the current policy and the extended archived-path replay.
