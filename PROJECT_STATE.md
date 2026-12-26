# Project state

## Phase 10.5 controlled cache-dominated parity

The RTX 2050 fixed-batch study completed all 36 primary comparisons. Canonical matched 36/36 whole batches and all 1,152 repeated row comparisons. Synchronized mixed width matched 3/36 whole batches and 1,071/1,152 row comparisons. Neither candidate reduced target decode calls in the primary grid. The 139-test baseline and 148-test expanded offline suite passed. The updated manuscript built and was visually checked. [Phase 10.5 report](research/phase10/phase10-5-final-report.md)

## Phase 10.4 cache-dominance feasibility

Dense CUDA FP16 SmolLM2-135M crossed the same-device occupied-cache threshold at 365 positions per row in a batch of 32 distinct prompts. The 384-input run passed and 512 was rejected by admission. Width-five controls diverged in one row at each tested context. The local offline suite passed 139/139 (135 baseline plus four fixtures). The release check verified 31 evidence rows, 81 Markdown files and both historical inventories. Tectonic built the updated manuscript. [Phase 10.4 feasibility report](research/phase10/phase10-4-feasibility-results.md)

Phases 0–6 are complete. Current acceptance and measured results are recorded below. See [roadmap](ROADMAP.md), [architecture](docs/architecture.md), [literature review](research/literature_review.md), [methodology](research/methodology.md), [models](docs/models.md) and [environment](docs/environment.md).

## Phase 0 environment snapshot

Native Windows 26H2 build 26300 x64. Intel Core i5-12450H with 12 logical processors and AVX2, 15.71 GiB visible RAM (1.82 GiB free at inspection), and 70.0 GiB free disk. RTX 2050 with 4 GiB and driver 610.88. Driver CUDA and nvcc both report 13.3. Python 3.12.10, PyTorch 2.11.0+cpu, Transformers 5.6.2 and tokenizers 0.22.2. The CPU torch wheel cannot use CUDA. WSL2 is unverified after access denial. No CUDA wheel, quantization package, corpus or checkpoint weights were downloaded.

## Commands and evidence

| Activity | Commands or operation |
| --- | --- |
| Workspace and Git | PowerShell Get-ChildItem, git status --short --branch, git --version, git init -b main (approved write to .git) |
| Host | nvidia-smi, nvcc --version, wsl --list --verbose, Get-CimInstance, registry lookups, Get-PSDrive C and Python ctypes calls to GlobalMemoryStatusEx and IsProcessorFeaturePresent |
| Tool inventory | Get-Command, py -0p, python --version, code --version, uv --version and python -m pip show |
| Model metadata | curl.exe probe followed by approved Invoke-RestMethod to the public Hub file-tree API for four models |
| Build and checks | python -m venv --system-site-packages .venv, venv pip install --no-build-isolation --no-deps -e ., python -m unittest discover -s tests -v, pip check and an offline tiny Transformers CPU forward probe |

## Next authorized phase after review

1. Implement typed model/tokenizer loading and generation settings with explicit device, dtype, pinned checkpoint revision and local-weight support. Use pretrained forwards with a small offline fixture for integration.
2. Implement batch-one, uncached autoregression with greedy, temperature, top-k, top-p, per-request seeds, EOS and token-budget enforcement.
3. Implement streaming from the same token loop and verify token parity with collected generation. Cover empty input policy, zero budget, stopping and invalid settings.
4. Compare greedy output with a reference Transformers path under matched settings and validate sampling and RNG behavior. Record tested commands and update the state and changelog. Defer caching and GPU profiling to Phase 2.

Resolve CUDA wheel compatibility before GPU measurements and assess available CPU RAM before pretrained model loading. For the first pretrained smoke run use the SmolLM2 target alone and pin its revision. The first GitHub Actions run was pending at this Phase 0 checkpoint.

## Initialization checks

The editable build initially failed when setuptools expanded braces in the managed sandbox TEMP path. Retrying with TEMP and TMP set to .venv\tmp built and installed specforge 0.1.0.dev0. Both unittest checks passed. The shared environment's pip check reported 12 inherited conflicts involving unrelated global packages, including FastMCP, Google ADK, Gradio and OpenTelemetry. Package-only validation uses an isolated wheel install to separate project dependencies from the global package inventory.

A weight-free CPU probe instantiated a one-layer Transformers Llama model from configuration, forwarded token IDs [1, 2, 3] with caching disabled, and verified a finite logit tensor of shape [1, 3, 32]. The GPU probe reported CUDA unavailable in PyTorch. The GitHub Actions YAML parsed and the Windows/Linux matrix was verified locally.

The isolated check passed. Built the standard wheel with pip wheel --no-build-isolation --no-deps, created .venv\package-check with python -m venv, installed the wheel with pip install --no-index --no-deps, and ran pip check and python -I -m unittest discover -s tests -v. No broken requirements were found and both tests passed from the installed wheel.

**Phase 0 complete.** Phase 1 awaits the next implementation prompt.

## Phase 1 · uncached baseline

The local phase-0 tag points to b845b5e65680eae397b8dca40d7573d55ad95a95. The tracked checkpoint held 22 intended files and the staged set was empty. The two Phase 0 tests passed again from its isolated wheel. GitHub reported [Initialization run 48012704053](https://github.com/SivaPanyam/SpecForge/actions/runs/48012704053) successful. Phase 1 validation ran locally.

The host recheck found 1,387,102,208 bytes of RAM available and 74,148,818,944 bytes free on C: at inspection. The RTX 2050 reported 3,954 MiB of its 4,096 MiB free, compute capability 8.6, driver 610.88 and nvcc 13.3.73. The Phase 0 development venv still exhibited the same 12 inherited conflicts. The new isolated Phase 1 CPU venv has include-system-site-packages=false, uses uv.lock, and passed uv pip check for all 41 installed packages. The base Python installation was left intact.

Implemented the typed model and tokenizer adapter, stable greedy/categorical sampler, shared stream and collector, and CLI. The smoke harness and CUDA probe are opt-in. See [engine semantics](docs/autoregression.md), [environment](docs/environment.md) and [model pins](docs/models.md). The approved target download matched its pinned SHA-256. Draft assets were limited to tokenizer and configuration metadata.

The locked CPU suite passed all 18 offline tests. Exact GPT-2 fixture greedy token parity, all-ones masks, full-prefix passes with use_cache=False, seeded sampling and UTF-8 stream reconstruction passed. Two harness issues were corrected: normalization is checked against the underlying FP32 machine epsilon, and the CLI test executes the actual module entry point with an isolated stdout capture to avoid a redundant, slow Windows import in a subprocess. The CLI test also checks exact generated text against the engine.

Tokenizer metadata and behavior matched at the two pinned revisions: all 49,152 vocabulary entries, BOS/EOS and special tokens, plus four representative multilingual, whitespace and code round trips. No draft model was loaded.

## Phase 1 command record

| Work | Commands |
| --- | --- |
| Checkpoint and Phase 0 recheck | git status --short --branch, git diff --cached --name-only, git ls-tree, git tag phase-0 b845b5e, isolated python -I -m unittest discover -s tests -v and GitHub Actions run/job reads |
| Host and dependency inspection | nvidia-smi --query-gpu, nvcc --version, host pip check, Python psutil/Windows memory probes and disk_usage |
| Isolated CPU install | uv lock --python 3.12, uv sync --locked --extra inference --python 3.12, uv pip check --python .venv-phase1\Scripts\python.exe |
| Artifact verification | Hub metadata API, pinned tokenizer/config downloads, curl.exe pinned target download, Get-FileHash, and range requests to recover the official CUDA wheel |
| Offline and CLI checks | unittest discovery in the locked venv, python -m specforge generate --help, workflow YAML parse and git diff --check |
| Pretrained smoke | benchmarks/phase1_smoke.py with the local target and draft tokenizer paths, device-specific dtype, and a local results path |

## Pretrained CPU smoke result

The pinned SmolLM2-360M passed exact same-device Transformers greedy equivalence and streamed/collected equivalence at all three budgets on CPU BF16. Seeded categorical repeats also matched. Each run used a seven-token prompt and made one uncached forward pass per generated token. The target loaded in 2.36 s after checksum verification. Pre-load available RAM was 1.78 GiB, free disk was 65.27 GiB, and maximum observed process working set was 1.00 GiB.

| Generated tokens | Uncached forwards | Generation seconds | Tokens/s |
| --- | ---: | ---: | ---: |
| 8 | 8 | 31.962 | 0.250 |
| 16 | 16 | 33.885 | 0.472 |
| 32 | 32 | 289.338 | 0.111 |

Each budget has one observation, with no warmup schedule. The CPU run overlapped the CUDA wheel transfer and showed substantial timing variability. Raw local JSON is at results/phase1-cpu.json.

The isolated CUDA venv passed dependency validation after uv pip install --offline --no-deps from the SHA-256-verified cu128 wheel. The CUDA probe passed FP32, FP16 and native BF16 matrix multiplication on the RTX 2050 (8.6), plus CPU matrix multiplication. PyTorch reported runtime 12.8 and 3.23 GiB free device memory after initialization. The probe's raw local JSON is at results/phase1-cuda-probe.json.

## Pretrained CUDA smoke result

SmolLM2-360M on the RTX 2050 (FP16) passed exact same-device Transformers greedy parity, streamed/collected parity and seeded categorical repeatability. Pre-load RAM was 2.64 GiB available, disk was 56.14 GiB free, and VRAM was 3.23 GiB free. The target loaded in 3.91 seconds after verifying the checkpoint. Peak process working set was 1.87 GiB and peak torch GPU allocation was 719.9 MiB. These are single-run preliminary observations, using the same seven-token prompt as the CPU smoke. Raw local JSON is at results/phase1-cuda.json.

| Generated tokens | Uncached forwards | Generation seconds | Tokens/s | Peak torch GPU MiB |
| --- | ---: | ---: | ---: | ---: |
| 8 | 8 | 3.636 | 2.200 | 714.8 |
| 16 | 16 | 2.837 | 5.640 | 717.1 |
| 32 | 32 | 5.784 | 5.533 | 719.9 |

## Phase 1 acceptance

| Gate | Status |
| --- | --- |
| Isolated installation and dependency check | Passed for both CPU and CUDA environments |
| Offline suite, sampling and CLI | 18 of 18 passed, including tiny-model exact greedy parity and split UTF-8 streaming |
| CUDA runtime | Passed allocation and matrix multiplication in FP32, FP16 and BF16 |
| Pretrained CPU | Passed greedy reference, streaming and seeded generation |
| Pretrained CUDA | Passed greedy reference, streaming and seeded generation |
| Documentation and repository | Complete locally; Phase 0 Windows and Ubuntu CI passed, Phase 1 workflow syntax was verified locally |

Phase 1 is complete. The preliminary results use different CPU and CUDA precisions, one run per budget and no warmup schedule.

## Exact objectives for Phase 2

1. Separate prompt prefill from one-token cached decoding while preserving the public generation contract and uncached baseline.
2. Manage request-local KV tensors, attention masks and absolute positions; validate cache lengths and context boundaries.
3. Demonstrate cached and uncached greedy parity in offline and pinned-model tests on matched device and dtype, including streaming, EOS and token budgets.
4. Instrument synchronized prefill/decode timing and GPU memory, report forward-pass counts, and compare cached and uncached results across matched context lengths. Add resource guards based on measured memory.

## Phase 2 · KV-cache and profiling

The local `phase-1` checkpoint is `b9b3eccc9bf224be50f5fa8716251e91043e00ad`, identical to the accepted published commit at checkpoint creation. The staged set was empty and model files, environments and generated records were excluded. The 18 Phase 1 offline tests passed unchanged before implementation. The published Phase 1 [Offline inference run 48019821870](https://github.com/SivaPanyam/SpecForge/actions/runs/48019821870) passed. The Phase 1 raw CPU/CUDA records and target revision were verified in place, including the previous 32-token CUDA result of 5.53 tokens/s. Concurrent downloads and single observations make those historical timings unsuitable for Phase 2 ratios.

The CUDA probe again reported RTX 2050 capability 8.6, PyTorch 2.11.0+cu128, CUDA runtime 12.8 and successful native FP32/FP16/BF16 matrix multiplication. Phase 2 uses the existing dependency lock and target snapshot. The model adapter and sampler remain common to both paths. See [cache lifecycle](docs/kv-cache.md), [generation interface](docs/autoregression.md), and [profiling protocol](research/methodology.md#phase-2-paired-cache-profiling).

The first reference attempt supplied a legacy Transformers keyword unsupported by 5.6.2. It was replaced by passing the matched generation configuration directly, and the tiny harness now bounds sampling top-k to the fixture vocabulary size. First-attempt errors are retained in results/phase2-*-reference-first-attempt.json.

The expanded offline suite passed 30 of 30 tests, including the unchanged 18 Phase 1 tests. Real SmolLM2-360M cached and uncached output IDs matched the pinned Transformers reference on CPU BF16 and CUDA FP16 for the four-token compatibility workload. Streaming reconstructions and same-method seeded samples also matched. CPU verification, CUDA verification and the CUDA sweep were run sequentially. Cache-mode CLI behavior passed against a local saved tiny fixture.

### Phase 2 command record

- Revalidation and checkpoint: `git status --short --branch`, `git diff --cached --name-only`, `git ls-tree -r --name-only HEAD`, `git tag phase-1 b9b3ecc`, `git rev-parse phase-1`, and GitHub Actions run lookup.
- Tests and runtime: `.venv-phase1\Scripts\python.exe -m unittest discover -s tests -v` with offline Hub flags, and `.venv-cuda\Scripts\python.exe scripts\probe_cuda.py`.
- Real models and profiling: `python -m benchmarks.phase2_profile --target models/tokenizers/SmolLM2-360M --device cpu --dtype bfloat16 --validate-only --output results/phase2-cpu-validation.json`; then the CUDA environment ran the same module with `--device cuda --dtype float16 --output results/phase2-cuda-grid.json` and the default grid/order settings.

### Phase 2 profiling evidence

The full 20-cell CUDA FP16 grid completed on the RTX 2050 (driver 610.88, capability 8.6) with Transformers 5.6.2 SDPA and PyTorch 2.11.0+cu128. Each cell used three warmup pairs and five measured pairs, giving 100 measured pairs (200 measured runs). The audit found exact generated IDs in every pair, correct forward sizes, no failed or unsupported cases, and exact agreement between the observed cache tensor payload and the formula in every cached run. The separate CPU and CUDA reference checks both yielded token IDs [216, 33, 32, 32]. Load time after checkpoint verification was 1.61 s on CPU and 3.05 s on CUDA. The loaded two-byte model parameter payload was 723,642,240 bytes.

| Prompt:output | Median total, uncached / cached (s) | Median prefill (ms) | Median decode (s) | Median tokens/s | Positions, uncached / cached | Paired median ratio [range] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8:64 | 12.616 / 12.978 | 216 / 219 | 12.288 / 12.655 | 5.07 / 4.93 | 2,528 / 71 | 0.972× [0.868, 1.131] |
| 128:16 | 2.930 / 3.314 | 167 / 176 | 2.670 / 3.150 | 5.46 / 4.83 | 2,168 / 143 | 0.824× [0.656, 1.115] |
| 256:16 | 2.957 / 2.943 | 145 / 213 | 2.697 / 2.706 | 5.41 / 5.44 | 4,216 / 271 | 1.132× [0.822, 1.337] |
| 512:64 | 13.567 / 12.062 | 319 / 189 | 13.308 / 11.786 | 4.72 / 5.31 | 34,784 / 575 | 0.968× [0.895, 1.345] |

Each within-row pair of metrics is uncached then cached. The median of within-pair time ratios can differ from the ratio of independently computed medians, as in 512:64. Cached median paired ratios were above one in 15 of 20 cells and ranged from 0.824× to 1.132×. At 128:16 the median decode grew by about 0.48 s while prefill grew by about 0.01 s. The ratio range crossed one, and the same 16 target forwards were required in both modes. The profiling separates the affected stage, while the contribution of allocator, launch and attention costs remains undetermined.

At 512:64, both modes used 64 forwards. First-token medians were 0.323 s uncached and 0.191 s cached. Peak GPU allocation was 773.3 MiB uncached and 781.1 MiB cached across the sweep. Peak reserved memory was 1,096 MiB in both modes. Peak host process working set was 2,406 MiB during CUDA profiling. Before loading the CUDA target, the probe measured 2.73 GiB of available host RAM and 3.23 GiB free VRAM. Final cached payload at 512:64 occupied 23,552,000 bytes across 575 positions.

Raw trials are at results/phase2-cuda-grid.json, the per-cell summary at results/phase2-cuda-grid-summary.json, and CPU correctness evidence at results/phase2-cpu-validation.json. The results cover one model, device, prompt source, attention backend, precision and synchronized profiling session.

### Phase 2 acceptance and Git status

All Phase 2 gates passed: 30 offline tests, three-way greedy parity, incremental cached traces and pending/position invariants, request isolation and cleanup, streaming/EOS/context behavior, real-model CPU BF16 and GPU FP16 inference, resource and forward instrumentation, the repeated CUDA grid, CLI selection, and persistent documentation. Phase 2 was committed at the subsequent Phase 3 checkpoint. The published Phase 1 CI result is the historical checkpoint evidence. See [Phase 3 prerequisites](ROADMAP.md#phase-3-prerequisites).

Final checks: both `uv pip check --python` invocations passed for 41 packages each using the workspace cache, after the sandbox default cache denied writes. CLI help exposed both cache modes, the benchmark JSON audit passed, and git diff --check and git diff --cached --quiet succeeded.

## Phase 3 · neural drafting

Phase 2 was revalidated with all 30 offline tests and checkpointed at local tag `phase-2`, commit `b0e690256970e257162c0d03eb6ab9d7f8ae81e6`. The commit contains only reviewed Phase 2 source and documentation. Phase 1 commit b9b3ecc passed published CI on Windows and Ubuntu. Phase 3 hardware validation ran locally. The published Phase 3 commit [8576532](https://github.com/SivaPanyam/SpecForge/commit/8576532a97f8ac62df8251385fd911c8bb3c4651) passed the [Offline inference workflow](https://github.com/SivaPanyam/SpecForge/actions/runs/48029859727).

The approved 269,060,552-byte draft checkpoint matched the pinned SHA-256. Both independently loaded models reported 49,152 actual output dimensions and 49,152 shared tokenizer IDs. Fast-tokenizer normalization, mapping and special-token policies matched. Both contexts were 8,192 tokens, BOS/EOS were ID 0, and no PAD or output IDs needed masking for this pair. The engine applies the same shared mask when a pair does require one. See [proposal interface and invariants](docs/neural-drafting.md).

All 37 offline tests passed, including seven new tests covering direct replay of complete proposal vectors, temperature/top-k/top-p, special-token and padding policies, EOS/context, pending positions, cache and RNG isolation, exception cleanup, CLI loading, and compact benchmark schema. Real CPU BF16 and CUDA FP16 drafting passed greedy parity against independent uncached drafting, same-seed conditional-law repeatability, normalization and selected-token mass checks. Greedy produced [253, 1962, 338, 314] on each device. Seeded categorical IDs were [253, 2631, 282, 1109] on CPU and [2221, 1535, 30, 533] on CUDA. These are separate matched-condition repeatability checks.

### Dual-model memory

PyTorch 2.11.0+cu128, Transformers 5.6.2 SDPA, RTX 2050 FP16. The preflight used a configurable 256 MiB reserve. The draft loaded in 1.11 s on CPU. In the shared CUDA process target and draft loads took 1.46 s and 0.48 s, respectively, after artifact verification.

| Memory metric | Result |
| --- | ---: |
| Target weight payload / CUDA allocation delta | 690.12 / 704.07 MiB |
| Draft weight payload / CUDA allocation delta | 256.57 / 257.90 MiB |
| Combined parameter payload | 946.69 MiB |
| Joint allocation / reserve immediately after loading | 961.97 / 996 MiB |
| Free VRAM immediately after loading | 2.26 GiB |
| Held target KV at 512 positions | 20.00 MiB |
| Draft KV at 519 positions (one pending candidate) | 11.40 MiB |
| Peak allocated / reserved across profiling | 1,049.92 / 1,136 MiB |
| Peak host process working set during CUDA profiling | 2,424.90 MiB |

Both KV payloads matched theory in the held-target probe. The target cursor remained unchanged and the call guard observed zero target forwards during the draft request. At the probe peak, additional allocation was 79.83 MiB above the loaded-model baseline, or 59.82 MiB above the allocation while the target cache was held. The latter peak contains draft KV, activations and other live temporary tensors; the allocator counters do not isolate activation tensors. Free VRAM following the probe was 2.09 GiB.

### Draft cost and quality

Seven categories (general, technical, code, mathematics, repetitive, one-token short and 512-token long) × four lengths × three measured pairs yielded 84 measured pairs, with one warmup pair per case. All fixed-length requests generated the requested budget. The draft reports exact post-mask, post-temperature/top-k/top-p probabilities. Across the 315 sampled draft tokens, the median selected probability was 0.8505 (0.0129–1.0000).

| Length | Prefill median draft / target (ms) | Decode-step median draft / target (ms) | Draft tokens/s | Median paired r [min, max] | Greedy matching IDs / possible | Greedy matching prefix positions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 67.9 / 72.5 | — | 14.31 | — | 5 / 7 | 5 |
| 2 | 70.0 / 72.7 | 61.3 / 61.0 | 15.14 | 0.929 [0.691, 1.381] | 9 / 14 | 8 |
| 4 | 67.1 / 74.3 | 58.7 / 62.2 | 16.02 | 0.932 [0.802, 1.183] | 20 / 28 | 14 |
| 8 | 68.9 / 74.5 | 61.7 / 59.8 | 15.56 | 1.001 [0.824, 1.361] | 38 / 56 | 26 |

The median of the 63 paired draft/target step-cost ratios was 0.971 (range 0.691–1.381); the draft was cheaper in 34 pairs. Individual method medians and paired-ratio medians aggregate differently. Length one predicts directly from prefill, so there is no post-prefill ratio. Eight-token greedy common prefixes ranged from zero to eight positions across categories. The long prompt matched the first eight greedy tokens while its median sampled-step ratio was 1.283. Greedy common-prefix agreement and sampled step cost are different diagnostics. This near-target draft cost makes overall speculative gains uncertain on this GPU. Phase 4 needs measured target block verification and acceptance before drawing a speed conclusion.

Raw local measurements are results/phase3-cpu.json and results/phase3-cuda.json. The sweep is limited to one matched model pair, one GPU, seven prompts, one precision, one warmup and three repetitions.

### Commands and acceptance

- Phase 2 verification: `git diff --check`, `python -m unittest discover -s tests -v`, `git add` with the reviewed Phase 2 file list, `git commit`, local `git tag phase-2`, and `git rev-parse phase-2`.
- Artifact and environment: pinned Hub tree metadata lookup, approved curl checkpoint download and Get-FileHash, plus `nvidia-smi`. Dependency definitions and global installations remain unchanged.
- Phase 3: offline `python -m unittest discover -s tests -v`, then `python -m benchmarks.phase3_draft` on CPU and CUDA sequentially, raw JSON audit, `git diff --check` and `git diff --cached --quiet`. Reproduction commands are in [environment](docs/environment.md#phase-3-neural-draft-validation).

Phase 3 passed all acceptance gates. Phase 4 prerequisites are paired vocabulary/mask reuse, retained conditional q, cache synchronization semantics and exact verification/residual correctness fixtures. See [roadmap](ROADMAP.md#phase-4-starting-prerequisites).

Final checks also exercised the real offline CUDA draft CLI. The prompt “The future of AI is” proposed [441, 2408, 2437, 30], decoded to “ not yet clear.”, and reported four forwards with one pending token. Both isolated dependency checks passed for 41 packages each using the existing workspace uv cache.

## Documentation maintenance

Completed changes include a review of tracked Markdown and a verified push to GitHub. See [documentation and publishing](AGENTS.md#documentation-and-publishing).

## Phase 4 · exact neural speculation

The existing 37 tests passed again before implementation. The local phase-3 tag points to the published implementation commit `8576532a97f8ac62df8251385fd911c8bb3c4651`. Phase 3 passed its Windows and Ubuntu GitHub jobs. Phase 4 reuses the same pinned, checksum-verified model artifacts and isolated environments.

Added a separate speculative generation mode over the existing sampling law and full-attention cache. Each round has an independently seeded draft stream, one aligned target scoring block, and separate target/draft cache transactions. Target verification can retain an accepted prefix, emit one residual correction or target bonus, then recover both pending-token cursors. Only committed IDs enter the stream. See [speculative decoding](docs/speculative-decoding.md), [verification math](docs/verification-math.md), and [cache transactions](docs/cache-transactions.md).

All 50 offline tests passed, including all 37 prior tests. Scripted coverage checks first, middle and final rejection, exact residual and bonus handling, EOS/budget edges, alignment against full-prefix scoring, rollback, cancellation, and failures after cache writes. The finite-vocabulary test drew 2,500 sequences for each of three conditional models, with a predeclared maximum-bin tolerance of 0.04. Maximum absolute deviations were 0.0132 for identical laws, 0.0116 for partial overlap and 0.0150 for strongly differing laws.

### Commands

- `git status --short --branch`, `git log -4 --oneline`, and `git tag phase-3 8576532` verified and checkpointed the starting state.
- `.venv-phase1\Scripts\python.exe -m unittest discover -s tests -v` ran the regression and expanded suites with offline Hub flags.
- `python -m benchmarks.phase4_speculative` ran the pinned CPU validation followed by the CUDA validation and timed sweep. See [exact commands and measurement definitions](docs/phase4-benchmarking.md).

### Real-model validation and timing

All four greedy prompts per device matched cached target-only and Transformers generation exactly. CPU BF16 used 1-, 13-, 24- and 128-token prompts; CUDA FP16 also covered 512 tokens in place of 128. Each device passed a six-token stochastic smoke test, repeatability and stream reconstruction. The independently rescored distributions differed by at most 0.023151 on CPU and 0.000812 on CUDA in the two checked positions. Both were below the predeclared 0.03 alignment threshold. The first p distribution matched exactly on both devices. The residual normalized to 1.0 at every checked position with positive mass. The verifier preserves the computed aligned target law within finite precision; greedy parity and model-level numeric differences were checked separately.

CUDA used the RTX 2050, driver 610.88, Torch 2.11.0+cu128 and Transformers 5.6.2 SDPA. Both weights stayed resident for the comparison. Free CUDA memory was 3.23 GiB before loading and 2.26 GiB after loading. The measured loads took 2.70 s (target) and 0.93 s (draft) on CUDA. CPU loads took 1.31 s and 0.45 s. Every one of the 84 timed pairs generated the full 12-token budget, and the raw audit confirmed both committed cursors matched after every round.

| Draft length | Cached target tokens/s | Speculative tokens/s | Median paired ratio [range] | Accepted / proposed | Verification s/request | Draft s/request | Peak allocated MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 9.95 | 7.44 | 0.825× [0.590, 1.436] | 81.1% | 0.715 | 0.649 | 1,050.0 |
| 2 | 8.70 | 5.82 | 0.711× [0.386, 1.205] | 68.1% | 0.605 | 1.118 | 1,050.0 |
| 4 | 8.08 | 4.62 | 0.708× [0.322, 1.031] | 58.2% | 0.497 | 1.621 | 1,050.0 |
| 8 | 6.30 | 2.84 | 0.542× [0.227, 1.034] | 41.2% | 0.438 | 2.733 | 1,050.0 |

These are per-method medians and medians of within-pair ratios. Each length has 21 measured pairs over seven prompts, with one warmup pair per prompt. The draft-time column excludes the separately recorded draft prefill. At length eight, target calls fell from 12 to a median of five, including prefill. Draft calls reached a median of 19, including prefill. Median cache synchronization was 2.04 ms per request and decision time 55.6 ms, compared with 2.73 s drafting. Median target block time at this length was 146 ms per round, while draft work took 728 ms per round. Declining accepted fraction and increasing serial draft work outweighed saved target calls. Length one had the best paired median in this experiment. Target-to-speculative median first-token latency rose from 115 to 315 ms at length one and from 168 to 1,569 ms at length eight. Peak reserved memory was 1,144 MiB and peak host process working set was about 2.41 GiB.

Raw artifacts are results/phase4-cpu.json and results/phase4-cuda.json. The separate hardware summary is results/phase4-cuda-summary.json. This paired comparison covers one GPU, one model pair, fixed lookahead and a short, EOS-disabled timing budget. See [measurement protocol](docs/phase4-benchmarking.md).

### Phase 4 acceptance

All acceptance gates passed. The offline suite has 50 passing tests, and the pinned CPU and CUDA real-model checks passed. The 28 CUDA cases produced 84 measured pairs, with each method generating the same number of tokens in each pair. The fixed-length speculative path was slower at the median for every tested length. The Phase 4 result is a validated correctness baseline and an observed negative performance result on this hardware.

## Phase 5 · REST retrieval

The verified Phase 4 checkpoint was `02fdb3ee2044973ebf8debe8e1b495e9c4309279`. Both Windows and Ubuntu passed. All 50 Phase 4 regression tests passed before implementation. [Phase 4 GitHub Actions](https://github.com/SivaPanyam/SpecForge/actions/runs/48060658137)

The Phase 5 suite exercises deterministic index storage, integrity, tokenizer compatibility, exact matches and document boundaries, candidate ordering, provenance, tree isolation, first/middle/final disagreement, bonus, rollback, exception cleanup, cancellation, EOS, context, streaming, CLI model loading, benchmark schema and seeded fallback. An early test run exposed the cached fallback's argument order and missing final cancellation check. Both were fixed.

Pinned SmolLM2-360M passed CPU BF16 target-only parity for linear and tree-reference retrieval and matched the cached sampler's seeded stochastic output. The CPU run used PyTorch 2.11.0+cpu, Transformers 5.6.2 and four PyTorch threads. It generated the eight-token greedy budget. The source data came from the independently authored benchmark fixtures. See [provenance](docs/retrieval-provenance.md) and [benchmark commands](docs/phase5-benchmarking.md).

| CPU lookup probe | Build seconds | Estimated retained bytes | Serialized bytes | 200 lookups (ms) | Hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small | 1.672 | 4,024 | 3,820 | 22.4 | 60 |
| Large | 1.907 | 27,111 | 26,107 | 56.8 | 140 |

Peak traced Python build allocations were about 20.2 MiB for each probe, including tokenizer fingerprint construction. Estimated retained bytes count the arrays, serialized-size manifest proxy and boundary list. These allocation domains differ from process working set. Raw CPU evidence and its indexes are under `results/phase5-cpu.*` and excluded from Git.

### CUDA sweep and acceptance

CUDA ran on the RTX 2050 with PyTorch 2.11.0+cu128, Transformers 5.6.2 and FP16 weights. The pinned target passed the independent greedy retrieval and seeded fallback probes before the draft was loaded. The paired sweep recorded 420 exact token matches in 420 measured trials, including 240 retrieval trials across the linear and tree paths, 30 forced misses, 120 neural trials and 30 cached baselines. The run covered ten prompts, one warmup and three measured repetitions per arm and prompt, with an eight-token generation budget. The final offline suite passed 62 tests (50 existing, 12 new, zero skipped or failed).

| Method | Length | Lookup hit rate | Accepted per round | Tokens/s | Paired speedup | Lookup ms | Verification ms | Peak allocated MiB | Estimated index KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cached target | — | — | — | 6.01 | 1.00× | — | — | 1039.4 | — |
| Neural | 1 | — | 0.83 | 4.93 | 0.83× | — | 730.15 | 1050.3 | — |
| Neural | 2 | — | 1.36 | 4.55 | 0.77× | — | 540.18 | 1050.3 | — |
| Neural | 4 | — | 2.00 | 3.96 | 0.72× | — | 396.45 | 1050.3 | — |
| Neural | 8 | — | 2.83 | 3.07 | 0.52× | — | 307.27 | 1050.3 | — |
| Linear | 1 | 46.4% | 0.17 | 5.85 | 1.08× | 3.53 | 1188.86 | 1039.4 | 26.5 |
| Linear | 2 | 43.9% | 0.23 | 6.14 | 1.06× | 2.99 | 1142.89 | 1039.4 | 26.5 |
| Linear | 4 | 43.9% | 0.24 | 6.06 | 1.05× | 3.51 | 1138.20 | 1039.4 | 26.5 |
| Linear | 8 | 43.1% | 0.26 | 6.14 | 1.02× | 2.97 | 1110.33 | 1039.4 | 26.5 |
| Tree reference | 1 | 46.4% | 0.17 | 4.31 | 0.72× | 2.91 | 1608.00 | 1039.4 | 26.5 |
| Tree reference | 2 | 43.9% | 0.23 | 4.28 | 0.72× | 3.04 | 1677.90 | 1039.4 | 26.5 |
| Tree reference | 4 | 43.1% | 0.26 | 4.32 | 0.70× | 3.07 | 1651.82 | 1039.4 | 26.5 |
| Tree reference | 8 | 42.2% | 0.28 | 4.33 | 0.70× | 3.12 | 1680.99 | 1039.4 | 26.5 |
| Forced miss | — | 0.0% | 0.00 | 5.99 | 0.97× | 0.14 | 1160.50 | 1039.4 | 26.5 |

Speedup is the median of within-prompt paired ratios. Tokens/s and timing stages are medians of per-request statistics. Neural verification time counts post-prefill target block forwards. Retrieval verification includes scoring and greedy decisions, and the tree column includes replay. Forced-miss verification time covers ordinary cached target steps. Peaks cover both model weights because the draft remained resident for the paired benchmark. Peak reservation was 1142.0 MiB, minimum observed free VRAM 2135.7 MiB and peak host working set 2741.7 MiB. Measured loads took 4.52 s target and 1.26 s draft.

The 54- and 1046-token indexes serialized to 3820 and 26107 bytes. Their CUDA-session host builds took 3.07 s and 2.22 s, including tokenizer fingerprint work. Their 200-query probes took 27.4 ms and 50.0 ms. The generation sweep used the larger index. At linear length four, candidate utilization was 16.0%, median first token arrived at 310 ms versus 178 ms cached, median target calls stayed at eight, and median target positions increased from 12.5 to 23.5. Median preparation and transaction time were approximately 0.05 and 3.00 ms per request. The tree reference needed 11.5 calls and 37.5 positions at the same length.

Agreement explained the largest workload gains. At linear length four, code hit every round, accepted 3.50 tokens per round, and reached 2.79× median paired speed. The long context hit 75% of rounds, accepted 1.25 per round, and reached 1.77×. The multiple-document case also hit 75% of rounds, accepted zero, and reached 0.97×. The held-out duplicate screen excluded the repetitive build fixture, so the repetition case had zero hits and reached 0.82×. The named natural no-match prompt could match short common suffixes during decoding. The separate forced-miss arm had zero hits. At length one, linear paired speedup ranged from 0.49× to 3.15×, so the modest pooled medians do not establish a general GPU speedup.

Reproduce with the [benchmark commands](docs/phase5-benchmarking.md). Raw runs and index manifests are under `results/phase5-cuda.*` and `results/phase5-cpu.*`. The committed harness includes additional lookup counters and standalone summary export. The timed CUDA run evaluated the same candidate and verifier path before those reporting additions.

Phase 5 is complete for greedy linear decoding and the branch-isolated tree reference. Stochastic calls use the cached sampler. Packed tree attention, real-corpus evaluation and the hardware-aware controller remain future work. GitHub Actions for the Phase 5 commit can be checked on the [repository workflow page](https://github.com/SivaPanyam/SpecForge/actions).

See the [standalone Phase 5 benchmark report](docs/phase5-results.md) for the per-workload comparison and hardware figures. This documentation update uses the archived CPU and CUDA runs.

## Phase 6 · Adaptive decoding controller

The Phase 5 implementation checkpoint `f6b0648` was present under the latest Phase 5 documentation commit `2b6f485`. Both Phase 5 CI runners passed, and the original 62 offline tests passed again. The expanded offline suite passed 73 tests (11 new, zero failed or skipped), including all six directed greedy transitions between cached, neural and retrieval strategies, stochastic finite-vocabulary checks at two sampling configurations with 180 independent requests each, and cleanup on cancellation and forward failures.

Pinned CPU BF16 and CUDA FP16 smoke checks matched cached target IDs for forced cached, neural and retrieval arms. Seeded stochastic smoke runs were repeatable on each device and exercised both cached and neural rounds. Analysis of the held-out CUDA run preserved all 72 exact token matches and found default adaptive slower at the median despite valid transitions. The default controller selected cached in 87/96 rounds, made six method switches with three misses, and took 7.37 ms median per request for controller compute. The paired median was 0.93× versus cached. The fixed linear arm reached 1.33× on the same four prompts and the no-hysteresis ablation reached 1.04×. Peak device allocation was 992.86 MiB and peak host working set was 2492.25 MiB across the comparison.

Validation commands included `python -m unittest discover -s tests -q`, `uv --no-cache pip check --python .venv-phase1/Scripts/python.exe`, and the pinned CPU/CUDA harness commands. CUDA used PyTorch 2.11.0+cu128 with Transformers 5.6.2. The CPU environment used PyTorch 2.11.0+cpu and Transformers 5.6.2. The CUDA snapshot has 18 estimates and 214 finalized calibration observations. Raw results remain local. [Commands and performance record](docs/phase6-benchmarking.md) · [Calibration](docs/controller-calibration.md)

Phase 6 is complete as a correctness and feasibility checkpoint. The modest synthetic grid supports comparing methods on these fixtures. The measured calibration gap and slow default are priorities for formal Phase 7 evaluation.

The pinned CUDA CLI also loaded the persisted index and snapshot together. Its first two decisions reported 16 and 17 cached observations, confirming that the saved calibration was admitted and then updated request-locally.

## Phase 7 · Formal paired evaluation

Verified Phase 6 commit `5fa57362fe67c0e173499ca79bb6310ac05a8def`, its Windows/Ubuntu CI and its 73 offline tests. Phase 7 froze manifest `8cb49c2e3b4e34bf1ed4d2f24122ec3155bcb1d00bd6af8478efc5ff1eb92673` before CUDA evaluation. Public-domain Gutenberg editions and controlled fixtures were split by source. The RTX 2050 completed all 50 planned warmup, measured and EOS blocks. All 85 offline tests passed (12 new, zero failed or skipped). The pinned CPU BF16 validation block passed all four arms. A fresh preparation reproduced the exact token windows, index bytes and split metadata.

The 270 fixed-budget measured runs include 263 parity-valid outputs and seven adaptive divergences in one long-context case. The untimed replay reproduced the first divergence at output index 66. Cached logits tied at 23.59375, while the replayed adaptive schedule separated them by one FP16 step. Both fixed retrieval and cached-only adaptive matched the cached choice in the diagnostic. The invalid trials remain in the local archive and are excluded from speedup and complete-case regret estimates.

Linear retrieval length four measured 1.080× [1.017, 1.422] across the mixed grid and 1.051× [0.972, 1.200] on the external-index subset. Default adaptive measured 1.001× [0.950, 1.024] on 36 valid pairs. Median regret against the same-pair cached/linear oracle was 13.28% [7.58%, 35.96%]. Published the frozen manifest, aggregate summary, calibration snapshots, and 11 real-measurement figures. Raw data remains local. [Results](research/phase7-results.md) · [Reproduction](docs/phase7-reproduction.md)

Phase 7 is partially validated pending exact parity across the failing mixed-strategy long-context scenario and a fresh full-matrix gate. [Phase 8 prerequisites](ROADMAP.md#phase-8-prerequisites)

## Phase 7.1 · Canonical adaptive greedy

The original Phase 7 record remains immutable. The repair checkpoint is `93f0c8b4a8e8bf56ae86cc9fed52aa2cbc8312a9`. The archived mixed path reproduced a first aligned difference at position 1027 and a token divergence at output index 66. The repaired archived replay matched all 128 tokens. CUDA FP16 SDPA passed 60/60 arm executions in the separate parity grid. CPU BF16 passed all four smoke arms. Independent CUDA timing passed all 135 fixed-budget and four EOS-enabled arm executions. Default adaptive measured 0.975× [0.947, 0.984] versus its paired cached baseline. [Numerical evidence](docs/phase7-parity-investigation.md) · [Commands and results](docs/phase7-v2-validation.md)

Phase 7.1 is complete on the pinned stack. All 89 offline tests passed. The separate CUDA stochastic regression passed the existing alignment, residual normalization and seeded repeatability checks.

## Phase 8 · Local inference service

The server keeps one active worker, a bounded waiting queue, pinned local model aliases, and cooperative cancellation. It exposes collected and committed-only SSE generation without changing the inference engine. The Streamlit console consumes the local API and separates the v1 and v2 research artifacts.

The 89 baseline and 10 new offline tests passed. CPU BF16 and CUDA FP16 HTTP smoke runs passed all five modes, SSE reconstruction, cancellation, disconnect cleanup and model/index reuse. CUDA reproduced the exact archived 128-token adaptive greedy output through the API. The live bounded-load run returned HTTP 429 when full and released all slots. [Phase 8 validation](docs/phase8-validation.md)

The live dashboard smoke passed generation through the CPU API, both benchmark versions and hardware monitoring. Phase 8 meets the local serving gate. [Deployment](docs/deployment.md)

## Phase 9 research release candidate

Base checkpoint b5ac984fb40013db03ab34b61a2598d3c3020344 passed 99 offline tests locally and both hosted OS checks. The candidate uses Python version 1.0.0rc1 and the authorized Apache-2.0 source license. Phase 9 retains all frozen experiment bytes. The local hash audit verified 66 v1 and 89 v2 artifacts, with zero missing, and regenerated the timing summaries byte for byte. The historical retrieval ratio remains 1.080× [1.017, 1.422]. The separately timed canonical adaptive ratio remains 0.975× [0.947, 0.984] with 60/60 matrix parity.

Commands used include uv sync --locked --no-editable with inference, server, dashboard and dev extras, uv pip check, uv build, unittest discovery, scripts/check_release.py --local, both phase7_analysis invocations, and the Tectonic/Poppler manuscript workflow. See the [release checklist](docs/release-checklist.md), [reproducibility guide](docs/reproducibility.md) and [claim ledger](research/evidence-ledger.csv) for exact evidence and remaining limits. Source licensing, packaging and documentation were updated without inference algorithm changes.

The Windows and Ubuntu release CI and hosted LaTeX build passed on candidate checkpoint `358466b`. The four-page manuscript passed local Poppler inspection, and the 68 installed distributions were inventoried. Published timing records, pinned numerical kernels and serving source remain unchanged. [Release build and gate](docs/release-checklist.md)

The clean Windows runtime passed 99 tests (zero failures or skips), and a separate dependency-free environment passed the built wheel's package import, version, license metadata, and CLI help checks. The initial localhost attempt stalled during PyTorch's native DLL load. A later attempt reached admission and correctly returned HTTP 503 when host RAM was insufficient for the pinned checkpoint and reserve.

The final local replays passed CPU BF16, RTX 2050 CUDA FP16 and live Streamlit integration. CUDA matched all 128 archived IDs in both cached and adaptive decoding. The release checklist contains commands, resource results and the earlier recovered startup and headroom issues.

## Manuscript authorship update

Added the named author and contact details to the manuscript. Tectonic compiled the four-page PDF and Poppler rendered all pages for visual inspection.

## Manuscript layout update

Moved references after both appendices and kept Table 4 in Appendix A. The five-page Tectonic build passed citation and overflow checks, and all pages were inspected after Poppler rendering.

## Phase 10.1 long-context parity infrastructure

Implementation checkpoint ed306dc. The baseline passed 99 tests and the expanded suite passed 111 with zero failures or skips. Ran unittest discovery, the pinned CPU BF16 and RTX 2050 CUDA FP16 smoke commands, paired analysis, and the release link and hash checks. All four cells had exact parity against cached for both verification paths. Mixed-width sampled differences appeared in all four, with none observed in canonical. At 1,024 inputs plus 16 outputs, CUDA canonical KV storage was 40.586 MiB and mixed-width storage was 40.625 MiB. Maximum allocated CUDA memory was 917.542 MiB, and maximum reservation was 1,052 MiB. The hosted Windows and Ubuntu jobs and manuscript build passed. No Llama weights were acquired. [Validation, commands and limitations](docs/phase10-validation.md)

## Phase 10.2 controlled long-context parity

Frozen protocol checkpoint `542c4a2`, run `9eca07bcfca6688e704bc4fa923581bb51bef8b1568a78d1d691dacc55afb790`. The 111-test baseline passed. The expanded local suite passed 115 tests. Ran the frozen CUDA driver, fresh-process 4,096-token retry, artifact export and Tectonic/Poppler manuscript build. All 15 admitted 2,048-token pairs matched cached for both adaptive paths, with exact 128-token outputs. The five diagnostic repeats per path observed mixed-width KV and full-logit differences starting at position 2,048 and no canonical sampled differences. The initial 4,096 and 8,064 cells all failed admission. A fresh 4,096 attempt completed cached and then failed adaptive prefill when the driver reported no free VRAM. Phase 10.2 closes at the accounted-for grid. Phase 10.3 remains unstarted. [Report and evidence](research/phase10/controlled-results.md)

## Phase 10.3 cross-model feasibility

Implementation and analytical work complete. Live Llama validation is blocked by checkpoint access. The official base revision is `4e20de362430cd3b72f300e6b0f18e50e7166e08`. Repository and configured cache checks found no authorized local snapshot. The RTX 2050 had 3,466,277,684 free VRAM bytes after CUDA initialization. Both host probes were below the conservative 5,211,726,672-byte load allowance. No candidate was loaded or timed. The baseline and expanded unittest discovery passed 115 and 120 tests respectively. Ran the CPU and CUDA `benchmarks.phase10_3` analytical entry points and preserved all prior experiment files. [Protocol and results](research/phase10/phase10-3-results.md)

### Phase 10.3 authorized snapshot follow-up

All seven official local snapshot files passed pinned identity checks. The authorized CPU and CUDA smoke entry points rejected host loading at 4,038,750,208 and 3,782,615,040 free bytes respectively. The existing 5,211,726,672-byte staging allowance was retained. [Evidence](research/phase10/phase10-3-results.md)

### Phase 10.3 lightweight Qwen2.5 condition

Verified the official Apache-2.0 Qwen2.5-0.5B base snapshot and froze source hashes and token prefixes at 256, 512, 1,024, 2,048 and 4,096 positions. Initial isolated CPU BF16 and CUDA FP16 probes reported 1.75 GiB and 1.42 GiB available host memory, below the unchanged 2.09 GiB staging threshold. CUDA had 3.23 GiB free VRAM at the first check. The 121-test offline suite passed, including the new Qwen2 GQA three-arm regression. The pretrained completion gate remains open. Historical Phase 10.1, 10.2 and Llama 10.3 evidence is preserved. Qwen3-0.6B feasibility is analytical. [Research report and reproduction](research/phase10/qwen25-results-v1.md)

### Phase 10.3 pretrained Qwen validation

Fresh host headroom admitted the standard loader at unchanged thresholds. CPU BF16 and CUDA FP16 each completed a 256-input, 16-output cached smoke. The frozen sequential CUDA grid completed all five sources at 256, 512 and 1,024 inputs. Canonical matched cached 15/15. Mixed-width reached width five and matched 12/15, with divergence on all three low-overlap cells. The sequential 2,048 and 4,096 conditions hit admission. A fresh-process 2,048 natural-source comparison completed independently with three-arm parity and width-five coverage. The 121-test baseline passed before loading. [Memory investigation](research/phase10/low-memory-loading.md) · [Results and commands](research/phase10/qwen25-results-v2.md)

### Phase 10.3.1 numerical divergence

The resident CUDA FP16 retry reproduced all cached, canonical and mixed-width archived outputs at 256, 512 and 1,024 inputs. Controlled widths two through five first differed at the layer-0 query projection in the measured Qwen case. The numerical differences survived crop and affected the subsequent width-one score. The original 512- and 1,024-input replay attempts and the resident CUDA matrix hit host staging. SmolLM2-135M and 360M added CUDA projection comparisons and the 135M model also ran in CPU FP32. [Evidence and commands](research/phase10/numerical-divergence-analysis.md)

### Phase 10.3.2 guarded verification

The canonical state contract now separates greedy output agreement from retained numerical state. Dual-cache and checkpoint replay remained analytical, and the rowwise Q/K/V control retained divergent KV. The frozen timing protocol compares the existing baseline arms without changing production behavior or memory safeguards. [Analysis and reproduction](research/phase10/guarded-verification-results.md)

The 32-token timing grid completed 15 paired comparisons. Canonical matched 15/15 at 0.943× median paired speedup, and mixed width matched 12/15 at 0.983×. All three archived failures reproduced. The measured rowwise control retained a 0.03125 maximum KV error after crop. No guarded candidate qualified.

Verification used the 127-test offline baseline and 131 passing tests after adding the numerical-state, replay and cache-ownership fixtures. Release validation checked all historical inventories, 29 evidence rows and 74 Markdown files. No production code or dependencies changed.

### Phase 10.3.3 final consolidation

The frozen 128-output grid completed 60 timing cells and 180 method executions across 256, 512, 1,024 and 2,048 inputs. Canonical matched cached in all 60 cells, and mixed-width matched 45. At 2,048 inputs, the natural and low-overlap mismatches repeated at output indices 40 and 4. The 4,096-input boundary exceeds reported total VRAM under the unchanged estimate. [Final report](research/phase10/phase10-3-final-report.md) · [Evidence ledger](experiments/phase10/final-consolidation-v1/cells.json)

All 20 matched numerical replays and the independent seeded case completed. The latter exposed a mixed mismatch at index 5. Both SmolLM2 matched controls completed after an isolated 360M retry preserved its original staging rejection. The operator probe observed distinct kernels on one synthetic activation with exactly equal predictor outputs. This leaves the cause of the pretrained divergence unresolved. All 135 offline regression tests passed. No production guard, dependency, or historical artifact was changed.

## Phase 10.6 final synthesis

The frozen study artifacts and production implementation are preserved. The isolated locked baseline passed 148 tests, and the public evidence audit independently recomputed the reported counters. The eight-page manuscript and source bundle are available as a submission candidate. The software version remains 1.0.0rc1. External submission has not occurred. [Audit](research/final-reproducibility-audit.md)
