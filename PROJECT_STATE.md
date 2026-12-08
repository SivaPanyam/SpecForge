# Project state

Phase 0 only. Git initialized on main. The package scaffold, configuration, local venv and research design are in place. There is no decoding engine, cache implementation, API, dashboard or performance data yet. See [roadmap](ROADMAP.md), [architecture](docs/architecture.md), [literature review](research/literature_review.md), [methodology](research/methodology.md), [models](docs/models.md) and [environment](docs/environment.md).

## Verified environment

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

Resolve CUDA wheel compatibility before GPU measurements and assess available CPU RAM before pretrained model loading. For the first pretrained smoke run use the SmolLM2 target alone and pin its revision. CI is configured for GitHub Actions and still needs a remote run.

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
