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
