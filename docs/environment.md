# Environment

Observed 2026-12-08 on native Windows.

| Check | Result |
| --- | --- |
| OS | Windows build 26300, 26H2, x64. Registry ProductName reports the legacy Windows 10 Home Single Language string. |
| CPU | Intel Core i5-12450H, 12 logical processors available, AVX and AVX2 reported by Windows |
| Physical RAM | 16,869,056,512 bytes visible (15.71 GiB), 1,952,960,512 bytes free at inspection (1.82 GiB) |
| Disk C | 75,155,677,184 bytes free at inspection (70.0 GiB) |
| GPU | NVIDIA GeForce RTX 2050, 4096 MiB total, compute capability 8.6, WDDM driver 610.88, 9 MiB used in the initial snapshot |
| CUDA | Driver reports 13.3, installed nvcc 13.3.73 |
| Python | 3.12.10 via PATH. The Python launcher listed no installations. |
| Existing ML stack | PyTorch 2.11.0+cpu, CUDA runtime None, CUDA unavailable. Transformers 5.6.2, tokenizers 0.22.2, safetensors 0.7.0. |
| Development tools | Git 2.53.0.windows.1, VS Code 1.149.0 x64, uv 0.12.2, pip 25.0.1, setuptools 81.0.0, wheel 0.47.0 |
| WSL | Executable accessible. Distribution listing returned Wsl/E_ACCESSDENIED, so WSL2 setup and GPU passthrough remain unverified. |

Use `.venv\Scripts\python.exe` to avoid the launcher's installation-discovery issue. The venv exposes the preinstalled CPU ML and build tools via system site packages. A fresh isolated environment can be used with a separately installed, compatible PyTorch wheel. For GPU work, choose the official Windows CUDA build and validate torch.cuda.is_available() and a synchronized FP16 tensor operation before loading a model. Toolkit availability alone cannot enable CUDA in a CPU-only wheel. Estimate download/install size first under the project approval rule. [PyTorch installation](https://pytorch.org/get-started/locally/)

CIM access was denied. OS/CPU registry and native Windows API readings were used as fallbacks. Default shell DNS could not reach Hugging Face. Approved metadata-only requests succeeded, and the literature was retrieved through the web tool.

In managed Windows sessions, setuptools can fail if the sandbox temporary path contains braces. For that session, set both TEMP and TMP to an absolute workspace-local directory such as .venv\tmp before running the editable install. This changes the command environment only.

## Phase 1 environment and reproduction

The Phase 1 CPU lock is hash-pinned and uses the official PyTorch CPU wheel index. With Python 3.12, set UV_PROJECT_ENVIRONMENT to .venv-phase1, then run uv sync --locked --extra inference and uv pip check --python .venv-phase1\Scripts\python.exe. The virtual environment excludes system site packages. This isolates the 12 unrelated host package conflicts without making global changes.

For a separate native Windows CUDA environment, set UV_PROJECT_ENVIRONMENT to .venv-cuda and run the same sync. Then replace only the CPU torch wheel with the official compatible Windows CPython 3.12 build.

```powershell
uv pip install --python .venv-cuda\Scripts\python.exe --no-deps --index-url https://download.pytorch.org/whl/cu128 'torch==2.11.0+cu128'
uv pip check --python .venv-cuda\Scripts\python.exe
uv run --no-sync python scripts/probe_cuda.py
```

The CUDA runtime in the wheel is 12.8 and uses the compatible 610.88 driver. The installed nvcc 13.3 toolkit is separate from that runtime. Use --no-sync on subsequent uv run commands in this environment so the CPU lock does not replace the CUDA wheel. No driver or system toolkit changes are necessary for this profile. [Official PyTorch wheel instructions](https://pytorch.org/get-started/previous-versions/#v2110)

For opt-in pretrained validation, place the pinned target config, generation config, tokenizer files, and model.safetensors in a local directory. The target weight SHA-256 is 7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f. Keep the draft directory tokenizer-only. Run the local-only smoke harness with the validated environment's interpreter.

```powershell
uv run --no-sync python benchmarks/phase1_smoke.py --target models/tokenizers/SmolLM2-360M --draft-tokenizer models/tokenizers/SmolLM2-135M
uv run --no-sync python benchmarks/phase1_smoke.py --target models/tokenizers/SmolLM2-360M --device cpu --dtype bfloat16 --output results/phase1-cpu.json
uv run --no-sync python benchmarks/phase1_smoke.py --target models/tokenizers/SmolLM2-360M --device cuda --dtype float16 --output results/phase1-cuda.json
```

Run the pretrained commands sequentially in their respective environments. The harness checks available RAM, VRAM and disk against a model footprint floor plus a smoke-test reserve before loading. The earlier Phase 0 line about no CUDA wheel was historical. Current measured results are recorded in [project state](../PROJECT_STATE.md).

The official Windows CPython 3.12 torch 2.11.0+cu128 wheel download completed at 2,753,189,216 bytes. SHA-256 matched the official wheel index: 7c78215c3af4f62e63f2b2e360f1722fc719b0853c7ac22666483d9810613a4c. The full transfer stalled and the completed byte ranges were resumed and verified before installation.

## Verified CUDA profile

The isolated .venv-cuda environment upgraded its project-local torch package from 2.11.0+cpu to 2.11.0+cu128. uv pip check passed for 41 packages. scripts/probe_cuda.py reported CUDA available, runtime 12.8, NVIDIA GeForce RTX 2050, capability 8.6 and 3,466,277,684 free GPU bytes after CUDA initialization. CUDA allocation and matrix multiplication passed in FP32, FP16 and native BF16. CPU matrix multiplication passed in the same environment. The CPU test suite also exercised automatic CPU fallback when CUDA is unavailable. Raw local results are saved in results/phase1-cuda-probe.json.

The pretrained CPU BF16 and CUDA FP16 smoke runs finished successfully, with exact reference and streaming parity. See [project state](../PROJECT_STATE.md) for timings, memory and limitations.

## Phase 2 paired cache profiling

Use the pinned local SmolLM2-360M and the existing isolated environments. Invoke the harness as a module from the repository root. CPU validation and CUDA profiling run sequentially. The CPU command uses the smaller real-model correctness workload rather than a latency sweep.

```powershell
$p = 'models/tokenizers/SmolLM2-360M'
.\.venv-phase1\Scripts\python.exe -m benchmarks.phase2_profile --target $p --device cpu --dtype bfloat16 --validate-only --output results/phase2-cpu-validation.json
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase2_profile --target $p --device cuda --dtype float16 --output results/phase2-cuda-grid.json
```

Choose fresh output filenames for each run. Use repeatable `--case 128:32` overrides for subsets. `--warmups`, `--repetitions`, and `--seed` control paired warmups, measured pairs and order. Raw trials and summarized medians/ranges reside in separate local JSON files.

## Phase 3 neural draft validation

Use the original locked CPU and CUDA environments. The harness checks the SHA-256 of the pinned local Safetensors before loading. Within the CUDA process, the target loads before the draft. The default 256 MiB reserve applies to preflight and proposal generation. Set --reserve-mib explicitly to change it. CPU-only validation loads the draft independently at BF16; the CUDA study uses FP16 for both models.

```powershell
$d = 'models/tokenizers/SmolLM2-135M'
.\.venv-phase1\Scripts\python.exe -m benchmarks.phase3_draft --draft $d --device cpu --output results/phase3-cpu.json
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase3_draft --draft $d --target models/tokenizers/SmolLM2-360M --device cuda --output results/phase3-cuda.json
```

Choose fresh output names for each replay. CUDA trial records include process working set, free device memory, allocated and reserved memory, and peak allocator values. The peak above loaded weights is a combined bound that also includes KV tensors, sampling tensors and allocator temporaries. It does not isolate activation tensors. The held-target probe records actual cache payload for both models and performs an independent draft request with the target cache resident.

## Phase 4 exact speculation

Use the existing pinned SmolLM2 local checkpoints with the locked CPU BF16 and CUDA FP16 environments. The Phase 4 harness validates the stored SHA-256 hashes before loading and enforces the memory reserve. See [validation and profiling commands](phase4-benchmarking.md).
