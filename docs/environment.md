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
