# SpecForge

Hardware-Aware Adaptive Speculative Decoding for Resource-Constrained Language Models.

SpecForge studies neural and retrieval-based speculation on local hardware. Phase 0 establishes the research plan, development environment and project structure. See [project state](PROJECT_STATE.md), [roadmap](ROADMAP.md), [literature review](research/literature_review.md), [methodology](research/methodology.md) [architecture](docs/architecture.md) and [model feasibility](docs/models.md).

## Setup

Use Python 3.12 and PowerShell. On the inspected host, the environment shares preinstalled packages to reuse the existing CPU-only PyTorch installation. See [environment](docs/environment.md) for details.

```powershell
python -m venv --system-site-packages .venv
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

On a fresh host, create a standard venv and install with `python -m pip install -e .` using its interpreter. The optional `inference` extra pins the direct model stack. Select a compatible PyTorch build for the device before installing that extra. The initialization tests require Python and packaging tools only.
