# SpecForge

SpecForge is a reproducible investigation of numerical correctness, speculative verification and KV-cache trade-offs in hardware-constrained autoregressive inference.

On an RTX 2050, dense FP16 SmolLM2-135M crossed the measured same-device KV-to-weight threshold at **365 occupied positions per row**, with 32 distinct unpadded prompts. Canonical verification matched **36/36** whole batches in the subsequent fixed-batch grid. Synchronized mixed-width verification matched **3/36**. Neither arm reduced target decode calls in that grid. The mixed-width timings include inexact outputs. The locked offline suite contains **148 tests**. [Study report](research/phase10/phase10-5-final-report.md) | [Claim audit](research/final-claim-audit.md)

## Inference and numerical contract

The batch-one engine provides uncached and KV-cached generation, fixed-length neural speculation, suffix-retrieval speculation and adaptive decoding. Canonical greedy verification preserves the cached target's prefill and width-one transitions. Mixed-width and fixed-batch verification are research harnesses with separate numerical references. [Architecture](docs/architecture.md) | [Numerical correctness](docs/numerical-correctness.md) | [Batched verification](docs/batched-speculative-verification.md)

## Installation and quick start

Use CPython 3.12 and uv. The locked profile selects CPU PyTorch. CUDA experiments use a separate, previously validated environment.

~~~powershell
uv sync --locked --extra inference --extra server --extra dashboard --extra dev
uv run --no-sync python -m unittest discover -s tests -q
uv run --no-sync python -m specforge --help
~~~

For generation, supply an already verified local checkpoint.

~~~powershell
uv run --no-sync python -m specforge generate --model models/tokenizers/SmolLM2-360M --offline --prompt "A practical cache" --device cpu --cache-mode cached --max-new-tokens 16
~~~

Use the [CLI and sampling guide](docs/autoregression.md), [neural speculation](docs/speculative-decoding.md), [retrieval index](docs/retrieval-index.md), and [adaptive controller](docs/adaptive-controller.md) for other modes. Launch the localhost API with `uv run --no-sync python -m specforge.api --device cpu` and the dashboard in another shell with `uv run --no-sync streamlit run dashboard.py`. [API](docs/api.md) | [Deployment](docs/deployment.md)

## Research and reproduction

The public benchmark evidence separates paired timing, numerical replay, and memory admission. Checkpoint identities and hardware profiles are documented in [models](docs/models.md) and [environment](docs/environment.md). Offline tests require no pretrained weights. The GPU evidence is scoped to the pinned configurations; single-request dominance, production variable-length batches, a selective numerical guard, and a specific kernel mechanism remain open.

- [Manuscript](research/manuscript/README.md)
- [Research index](research/README.md)
- [Final artifact package](research/publication/README.md)
- [Reproduction and validation](docs/reproducibility.md)
- [Release notes](RELEASE_NOTES.md)

Runtime code lives in `specforge/`, runners in `benchmarks/`, frozen evidence in `experiments/`, and the paper and audits in `research/`.

## Citation and license

Cite the software using [CITATION.cff](CITATION.cff) and identify the manuscript separately using the [publication package](research/publication/README.md). SpecForge code is [Apache-2.0](LICENSE). Checkpoints, input editions, and dependencies retain their respective terms. [License audit](research/license-audit.md)
