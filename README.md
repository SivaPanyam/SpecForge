# SpecForge

Hardware-Aware Adaptive Speculative Decoding for Resource-Constrained Language Models.

SpecForge studies neural and retrieval-based speculation on local hardware. The batch-one engine supports request-local KV caching, independent neural drafting, exact fixed-length neural speculative decoding, and greedy suffix-based retrieval. See [project state](PROJECT_STATE.md), [roadmap](ROADMAP.md), [literature review](research/literature_review.md), [methodology](research/methodology.md), [architecture](docs/architecture.md), and [model feasibility](docs/models.md).

## Isolated CPU setup

Use Python 3.12 and uv. PowerShell examples use a separate environment from the Phase 0 shared environment.

```powershell
$env:UV_PROJECT_ENVIRONMENT = '.venv-phase1'
uv sync --locked --extra inference --python 3.12
uv pip check --python .venv-phase1\Scripts\python.exe
uv run --no-sync python -m unittest discover -s tests -v
```

The lock selects official CPU PyTorch wheels. See [environment](docs/environment.md) for the Windows CUDA profile. The offline test suite needs no pretrained weights.

## Generate

Download checkpoint weights only after estimating size and checking available resources. The pinned target below uses about 724 MB of weights. The target handles both cached and uncached generation. The draft checkpoint powers the separate draft inspection command.

```powershell
uv run --no-sync python -m specforge generate --model HuggingFaceTB/SmolLM2-360M --revision f8027fd0eaeea54caa13c31d31b9fdc459c38b49 --prompt "Speculative decoding accelerates" --device auto --max-new-tokens 16 --cache-mode cached --stream
```

Use `--offline` with an already cached revision, or use `--model <local-checkpoint-directory> --offline`. Pass `--sample --temperature 0.8 --top-k 20 --top-p 0.9 --seed 42` for seeded categorical sampling. Chat templating is opt-in. See [engine and sampling semantics](docs/autoregression.md).

The default cache mode is uncached. Select `--cache-mode cached` to reuse KV state across output steps. See [cache semantics](docs/kv-cache.md) and [profiling commands](docs/environment.md#phase-2-paired-cache-profiling).

## Inspect draft proposals

Use `python -m specforge draft --help` for the draft inspection CLI. See [proposal semantics and an offline example](docs/neural-drafting.md) and [paired benchmark commands](docs/environment.md#phase-3-neural-draft-validation).

## Project updates

Phases 0–4 are complete. Use [project state](PROJECT_STATE.md) for validation and [the roadmap](ROADMAP.md#phase-5-objectives) for the next phase. Completed changes include a documentation review and a verified GitHub push under the [engineering rules](AGENTS.md#documentation-and-publishing).

## Speculative generation

Use `--cache-mode speculative` with `--draft-model` and a fixed `--draft-length` of 1, 2, 4, or 8. See [offline usage](docs/speculative-decoding.md) and [benchmark reproduction](docs/phase4-benchmarking.md).

### Retrieval-based generation

Build a pinned token index with `python -m specforge index build`, inspect it with `index inspect`, and use `generate --cache-mode retrieval --index-path data/corpus.sfi`. Retrieval generation loads only the target model. Greedy decoding supports linear verification and a branch-isolated tree reference. Stochastic requests use cached target-only sampling.

See the [index commands](docs/retrieval-index.md), [corpus schema](docs/retrieval-provenance.md), [decoder](docs/rest-decoding.md), and [benchmark protocol](docs/phase5-benchmarking.md).

**Phase 5 results** include the CUDA speedup, acceptance, latency, memory and per-workload tables. [Read the benchmark results](docs/phase5-results.md)

### Adaptive decoding

The Phase 6 controller chooses among cached target-only decoding, exact neural speculation and linear greedy retrieval at committed cache boundaries. It starts cached and can use a calibration snapshot or explicit exploration. The published RTX 2050 evaluation recorded exact token parity and a default adaptive median of 0.93× cached. [Controller and commands](docs/adaptive-controller.md) · [Measured results](docs/phase6-benchmarking.md#measured-results)

### Reproducible evaluation

Phase 7 records a frozen workload matrix, source hashes, paired measurements, confidence intervals and controller regret. [Experiment design](docs/phase7-experiment-design.md) · [Reproduction](docs/phase7-reproduction.md) · [Research results](research/phase7-results.md)

### Adaptive greedy numerical contract

The corrected adaptive greedy policy verifies proposals using the canonical cached target schedule. The target prefills once and scores only committed predecessors, one token per post-prefill forward. The standalone fixed paths retain their existing schedules. [Numerical correctness](docs/numerical-correctness.md) · [Parity investigation](docs/phase7-parity-investigation.md) · [V2 validation](docs/phase7-v2-validation.md)

### Local API and dashboard

Phase 8 exposes the existing inference engines through a localhost-only FastAPI service and a Streamlit research console. [Launch locally](docs/deployment.md) · [API](docs/api.md) · [Validation](docs/phase8-validation.md)

## Research release

The v1.0.0-rc1 candidate packages the local inference engine and preserves the separate historical and repaired studies. Fixed retrieval reached **1.080× [1.017, 1.422]** in Phase 7. Canonical adaptive greedy preserved tested parity and measured **0.975× [0.947, 0.984]** against cached decoding in Phase 7.1.

[Release notes](RELEASE_NOTES.md) · [Manuscript](research/manuscript/README.md) · [Evidence audit](research/evidence-audit.md) · [Reproduction](docs/reproducibility.md) · [Limitations](docs/limitations.md) · [Apache-2.0 license](LICENSE)

## Long-context numerical parity extension

Phase 10 investigates exact greedy token parity as KV storage grows. The research harness pairs cached target, experimental mixed-width and canonical adaptive execution and reports parity, sampled numerical differences and memory by device. [Research plan](research/phase10/research-plan.md) · [Benchmark instructions](docs/long-context-benchmarking.md)

Phase 10.2 completed both adaptive comparisons at 2,048 inputs on the RTX 2050, with 15/15 exact greedy pairs for each path. The longer cells hit the frozen memory gate. [Controlled results and plots](research/phase10/controlled-results.md)

Phase 10.3 uses pinned Qwen2.5-0.5B for lightweight cross-model validation. The verified Llama 3.2 1B snapshot remains host-memory limited. [Qwen protocol](research/phase10/qwen25-protocol-v1.md) · [Pretrained Qwen results](research/phase10/qwen25-results-v2.md) · [Loading investigation](research/phase10/low-memory-loading.md) · [Phase 10.3.1 numerical diagnostics](research/phase10/numerical-divergence-analysis.md) · [Phase 10.3.2 guarded verification](research/phase10/guarded-verification-results.md) · [Final Phase 10.3 report](research/phase10/phase10-3-final-report.md) · [Closure and handoff](research/phase10/phase10-3-closure.md) · [Integration and feasibility](docs/phase10-model-integration.md)

## Cache-dominated feasibility

On the RTX 2050, fixed-batch SmolLM2-135M crossed the occupied CUDA KV-to-weight threshold at 365 positions per row with 32 distinct prompts. [Phase 10.4 feasibility report](research/phase10/phase10-4-feasibility-results.md)

The subsequent fixed-batch numerical study preserved whole-batch cached-reference parity in 36/36 canonical comparisons and 3/36 mixed-width comparisons. It reports timings and diagnostics alongside the occupied-cache regimes. [Phase 10.5 report](research/phase10/phase10-5-final-report.md)
