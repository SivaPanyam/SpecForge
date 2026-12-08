# Changelog

## 2026-12-08 · Phase 0

- Initialized Git on main and added an installable Python 3.12 package, smoke tests, default research configuration and Windows/Linux CI workflow.
- Established a local venv using the existing CPU stack. Inspected host resources and recorded the CPU-only PyTorch blocker for GPU profiling.
- Reviewed four primary papers, documented exactness and benchmarking protocols, and compared public tokenizer metadata and memory estimates for Qwen2.5 and SmolLM2.
- Recommended SmolLM2-360M/135M for local experiments. Phase 1 is reserved for user review and authorization. No model weights were downloaded.
- See [project state](PROJECT_STATE.md) for validation results and the command record.
- Fixed the editable install by using a brace-free temporary path and passed both initialization tests. Recorded inherited conflicts from the host package inventory in the project state.
- Verified an offline standard-wheel installation in a clean venv. Both tests passed, pip check found no broken requirements, and the separate tiny CPU model forward passed.

## 2026-12-08 · Phase 1

- Added the typed model/tokenizer adapter and uncached autoregressive engine, with greedy and seeded categorical sampling, explicit EOS/context boundaries, and shared streaming and collected generation.
- Added the CLI, locked isolated CPU environment, CUDA probe, and opt-in pretrained smoke harness. Revalidated the Phase 0 checkpoint locally and checked its successful Windows and Ubuntu CI jobs.
- Verified all 18 offline tests, including exact greedy token parity, stable sampling and split UTF-8 stream reconstruction. Inspected the two pinned SmolLM2 tokenizers and verified equivalent vocabularies, special IDs and round trips.
- The pinned target passed greedy, streaming, and seeded sampling checks on CPU BF16. Saved the three uncached smoke measurements as local machine-readable output.
- Installed and verified official CUDA PyTorch 2.11.0+cu128 in a separate environment. The RTX 2050 passed FP32, FP16 and BF16 tensor tests. The pinned target passed its uncached CUDA FP16 smoke checks at all three budgets. Phase 1 is complete.
