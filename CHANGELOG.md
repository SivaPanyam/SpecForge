# Changelog

## 2026-12-08 · Phase 0

- Initialized Git on main and added an installable Python 3.12 package, smoke tests, default research configuration and Windows/Linux CI workflow.
- Established a local venv using the existing CPU stack. Inspected host resources and recorded the CPU-only PyTorch blocker for GPU profiling.
- Reviewed four primary papers, documented exactness and benchmarking protocols, and compared public tokenizer metadata and memory estimates for Qwen2.5 and SmolLM2.
- Recommended SmolLM2-360M/135M for local experiments. Phase 1 is reserved for user review and authorization. No model weights were downloaded.
- See [project state](PROJECT_STATE.md) for validation results and the command record.
- Fixed the editable install by using a brace-free temporary path and passed both initialization tests. Recorded inherited conflicts from the host package inventory in the project state.
- Verified an offline standard-wheel installation in a clean venv. Both tests passed, pip check found no broken requirements, and the separate tiny CPU model forward passed.
