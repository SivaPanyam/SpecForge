# Research dashboard

The playground connects to the FastAPI model catalog and streams actual committed output. It provides generation and sampling settings, cancellation, mode and fallback status, and diagnostics from completed requests. Missing diagnostic fields display as unavailable. A Streamlit fragment refreshes the active transcript without blocking the controls. The dashboard client holds at most four simultaneous streams locally and each API worker enforces its own admission bounds.

Benchmark evidence keeps historical Phase 7 v1 and repaired Phase 7.1 v2 separate. The charts show measured throughput, paired speedup and confidence intervals, first-token latency and peak allocated CUDA memory. Controller overhead and failure status appear alongside experiment provenance. The API validates the fixed manifest, summary and setup files against the published digests. It never exposes raw traces.

The hardware monitor shows process-local counters, model/index residency and the last sampled memory values. A refresh is manual. On CPU, GPU-specific values remain unavailable. [Launch commands](deployment.md)

## Release installation

Use the release source checkout for the dashboard entry point and archived experiment assets. The optional dashboard dependencies are part of the portable locked installation. [Launch instructions](deployment.md) · [Reproducibility](reproducibility.md)
