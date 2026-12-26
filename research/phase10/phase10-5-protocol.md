# Phase 10.5 frozen protocol

The full-prefill CUDA FP16 SmolLM2-135M reference comes from Phase 10.4. Two independent 32-row cohorts use non-overlapping source ranges, with natural text, technical writing, Python code, a repetition control, and independent hexadecimal records. Contexts use nested prefixes. The manifest and input identities freeze the numerical reference, cohort order, model revision and runtime; repeated executions of a cohort estimate timing variation and repeatability.

The hypotheses are canonical parity under identical transitions, possible wider-forward perturbations in both regimes, possible regime association, persistent retained-state differences, a potential gap between forward count and latency, and context and batch geometry as confounders. The primary protocol compares three methods at six contexts with three cyclic orders per cohort. Diagnostics run separately at 128, 364, 365 and 384 inputs. Timing includes synchronized model execution, proposal generation, cache inventory and host reporting. A prefill profiler is used in the separate batch-control tier only. TTFT is batch-synchronous. Aggregate throughput includes all row outputs and is not a single-request service-rate estimate.

Every arm uses Phase 10.4 admission with four additional reserved provisional positions for mixed width. Stored snapshots report occupancy after prefill and each common commitment. All committed cache positions represent actual tokens. A candidate can have a first mismatch within a multi-token block whose following provisional state is subsequently cropped.

The statistical unit is an independent cohort of 32 rows with shared batch geometry. Publish paired medians and ranges, both row-level and batch-level exact parity, and unique failing rows. Two cohorts cannot support a stable population-level interval or causal inference.

[Manifest](../../experiments/phase10/cache-dominated-parity-v1/manifest.json) · [Inputs](../../experiments/phase10/cache-dominated-parity-v1/inputs.json)
