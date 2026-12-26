# Phase 10.3 closure

This closure separates measured completion, bounded negative findings and hardware-limited work. Phase 10.4 remains outside the execution scope.

| Research objective | Status | Evidence | Limitation or next condition |
| --- | --- | --- | --- |
| Pretrained Qwen validation | Complete | [CPU and CUDA validation](qwen25-results-v2.md) | Pinned Qwen runtime |
| Cross-model parity | Complete with documented limitations | [SmolLM2 and Qwen controls](numerical-divergence-analysis.md) | Compare within each separately tokenized model |
| Mixed-width divergence reproduction | Complete | [Archived Qwen reproductions](numerical-divergence-analysis.md) | Source-specific observed failures |
| Earliest observed numerical difference | Complete with documented limitations | [Operation-level replay](numerical-divergence-analysis.md) | First instrumented difference, no exhaustive kernel causal proof |
| Retained KV numerical persistence | Complete | [Crop and subsequent predictor controls](numerical-divergence-analysis.md) | Sampled positions and values |
| Backend sensitivity | Complete with documented limitations | [Backend matrix](../../experiments/phase10/numerical-divergence-v1/summary.json) | One Qwen forced-backend case and explicit unavailable conditions |
| Precision sensitivity | Complete with documented limitations | [CPU BF16 and SmolLM2 controls](numerical-divergence-analysis.md) | CUDA BF16 and Qwen CPU FP32 were blocked at the recorded host gates |
| Margin stability analysis | Complete with documented limitations | [Margin audit](logit-margin-stability.md) | Offline guarantee under a bound, no deployable state certificate |
| Guarded-verification feasibility | Complete | [Guarded verification results](guarded-verification-results.md) | No candidate demonstrated parity and worthwhile acceleration in the tested condition |
| Extended generation evaluation | Complete | [Final cohort](../../experiments/phase10/final-consolidation-v1/summary.json) | 45 primary cells and 135 measured arms with the fixed 128-output budget |
| Repeated longer-context evaluation | Complete with documented limitations | [Final cohort](../../experiments/phase10/final-consolidation-v1/summary.json) | All 15 cells at 2,048 inputs admitted under the resident trim protocol |
| 4,096-input evaluation | Hardware-blocked | [Admission calculation](../../experiments/phase10/final-consolidation-v1/admission.json) | 4,435,476,480 required bytes exceed the 4,294,443,008 reported device bytes before weights. A feasible deployment or separately validated workspace policy is required. |
| Cross-model consolidation | Complete with documented limitations | [Final report](phase10-3-final-report.md) | Dense configurations, separate source tokenizations |
| Kernel-level cause | Inconclusive | [Projection probe](../../experiments/phase10/final-consolidation-v1/operator-probe.json) | Distinct launches were observed on the synthetic activation but its output row matched exactly. Attribution requires matching launch evidence on the divergent pretrained activation. |
| Reproducibility package | Complete | [Final manifest and commands](phase10-3-final-report.md) | Requires local verified checkpoints, source files and a compatible runtime |
| Manuscript and evidence audit | Complete with documented limitations | [Evidence ledger](../evidence-ledger.csv) | No universal guarantee, novelty, cache dominance or Llama 3.1 8B claim |
| Cache-dominated parity | Deferred to subsequent research | [Entry requirements](phase10-4-entry-requirements.md) | Requires authorization and a pinned same-domain memory configuration |

The guarded negative result is a completed research outcome. Keeping canonical verification remains scientifically justified on the measured configurations. There is no validated trigger or cache reconstruction policy to promote.

The complete 128-output timing grid used the resident trim protocol. Reduced-budget and new fresh-process variants were unnecessary for these admitted contexts. Historical fresh-process timings remain a separate cohort. The only planned context with a capacity rejection was the analytical 4,096-input boundary.
