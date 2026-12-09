# Phase 7.1 long-context parity investigation

The input is the exact archived `dracula-long--00` request from the frozen Phase 7 v1 run. It uses 1,024 input IDs, a 128-token budget, the external index, SmolLM2-360M at its pinned revision, CUDA FP16 and SDPA on the RTX 2050. The diagnostic uses the recorded adaptive choices and lookaheads. It loads the target alone because no neural arm participated in the failed trace. All 66 original local artifact hashes were checked against the published inventory. [Archived results](../research/phase7-results.md) · [Original manifest](../experiments/phase7/manifest.json)

## Aligned replay

Standalone cached, cached-only adaptive, fixed linear and archived mixed adaptive agreed through the first 66 output tokens. The first aligned logit difference for archived mixed adaptive occurred at absolute predictor position **1,027**, the first affected width-nine verification block. The first output difference occurred later, at output index **66** and predictor position **1,089**. Fixed length-four retrieval showed aligned logit differences starting at position 1,024 and still chose the cached token at the investigated boundary. A fresh uncached score over the same prefix tied at the boundary.

| Path at predictor position 1,089 | Competing logits | Result |
| --- | --- | --- |
| Cached target | 23.59375, 23.59375 | Cached token |
| Cached-only adaptive | 23.59375, 23.59375 | Cached token |
| Fixed linear length four | 23.578125, 23.578125 | Cached token |
| Archived mixed adaptive | 23.5625, 23.578125 | Other token |
| Canonical greedy adaptive | 23.59375, 23.59375 | Cached token |
| Fresh uncached | 23.578125, 23.578125 | Cached token |

The two logits differed by 0.015625 in the archived mixed schedule, one FP16 representable step at that magnitude. The forward immediately before the mismatch was width one. Earlier width-nine scoring had already changed the numerical cache. The current-width equality alone was therefore insufficient.

## Cache and kernel controls

The trace checks the absolute append range and the all-ones attention mask for each forward, and verifies both key and value sequence lengths on all layers after scoring and cropping. Archived and repaired requests begin with the same committed prompt tokens. Entries after a provisional boundary are compared only when their causal inputs match the archived cached history. The coherent legacy trace crops provisional positions and resumes at the expected pending-token boundary. Raw trace files retain committed IDs, transaction cursors, masks, position IDs, shape, scores and accepted history locally. The legacy schedule had no resident draft cache.

At the matching boundary, cached-only adaptive and repaired adaptive had zero observed difference in all 32 captured key/value layers against the independent cached request. For the legacy mixed schedule, the maximum key error was **0.03515625**, the maximum value error was **0.03125**, and layer-mean absolute errors were approximately **6.51e−5** for keys and **6.37e−5** for values. Mean layer relative L1 errors were approximately **4.69e−5** and **9.45e−5**, respectively. The earliest nonzero retained KV difference was position **1,027**.

Two independently prefilled caches with identical histories were scored at widths one and two, with the same first token. Their first-row logit vectors differed by up to **0.01953125** with default CUDA SDPA and **0.03125** with its math backend forced. This supports width-dependent floating-point execution across both tested settings. It does not isolate a single kernel as the cause. Exact cached ties choose the same ID in both cached engines. The legacy adaptive logits ranked the two IDs differently, so a different tie rule is unnecessary to explain the failure.

These checks support a numerical effect from the sequence of forward widths. The trace and independent width control did not expose incorrect positions, masks, or surviving rejected tokens. Equal lengths alone were not the evidence. The retained numerical differences started at the first wide scoring block and disappeared when verification used the cached schedule.

## Reproduction

```powershell
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase7_diagnose --directory results/phase7-v1 --block dracula-long--00 --arm B10 --assert-parity --output results/phase7-parity-replay.json
```

The opt-in command requires the archived path to reproduce the divergence and the repaired path to match the full archived token sequence. Ordinary CI runs the deterministic offline fixture without model downloads. [Correctness contract](numerical-correctness.md)

The strict replay reproduced the archived divergence and matched all 128 output IDs with the repair on the same archived request. Both independent Phase 7.1 scheduled probes reproduced the historical failure. In the strict width control, changing the second token of a width-two block left the first row unchanged under both backend settings. The first aligned difference in the historical schedule had a maximum absolute logit error of 0.0361328125. This adds evidence for a forward-shape effect without detecting future-token leakage in the tested control.
