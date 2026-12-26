# Evidence audit

The [ledger](evidence-ledger.csv) records 30 quantitative claim groups, with runtime, configured policy, model revisions, artifact paths, analysis, and interval or reason an interval is inapplicable. The [citation ledger](citation-ledger.md) traces the six external references. The paper describes an empirical systems study and scaled reproduction. It makes no priority claim and asserts no cross-backend numerical equivalence.

| Evidence | Verification on the release host | Public access |
| --- | --- | --- |
| Phase 1–6 | Engineering evidence retained in project history and phase-specific reports. Excluded from manuscript throughput estimates. | Reports and code |
| Phase 7 historical v1 | All 66 local inventory entries matched SHA-256, including raw blocks, index bytes and diagnostic. Reanalysis of local records matched the published timing summary byte for byte. | Frozen manifest, setup, summary, calibration, figures and hashes. Raw traces are local. |
| Phase 7.1 v2 | All 89 local inventory entries matched SHA-256. Reanalysis of independent timing blocks matched the published timing summary byte for byte. Parity replay and stochastic smoke have separate evidence paths. | Frozen parity and timing manifests and summaries, setup, calibration and hashes. Raw traces are local. |
| Phase 8 | Compared HTTP and dashboard statements with the retained local reports. | Validation report and executable harness. Response records are local. |

Phase 10.3 adds standard-loader memory profiles and a pretrained Qwen three-arm grid. Its public ledger retains source identities, admission, output hashes and aligned numerical summaries. Timing belongs to this fixed-order feasibility protocol. [Qwen report](phase10/qwen25-results-v2.md)

Phase 10.3.1 compares width-controlled operation outputs, retained cache data and independently scored logits only at aligned histories. The public artifacts distinguish experimentally reproduced outputs from archived evidence and admission rejections. [Divergence report](phase10/numerical-divergence-analysis.md)

The closure evidence separates extended resident-model timing, numerical replays, independent inputs and historical cohort references. [Final research synthesis](phase10/phase10-3-final-report.md)

The release checks independently hash the public inventory during CI. The full local inventories had no missing entries on this machine. The five retained Gutenberg plaintext editions also matched their frozen source digests. A remote checkout has no raw corpus bytes, raw timing blocks, generated tokens, or local weights. The public aggregate is auditable against its hash and can be regenerated from a correctly reproduced workload. The local byte-for-byte comparison is a reanalysis of existing measurements and does not constitute a new timing run.

The historical external subset interval includes unity. The synthetic high-overlap subgroup has only two independent clusters. Historical adaptive uses correctness-conditioned pairs. Repaired adaptive preserved parity in the frozen grid and added a median 227.8 ms against its own independently measured cached baseline. Phase 8 is an integration and reliability smoke test.

Phase 10.4 inventories unique tensors by CUDA storage and caps counted cache by occupied logical payload. Public evidence retains the rejected 512-input admission and the first output mismatches for width-five controls. [Feasibility report](phase10/phase10-4-feasibility-results.md)

Phase 10.5 publishes frozen batch identities, arm-level memory and timing, reconstructed alignment summaries and normalized public artifact hashes. Raw token IDs remain in ignored storage. [Phase 10.5 report](phase10/phase10-5-final-report.md)
