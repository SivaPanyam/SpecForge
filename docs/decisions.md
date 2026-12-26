# Architecture decisions

| Decision | Rationale and reconsideration |
| --- | --- |
| Native Windows and CPU correctness path | Windows is verified and WSL returned access denied. Validate a compatible CUDA PyTorch wheel separately before profiling. |
| Transformers forwards plus custom loops | Avoid rewriting model kernels. HF generation provides a reference and an independently timed baseline. |
| Start with SmolLM2 360M/135M | Both have substantial theoretical FP16 headroom and matching tokenizer files. Qwen is a later memory sensitivity experiment. |
| FP32 CPU tests and FP16 GPU feasibility first | Quantization can change logits and the speed break-even. It adds a dependency and backend-specific work. Compare it in a dedicated stratum when a native GPU profile exists. |
| Exact verification and isolated provisional cache | A shared policy cannot safely trade off output law for speed. Separate verification semantics and cache state from controller decisions. |
| Bounded retrieval and batch size one | Limits host memory pressure and aligns with latency-focused source setups. Measure lookup and tree scoring independently before increasing scope. |

## Phase 1

- Keep a hash-pinned uv lock for the isolated CPU environment. Validate the Windows CUDA wheel in a separate venv so its runtime choice cannot silently change the CPU baseline.
- Use full-prefix forwards and one shared event iterator. Emit token IDs immediately and defer undecodable text according to tokenizer behavior.
- Separate tiny offline correctness fixtures from opt-in, resource-gated pretrained timings. Store raw Phase 1 timing JSON in ignored results.

## Phase 2

- Use Transformers DynamicCache for storage and public layer-length checks. SpecForge owns the per-request cursor and validates the committed/resident boundary.
- Keep uncached as the default. Opt-in profiling synchronizes CUDA forwards equally in both modes and records their input lengths and durations.
- Preserve per-run data and per-case summaries separately. Report timings for exact greedy matches, with divergent cases and same-prefix logits retained as evidence.

## Phase 3

- Keep proposal vectors on the draft device and reuse the production sampler. Compact inspection and benchmark output contains selected masses only.
- Validate independently loaded model outputs and tokenizer signatures before pairing. Mask invalid sampling rows consistently in the paired benchmark.
- Reuse fresh request-owned caches for proposed prefixes. Expose final cursor and position metadata for future synchronization.

## Phase 4

- Use fixed lookahead at the round boundary for stochastic requests. Draw draft tokens independently from target verification and correction RNG.
- Align each target law with the pre-token draft law and use FP64 for rejection arithmetic after the shared sampling transformations.
- Use public DynamicCache.crop for rejected suffixes. Publish the accepted cursors only after both transactions succeed.

## Phase 5 retrieval decisions

- Use bounded token-tuple comparisons in a document-local suffix array. Exact comparisons avoid lookup hash collisions and keep the persistent representation compact.
- Use one linear continuation for the optimized path and branch-local target forwards for the tree reference. The current public cache transaction interface handles crop and append. Flattened REST tree attention would also require ancestor masks, position reuse and physical cache compaction.
- Route stochastic retrieval to the existing target sampler. Corpus frequencies rank deterministic proposals and do not enter a stochastic acceptance law.
- Use small synthetic data for initial measurements. Retain source hashes and held-out exclusions in manifests and preserve the cached target as the primary timing denominator.

## Phase 6 decisions

- Keep the target cache, sampler configuration, target RNG and streaming decoder across method changes. Release method-specific draft state when leaving neural and price the cost of rebuilding it on entry.
- Seed context/arm estimates from versioned measurements. Begin cached, require evidence, and apply controlled hysteresis. Keep exploration opt-in and the tree reference standalone.
- Compare the default policy with a threshold ablation and a soft memory cap ablation. Preserve measured free-memory admission and reserve across both experiments.

## Phase 7 decisions

- Freeze prompt windows, method cells, timing budgets and the primary outcome before running CUDA. Public-domain source windows use work-level splits, and deliberate overlap controls remain labeled.
- Resample whole source works for paired confidence intervals. Repeated timings and multiple windows from one work share that work's cluster.
- Compare adaptive regret with the fastest measured cached/linear length-four run in each fully shared primary block. Keep this hindsight result outside controller selection.
- Publish the lightweight protocol, aggregates and figures. Store corpus bytes, model outputs and complete timing records under ignored paths.

## Phase 7.1 decisions

- Canonicalize greedy adaptive target forwards at every round, rather than guessing at near ties or rebuilding only when a switch occurs. The reproduced difference persisted after returning to a width-one forward, so checking only that round could preserve a noncanonical cache.
- Keep stochastic verification and standalone fixed engines on their existing paths. Bind greedy calibration to the new execution policy and preserve the exact v1 measurements.
- Run a separate correctness matrix before independent timing. Only passed parity artifacts may seed the v2 timing preparation.

## Phase 8 decisions

Use one local inference worker, bounded admission, and cooperative request cancellation. Load verified assets on demand through server aliases. Keep serving outside the inference core and show v1/v2 experiment identities separately in the read-only dashboard.

## Phase 9 release decisions

Use a venue-neutral two-column manuscript and characterize SpecForge as an empirical study and scaled reproduction. Keep historical v1 and repaired v2 artifact identities frozen. Publish the source under the project owner's authorized Apache-2.0 terms and preserve existing dataset, model and fixture declarations. Place the dashboard and study assets in the source package and keep the runtime wheel focused on importable modules.

## Phase 10.1 isolation

Keep the production schedule and historical data intact. Reuse the archived diagnostic subclass for the mixed-width arm and force matching lookaheads through the existing controller gates. Keep synchronized timing and sampled numerical diagnostics in separate passes. Publish immutable summaries and identify started but incomplete cells explicitly.

## Phase 10.2 memory gate

Retain the Phase 10.1 dense workspace estimate and engine headroom checks. A fresh process can establish whether allocator carry-over explains an initial rejection. The cached arm completed in the 4,096-token retry, but the next adaptive arm hit the hard gate at zero driver-reported free VRAM. Preserve that partial result separately and avoid reducing the estimate or resetting allocator state within the measured pair. [Evidence](../research/phase10/controlled-results.md)

## Phase 10.3 local checkpoint and admission

Verify the official published revision, weight checksum, and tokenizer/config blob identities before loading. Preserve the dense SDPA path and recheck live capacity before each arm and diagnostic replay. Keep representation changes in a separate experiment identity. [Cross-model protocol](../research/phase10/cross-model-protocol.md)

## Phase 10.3 primary cross-model candidate

Use the official pinned Qwen2.5-0.5B base snapshot for live qualification because the verified Llama snapshot requires substantially more host staging memory. Reuse the existing resident SDPA adapter and admission formula, and keep the Qwen sources and ledger separate from historical runs. The smaller KV geometry tests architecture transfer in a weight-dominated regime. The Qwen3 profile tracks a potential future cache-dominated condition. [Qwen protocol](../research/phase10/qwen25-protocol-v1.md) · [Qwen3 feasibility](../research/phase10/qwen3-0.6b-feasibility.md)

## Phase 10.4 occupied-cache crossover

Use an isolated fixed-batch experiment with the already approved SmolLM2-135M snapshot and measured live cache inventory. Keep the dense safety estimate for every control and use full-prefill width-one execution as the fixed-batch reference. [Memory analysis](../research/phase10/phase10-4-memory-analysis.md)

## Phase 10.5 synchronized batch commitment

The experimental mixed-width verifier uses a common commitment length so the dense target cache keeps one cursor and fixed row membership. Canonical verification maintains width one and evaluates each advisory chain independently. [Correctness contract](../research/phase10/phase10-5-batched-correctness.md)
