# Architecture

Batch-one Python orchestration over PyTorch and Transformers forward passes. The request owns tokens, RNG streams and caches. The model backend owns model weights and device-specific calls. The table describes the implemented inference paths and the planned components for later phases.

| Component | Interface and invariant |
| --- | --- |
| Tokenizer and model adapter | Encode/decode and expose vocabulary, special IDs and context limits. Forward takes token IDs, positions and optional cache, returns logits and cache. |
| Sampling | Process logits over the committed or hypothetical prefix using a common settings object. Expose normalized probabilities, argmax and sampled IDs. |
| Autoregression | Generate from the target adapter. Prefill yields next-token logits, and each decode step commits one token. The uncached path forwards the full prefix. |
| Cache manager | Own request-local KV state and track absolute positions and pending tokens. Provisional commit and truncation are Phase 4 work. |
| Neural proposer | From a committed prefix and token budget, return candidate IDs, the matching conditional Q vectors and final cursor metadata. The proposal request releases its cache. |
| Retriever | Query target-token suffix and return a bounded candidate sequence/trie with provenance. A CPU index owns corpus metadata and never crosses document boundaries. |
| Verifier | Score provisional continuations, return committed IDs and acceptance counts. Use residual correction for neural proposals and direct target matching for retrieval. |
| Monitor | Snapshot context length, free/allocated/reserved GPU memory, CPU RSS and timed stages. Sampling overhead is measured and polling can be throttled. |
| Controller | Choose method and allowable draft length from recent cost/acceptance and a memory budget, then observe round outcomes. It never changes target sampling parameters. |
| Benchmark runner | Replay named workload/configs through the same generation interface and write events, timings and reproducibility metadata. |
| API/dashboard | FastAPI exposes request validation and SSE, with bounded concurrency and cancellation. Streamlit calls the API and reads benchmark outputs. |

In the planned verifier, on rejection, discard provisional state after the accepted prefix, commit one target correction and synchronize both models before reusing their caches. Greedy and stochastic verification consume logits for the token immediately after the scored prefix. A fallback must restart from the last committed boundary with coherent target and RNG state. Avoid switching on a partially consumed draft. For stochastic neural lookahead start with a length fixed at the round boundary. Any within-round stopping based on realized draft tokens needs a proposal-law argument and dedicated correctness tests.

Start the controller with a cached autoregressive safe mode and fixed-length choices. Compare context-bucketed observations of elapsed time and committed tokens, use hysteresis for switching and include cache catch-up costs. Exclude infeasible choices using estimated peak memory and a measured reserve. Profile transitions before allowing draft eviction or CPU offload. Benchmark steady and transient regimes.

## Phase 1 implementation

The implemented path consists of ModelConfig and ModelAdapter (device placement, tokenizer and forward), SamplingConfig and probabilities (pure request law construction), and AutoregressiveEngine (shared stream and collected generation). The CLI calls the same engine. Uncached forwards receive the complete prefix and an unpadded attention mask with caching disabled. See [engine semantics](autoregression.md).

## Phase 2 implementation

Each cached request owns a DynamicCache plus a SpecForge cursor. Prefill forwards all input tokens once and samples from its final logits. Subsequent calls forward just the pending emitted ID with its absolute position and an attention mask spanning the resident and current tokens. Cached and uncached modes reuse the same sampling and streaming logic. [Cache invariants and lifecycle](kv-cache.md)

## Phase 3

The DraftGenerator uses the shared autoregressive loop and sampler. It owns its request seed, proposal cache and vocabulary policy. A narrow internal sampling hook records each final normalized distribution after masking and transformations, alongside its selected mass. The compact inspection output exposes token and cursor metadata without serializing full vocabulary vectors. See [neural drafting](neural-drafting.md).

## Phase 4

SpeculativeEngine scores one target block per round and applies exact conditional verification before emitting any output. Each model uses a request-local transaction over DynamicCache. The accepted boundary survives; correction and bonus tokens remain pending where necessary. [Speculative interface](speculative-decoding.md) · [Cache transactions](cache-transactions.md)

## Phase 5

`SuffixIndex` owns a bounded CPU datastore and returns ranked token continuations and source offsets. `RetrievalEngine` consumes the same generation configuration and target cache transactions as the existing paths. Linear verification forwards one causal block. The trie reference scores branch-local blocks and replays the committed path. Stochastic requests enter the cached target-only path. [REST implementation](rest-decoding.md) · [Index format](retrieval-index.md)

## Phase 6

`AdaptiveEngine` owns one target cache across the cached, neural and linear retrieval paths. A request-local controller estimates time per committed token, admits strategies against current memory projections, and chooses at a committed boundary with hysteresis. The neural draft joins by constructing a separate cache for the current history. [Controller](adaptive-controller.md) · [Memory policy](hardware-policy.md)

## Phase 7

The evaluation runner consumes a frozen manifest, verified token fixtures and indexes, and the existing decoding engines. It records complete paired blocks, resumes by block ID, and validates parity before deriving speedups. Analysis and plotting run offline from those records. [Frozen protocol](phase7-experiment-design.md)

## Canonical adaptive greedy verification

Phase 7.1 keeps the controller and proposal sources while using the cached target's one-token decode geometry for greedy decisions. Only accepted predecessors reach the target cache. Stochastic verified blocks retain the earlier execution path and calibration identity. [Correctness contract](numerical-correctness.md)

## Phase 8 serving layer

FastAPI admits bounded requests to a single inference worker. The model manager verifies and retains approved checkpoints and one optional index. A bounded queue transports committed engine events to JSON or SSE responses. The Streamlit console consumes the API for generation, provenance-separated benchmark evidence and hardware readings. [Resource admission](resource-admission.md) · [SSE](sse-protocol.md)

## Release scope

The candidate packages inference and serving modules in a Python wheel. The source distribution also includes experiment manifests, benchmark runners and the dashboard entry point. The manuscript traces the engineering components and studied schedules. [Release notes](../RELEASE_NOTES.md) · [Manuscript](../research/manuscript/README.md)

## Phase 10 research harness

The benchmark layer profiles model geometry, freezes prompt and runtime identities, and calls the existing cached and adaptive engines. Mixed-width verification is exposed through the archived diagnostic subclass. Separate diagnostic passes inspect same-history KV samples and backing storage. [Benchmark structure](long-context-benchmarking.md)

## Final research record

[Research index](../research/README.md) | [Final synthesis and evidence](../research/publication/README.md) | [Clean-source audit](../research/final-reproducibility-audit.md)
