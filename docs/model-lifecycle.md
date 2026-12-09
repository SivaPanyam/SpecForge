# Pinned model and index lifecycle

One process owns at most one SmolLM2-360M target, one SmolLM2-135M draft and one index. The server loads them on demand on its sole inference worker. Approved weights are checked against known sizes and SHA-256 digests and loaded in local-only mode under the pinned revisions. The target remains resident across requests. The draft loads only for a neural request or explicit neural enablement in adaptive mode. There is no automatic eviction or dtype migration. Failed loads do not publish partially initialized adapters.

Clients use model and index aliases. Operators provide the model root and optional index path at launch. The configured index requires an expected SHA-256, a passing internal checksum, the configured size bound and compatible tokenizer metadata. It is retained after the first successful load. The worker owns weight and index state while each generation owns its own cache and RNG.

Runtime metadata identifies precision, device, GPU, Torch, Transformers, attention backend, policy, residency and load counts. The parity-runtime field refers to the validated adaptive greedy configuration and does not claim cross-schedule parity for standalone fixed decoding. [Numerical contract](numerical-correctness.md)
