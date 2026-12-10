# Phase 10 methodology

Freeze exact weight and source SHA-256 values, tokenizer fingerprint, model revision, source category, requested/effective lengths, generation budget, greedy EOS-disabled policy, seed, order, repetition count, reserve, diagnostic bounds and implementation hashes. Nested token prefixes share one source cluster. Store source and outputs locally, then publish only aggregate summaries and manifest-level provenance.

Use target-only cached decoding, experimental historical block verification, and production canonical adaptive verification. The fixed lookahead applies to both adaptive paths subject to their normal memory checks. A deterministic tail proposal uses only the method's own history. A pinned external index is an alternative. Capture actual chosen/executed strategy and widths, including fallbacks. A retrieval method without any wide target decode forward is uninformative about mixed-width effects.

Time the paired runs with synchronized forward timing. Run bounded numerical tracing separately. Compare only matching input-history hashes and sample identical positions, layer, head, and channel. Record the first sampled difference and top-two margin independently of exact output parity. The samples do not characterize every tensor element.

Group repeats within a source. Summaries from a single source are descriptive and carry no confidence interval. Passing multiple comparable run directories to the analysis entry point enables a 5,000-draw, seed-702 source-cluster bootstrap of parity-gated paired speedups. Intervals require at least two eligible independently declared source identities. Treat missing, incomplete, unsupported and admission-rejected cells as distinct outcomes; retain failed observations.

[Benchmark commands](../../docs/long-context-benchmarking.md) · [KV accounting](../../docs/kv-memory-accounting.md)

Phase 10.2 additionally saves full aligned logits for diagnostic predictors and exports independent case and method ledgers. See the exact controls and memory handling in the [frozen protocol](controlled-protocol.md).
