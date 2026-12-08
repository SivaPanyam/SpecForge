# Exact neural speculative decoding

Use SpeculativeEngine with separate target and draft adapters. The engine checks actual output widths and tokenizer compatibility, applies the shared vocabulary mask, and owns two independent request caches and random streams. Full-attention batch-one context is capped by the smaller model limit. A memory reserve covers projected KV, target logits, and retained draft laws. CUDA failures propagate to the caller.

The prompt runs once on each model. For the first round, the saved target prefill logits predict proposal one. In a later round the target scores the pending committed token together with all proposals in one causal forward. Row zero then predicts the first proposal. Later aligned rows predict subsequent proposals and the bonus. Both models apply the same temperature, top-k, and top-p implementation at their respective aligned positions.

The requested fixed draft length is 1, 2, 4, or 8 and is capped by output budget before sampling any proposal. The draft may generate a suffix after proposing EOS. Verification stops at the first accepted EOS or other terminal event and discards any unused suffix. Greedy accepts the matching prefix and uses the target choice at the first mismatch. Stochastic generation uses exact rejection correction. An all-accepted round emits a target bonus only if EOS and budget permit.

The stream emits committed IDs after both cache transactions finish. A caller may close the iterator between events or supply a cancellation callback to stream or stream_ids. In-flight device work finishes before the next cancellation check. Target and draft state is isolated by request. See [verification math](verification-math.md) and [cache transactions](cache-transactions.md).

```powershell
.\.venv-cuda\Scripts\python.exe -m specforge generate --model models/tokenizers/SmolLM2-360M --draft-model models/tokenizers/SmolLM2-135M --cache-mode speculative --draft-length 4 --prompt "The future of AI is" --max-new-tokens 12 --device cuda --offline --stream
```

Add --sample --temperature 0.8 --top-k 24 --top-p 0.9 --seed 42 for stochastic decoding. Remote or Hub-cached model IDs require their respective revision flags. The original target-only cached and uncached modes remain available. Performance evidence is in [the Phase 4 benchmark guide](phase4-benchmarking.md).
