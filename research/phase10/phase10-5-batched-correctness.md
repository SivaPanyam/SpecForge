# Phase 10.5 batched numerical contract

Let the state of an arm be the ordered batch, shared target weights, one cache row per request, a common occupied cursor, and one pending emitted token in each row. Full prefill produces the first pending token. A width-one transition consumes that token, retains its key and value, and greedily selects the next pending token. The target reference fixes input IDs, row order, attention dispatch configuration, precision, position IDs, all-active masks, logits policy, budget, and pending-token convention. EOS termination and inactive rows are rejected by this experimental runner.

Canonical adaptive verification uses the same target transition. Each row independently compares the target decision with its advisory proposal. On rejection it discards the remainder of that row's proposal without changing its target state or any other row. Under deterministic transitions and identical complete prefill state, induction gives identical complete canonical state and outputs at every transition. This is a conditional contract. Exact observed outputs, full-logit comparison and sampled KV comparisons are reported separately.

Mixed width processes a pending token plus up to four proposals per row. It finds the first disagreement between each proposal row and its target predictions. If the shortest accepted prefix is k, every row commits k common verified proposals and one target-selected token. It crops the dense cache to the common boundary. Some rows with longer accepted prefixes discard otherwise eligible speculative work. The emitted last token remains pending. Wider numerical execution may change the logits and retained cache relative to width one, even when the first output tokens agree.

The runner counts physical backing with deduplicated tensor storage and caps occupied bytes at the logical payload. Cropped backing and provisional payload are reported separately. Proposals never enter the canonical cache. Production batch-one and stochastic semantics are outside this experimental module.

[Protocol](phase10-5-protocol.md)
