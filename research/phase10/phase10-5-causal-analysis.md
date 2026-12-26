# Phase 10.5 causal analysis

Occupied KV-to-weight ratio is a derived property of cache geometry, committed sequence length, placement and resident weights. The fixed-batch primary experiment keeps model, dtype, row membership and source prefix construction fixed, while context length changes score and cache tensor shapes, workspace and free memory. A one-position change across the crossover also changes the positions and logits being compared. No intervention in this study holds those properties fixed while independently varying the ratio.

The fixed-context batch controls change tensor batch geometry and cache size together. The matched-occupancy controls keep aggregate prefill payload approximately comparable but change sequence length, batch size, attention work and the row subset. Memory admission and allocator behavior can also censor the configurations that run. These comparisons characterize alternative explanations and cannot identify the crossover as a cause.

Aligned differences after a wide forward are consistent with width-sensitive numerical execution. Layer-wise retained KV measurements and the alternating-width follow-up assess persistence. The sampled projection cannot identify the first affected operation or a specific kernel. Failure at low margin alone supplies no executable state guard.

[Protocol](phase10-5-protocol.md) · [Numerical results](phase10-5-numerical-results.md)
