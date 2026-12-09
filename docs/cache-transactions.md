# Speculative cache transactions

The existing RequestCache owns a full-attention DynamicCache. The transaction records its committed and resident boundary, scores provisional blocks at the actual resident position, and leaves the public cursor at the entry mark until commit. Every forward checks all layer lengths. DynamicCache.crop truncates each layer to its accepted resident length through the pinned public API.

If the round starts with a pending committed token, prepend it to the target block. Its output row predicts the first proposal. With a fully resident prefix, use the cached prefill logits, then read candidate row i to predict token i+1. The last candidate row represents the bonus law. The accepted resident prefix is the old committed length plus accepted proposal count. On rejection, crop the target to this extent and keep the correction pending. On full acceptance, leave the bonus pending. The draft can be one additional token behind because its final proposal need not be forwarded to sample that proposal. At the next round, forward the draft's pending committed suffix together before proposing again.

Exceptions and cancellations before commit restore entry boundaries, even after a model partially appends. If rollback itself fails, invalidate the cache. Request cleanup releases both caches and a subsequent request starts fresh. Cooperative cancellation checks run around scored blocks and between emitted events. No rejected suffix is reused, and streaming sees only verified output.

## Adaptive transitions

The adaptive engine keeps the target transaction cursor across every strategy. A new strategy sees the same committed history and pending token. The target cache stays resident during method changes. Neural entry prefills only the independent draft cache. Retrieval lookup failures detected before target mutation can use a cached target step. A target-forward exception propagates after transaction cleanup. [Switching and sampling](adaptive-controller.md)

## V2 greedy cache contract

An adaptive greedy transaction scores the previously pending ID once. It then scores a proposed ID only after the target accepts it and needs the successor's law. The target cursor ends at the same resident boundary as cached autoregression, including a terminal accepted ID that remains pending. The v2 commit checks that it retains exactly one pending token and never crops a rejected target proposal. The draft remains independently transactional. [Numerical contract](numerical-correctness.md)
