# REST retrieval decoding

Phase 5 follows REST's longest-suffix matching, frequency-driven continuation selection and target verification. It implements a batched single-continuation verifier and an ancestor-isolated trie reference for batch-one greedy decoding. The paper's optimized tree path flattens nodes and verifies them with a custom ancestor mask in one target pass. Our reference uses separate target passes and cache transactions for each retained leaf. [REST paper](https://aclanthology.org/2024.naacl-long.88/)

A request first prefills the target cache. Each round retrieves from the committed prompt and output. The linear verifier forwards any pending committed token plus the top candidate in one causal block. Reading the logit immediately before each candidate yields the target choice for that position. Verification follows equal tokens until a mismatch, EOS or budget. At the first mismatch the target choice becomes a correction. If the full candidate matches and space remains, the target choice after the candidate becomes a bonus. A miss performs one cached target step, using the prefill logit directly when there is no pending token.

The trie sums retrieved candidate frequencies along shared prefixes. It expands the highest-frequency reachable node first, uses token tuple order for ties, and caps retained nodes at 64. The same-prefix logit is taken from the first traversed branch containing that prefix. Branches share the original target boundary, and each trial rolls back before the next begins. After following the target's greedy path, the engine replays only the accepted tokens and previously pending token into the committed cache. This reference tests ancestor isolation with ordinary causal attention. Its repeated branch scoring and replay increase cost.

For both paths the resident cache ends at the last forwarded accepted token. A correction or bonus is pending for the next round. Cancellation and exceptions release request storage. Streaming publishes committed choices and preserves byte-level decoding behavior. The greedy proof assumes equal target choices for equivalent histories. Finite-precision block kernels can change an argmax near ties, so a parity gate applies before using timing results.

REST's stochastic algorithm directly draws from the target law at the matched history. Phase 5 delegates stochastic requests to the existing cached target sampler, preserving seed, filters, token budget and EOS. CLI requests announce this fallback on standard error. API results expose the cached mode and fallback reason.

```powershell
python -m specforge generate --cache-mode retrieval --model models/tokenizers/SmolLM2-360M --revision f8027fd0eaeea54caa13c31d31b9fdc459c38b49 --index-path data/corpus.sfi --prompt 'The future of AI is' --draft-length 4 --max-new-tokens 32 --device cuda --offline
```

Use `--retrieval-strategy tree-reference`, `--max-candidates`, `--min-suffix` and `--lookup-ms` to inspect different retrieval settings. Retrieval-only generation loads the target checkpoint and index.


## Research fidelity

| Category | Scope |
| --- | --- |
| A · Reproduced algorithm components | Exact longest-suffix lookup, document-local continuations, frequency ranking, trie prefix sharing, and aligned greedy matching with target correction or bonus. |
| B · Scaled-down implementation | Bounded in-memory suffix keys, tiny synthetic corpora, one batched linear candidate and branch-by-branch tree verification. The original evaluates single-pass tree attention with larger models and datastores. |
| C · SpecForge additions | Build manifests with explicit held-out partitions and source offsets, integrity-checked portable storage, bounded lookup timeout, and explicit cached stochastic fallback. |

With the current public causal cache API, flattening sibling candidates into one ordinary causal block would change their histories. A future packed implementation needs branch-specific attention, reuse of absolute positions by depth, and reliable compaction of accepted branch KV positions. The reference uses the same causal kernels as linear generation to offer a correctness comparator for that work.

A matching trie node is identified by its token tuple, with depth equal to tuple length and parent equal to the tuple without its final element. It belongs to each ranked candidate starting with that tuple. The original lookup attached to each round keeps the candidate frequencies and source offsets from which its aggregate score and provenance can be reconstructed.
