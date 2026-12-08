# Neural draft generation

Use DraftGenerator.propose with a committed token-ID prefix, maximum proposal length, and the shared SamplingConfig. Every request creates an independent generator and a draft-owned DynamicCache. The generator copies the input IDs and returns proposed IDs and immutable cursor metadata. It shares the Phase 2 prefill and single-token loop. The final proposal token remains pending and the request releases its KV storage on termination or error. Phase 4 can build longer-lived state from this cursor contract.

For each position i, compute q_i over the shared model-output vocabulary conditioned on the committed prefix and the preceding proposed IDs. First mask unmapped rows, any distinct PAD token, and explicitly disallowed IDs. Then apply greedy selection or temperature, top-k, and top-p in that order. Greedy yields a point mass. The sampler normally builds probabilities in FP32 with FP64 handling for double inputs or extreme positive temperatures. The proposal holds every actual q_i on the model device and gathers the selected mass from the same tensor used for selection. Ordinary JSON contains only selected masses, IDs, timing and metadata. The captured tensors have no gradient graphs.

Pair validation independently forwards a token through each loaded model and checks actual logit shape against the declared vocabulary and complete tokenizer mapping. It compares fast tokenizer normalization, tokenization and special-token rules, model BOS/EOS/PAD settings, device and dtype. Each model enforces its own context limit. The benchmark uses the intersection of their contexts. The target is never passed to DraftGenerator. Its cache, masks, weights and random stream remain independently owned.

## Correctness record

The offline replay evaluates the known proposed prefix with uncached full-prefix forwards and recomputes the conditional law after masking, temperature, top-k, and top-p. It compares the complete vector, normalization and selected mass at each step. A separate scripted case checks a manually calculated temperature-scaled, top-k/top-p-truncated law. The tests also force EOS and a forward exception, check positions and masks, and verify successful and failing draft requests preserve an active target cache and RNG.

## CLI

Use a local checkpoint for offline inspection.

```powershell
.\.venv-cuda\Scripts\python.exe -m specforge draft --model models/tokenizers/SmolLM2-135M --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --offline --prompt "The future of AI is" --draft-length 4 --device cuda --temperature 0
```

Add --sample, --seed, --top-k and --top-p for categorical proposals. See [reproduction commands](environment.md#phase-3-neural-draft-validation) and [measured results](../PROJECT_STATE.md).

The Phase 3 proposal inspection API still uses a fresh cache for each call. [Phase 4 generation](speculative-decoding.md) maintains a separate draft cache for the lifetime of a speculative request and rolls it back to the accepted prefix each round.
