# Autoregressive engine

`load_model(ModelConfig(...))` returns the model, tokenizer and inspected metadata with a positive context window. A remote or cached ID requires a full commit SHA. A local directory loads offline, and may carry a supplied provenance revision. No remote Python code is trusted. Auto chooses CUDA/FP16 when CUDA is available and CPU/FP32 otherwise. A requested CUDA device that is unavailable returns an actionable error. The tokenizer adds its configured special tokens by default. An optional user chat template must be explicitly requested. Input containing only whitespace is invalid.

```text
encode prompt, check context, vocabulary and EOS IDs
reserve at most the allowed output positions
while there is room and tokens are requested:
    compute logits over the full committed prefix with an all-ones attention mask
    sample from the final-position logits
    append and emit the token
    stop after emitting an EOS ID
emit final result and any deferred text
```

The unpadded batch has size one. The engine uses evaluation and inference modes. The uncached path calls model forward with `use_cache=False` for every token. Each generated token, including EOS, corresponds to one forward call. A prompt beyond the context raises an error. A prompt that exactly fills context produces no new tokens. New tokens are capped so the combined length stays within the context. `eos_token_ids=None` adopts model metadata, and an empty tuple disables EOS stopping. Reject EOS IDs or prompt IDs outside the model vocabulary. Zero maximum new tokens returns a terminal event with no forward call.

For greedy decoding, use the lowest ID among tied maxima. `do_sample=False` and temperature zero both select greedy behavior. For categorical sampling, divide centered logits by positive temperature, keep the highest k scores (ties by lowest ID), then keep the smallest sorted prefix whose normalized cumulative probability reaches p. The crossing token is retained. Renormalize and sample with a device-specific generator whose seed is scoped to the request. Finite values with negative-infinity masked alternatives are accepted. Reject NaN, positive infinity, or fully masked inputs. Compute normal probabilities in FP32 or FP64 for double inputs and extreme temperature values. The public probability function exposes the actual post-processing law for later exact verification.

Both methods consume the same token stream. Token events are ordered and zero-indexed. ByteLevel streaming buffers incomplete UTF-8, while other tokenizer decoders defer text until the terminal event. The terminal event contains the full GenerationResult and any remaining delta, including the tokenizer's treatment of incomplete trailing bytes. Concatenating deltas reconstructs the decoded completion. Timing includes encoding, token iteration and decoding but excludes model loading. Consumer delays may contribute to streaming duration.

See [setup and example commands](../README.md) and [environment notes](environment.md).

## Phase 2 interface

Use `GenerationConfig(cache_mode="cached")` or CLI `--cache-mode cached` for the KV path. Default mode is uncached. Sampling and text emission are shared. Exact token workloads can call `generate_ids` or `stream_ids` to bypass tokenization and special-token insertion. Cache mode, the forward trace, and the final cursor are returned with the existing generation metadata. With profile=True, the result exposes completed-forward prefill/decode durations and observed final KV tensor payload. First-token and total wall-clock timings also include request setup and sampling; text requests include tokenization. Individual forward durations are null without profiling, and decode duration is null when no post-prefill forward occurs. [Cache lifecycle](kv-cache.md)

## Phase 4 integration

Use the speculative mode through `SpeculativeEngine` or the CLI. It scores fixed draft blocks and emits only verified tokens through the same event contract. The result adds per-round accepted/committed counts, correction and bonus IDs, timings, and both final cache positions. The target forward trace includes the initial prefill and each scoring block. See [speculative mode](speculative-decoding.md).
