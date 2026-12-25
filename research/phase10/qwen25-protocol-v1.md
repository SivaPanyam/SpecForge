# Phase 10.3 Qwen2.5 protocol v1

This protocol qualifies the [official Qwen2.5-0.5B base checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) as a separate cross-model condition. The [checkpoint manifest](../../experiments/phase10/qwen25-v1/checkpoint.json) pins files and geometry. Existing Llama results retain their original identity.

Run the unchanged Phase 10.3 load and context admission checks. Start separate CPU BF16 and CUDA FP16 processes with a cached 256-input, 16-output smoke. Use resident SDPA and no quantization. Run the paired study on CUDA FP16 when admitted.

Use five sources in this order: Dracula (pinned Gutenberg edition), SpecForge technical documentation, CPython argparse, a synthetic periodic control, and seeded independent hex records. Re-tokenize with the verified Qwen tokenizer without special tokens. Freeze source hashes, prefix hashes, model and tokenizer identities, and runtime in the ledger before the first cell. Execute in length-major order at 256, 512, 1,024, 2,048 and 4,096 inputs, with each arm admitted immediately before execution. Use a 16-token greedy budget, EOS disabled, seed 1001, one observation per source and length, and a fixed four-token history-tail proposal.

Time cached, canonical adaptive and mixed-width arms before independent diagnostic replays. Require an observed post-prefill wide forward and exact within-arm replay to qualify a comparison. Compare full logits and eight sampled KV channels from the first head per layer only at identical causal histories. Record top-two margins, cache storage and live memory. Retain rejected, partial and invalid cells. The fixed order and single observation do not support speedup estimates.
