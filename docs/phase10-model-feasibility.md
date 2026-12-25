# Phase 10 model feasibility

The Llama 3.1 8B analytical reference uses 32 layers, 32 attention heads, eight KV heads, head width 128, and a 131,072-token configured context. Meta confirms the 128K context and GQA. The published configuration mirror supplies the numeric geometry because the official config file is gated. [Meta model card](https://huggingface.co/meta-llama/Llama-3.1-8B) · [Configuration mirror](https://huggingface.co/unsloth/Llama-3.1-8B/blob/main/config.json) · [Analytical profile](../experiments/phase10/model-profiles/llama-3.1-8b.json)

| Cached positions | Theoretical batch-one FP16 KV payload |
| ---: | ---: |
| 2,048 | 256 MiB |
| 4,096 | 512 MiB |
| 8,192 | 1 GiB |
| 16,384 | 2 GiB |
| 32,768 | 4 GiB |
| 65,536 | 8 GiB |
| 131,072 | 16 GiB |

Each position consumes 128 KiB. The byte payload first exceeds a hypothetical **4.9 GB decimal** weight representation at **37,385** cached positions. The weight estimate depends on the quantized configuration. A 4 GiB RTX 2050 cannot hold this hypothetical weight representation and full FP16 cache in VRAM. A later Llama experiment requires a verified placement, adequate headroom, and an approved checkpoint and hardware configuration.

Phase 10.1 validates only the existing pinned SmolLM2-360M runtime. Its configured context is 8,192 and its FP16 or BF16 KV payload is 40,960 bytes per position. Requested prompt plus output must fit the effective context; e.g. the largest input with a 128-token budget is 8,064. An admission pass is an estimate. The runner takes a device/host snapshot and accounts for cache growth, dense logits, extra cache copies and a workspace allowance. Adaptive engine admission still checks the live budget.

The analytical Qwen3-0.6B profile estimates the batch-one KV crossover at 13,108 positions and 4.375 GiB of KV at its configured limit. [Qwen3 feasibility](../research/phase10/qwen3-0.6b-feasibility.md)

[Accounting scope](kv-memory-accounting.md)
