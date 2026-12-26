# Phase 10.4 model selection

The selected local checkpoint is [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) at `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, Apache-2.0. One instance of its dense FP16 weights serves 32 distinct, unpadded requests. Batch size is part of the numerical reference. This provides an experimentally testable aggregate cache regime on the RTX 2050 while leaving batch-one long-context feasibility open.

| Candidate | Weight file bytes | Layers / Q / KV / head width | Configured context | KV bytes/position, batch one | Analytical outcome |
| --- | ---: | --- | ---: | ---: | --- |
| SmolLM2-135M | 269,060,552 | 30 / 9 / 3 / 64 | 8,192 | 23,040 | Historical resident FP16 269,030,016 bytes. First strict logical crossover at 11,677 positions batch one, or 365 positions per row at batch 32. |
| Qwen3-0.6B | 1,503,300,328 | 28 / 16 / 8 / 128 | 40,960 | 114,688 | File proxy crossover 13,108. Official Apache-2.0 asset. Acquisition and validated low-workspace prefill required for a local batch-one attempt. |
| Llama 3.2 1B | 2,471,645,608 | 16 / 32 / 8 / 64 | 131,072 | 32,768 | File proxy crossover 75,429. Dense weights plus equivalent cache and reserve exceed the RTX 2050. Prior host staging was blocked. |
| Llama 3.1 8B | 16,060,556,376 | 32 / 32 / 8 / 128 | 131,072 | 131,072 | File proxy crossover 122,533. Dense weights alone exceed local VRAM. Manual gating and license authorization apply. |
| GPT-Neo-125M | 525,979,192 | 12 / 12 / 12 / 64 | 2,048 | At most 36,864 | Six global and six 256-window layers. Full physical cache at native limit is at most 75,497,472 bytes under dense FP16. Mixed geometry and new checkpoint make it unnecessary here. |

The file-proxy rows are analytical planning values. They do not substitute for a resident tensor inventory. The selected checkpoint already has an authorized local snapshot. No model or dependency acquisition was needed. Quantized or offloaded deployment would require a separate authorized representation, storage accounting and numerical reference. The installed CUDA environment contains Safetensors 0.8.0. No installed bitsandbytes, torchao, AutoGPTQ, Accelerate or FlashAttention package was found in that environment during the audit.

The matrix and pins use the official Qwen3 config, Meta model card and reference SKU geometry, the pinned official GPT-Neo config, and local verified SmolLM2 and Llama 3.2 assets. [Candidate ledger](../../experiments/phase10/cache-dominance-feasibility-v1/candidates.json) · [Qwen3 config](https://huggingface.co/Qwen/Qwen3-0.6B/raw/c1899de289a04d12100db370d81485cdf75e47ca/config.json) · [Meta model card](https://huggingface.co/meta-llama/Llama-3.1-8B) · [Meta SKU geometry](https://github.com/meta-llama/llama-models/blob/main/models/sku_list.py) · [GPT-Neo config](https://huggingface.co/EleutherAI/gpt-neo-125m/blob/21def0189f5705e2521767faed922f1f15e7d7db/config.json)
