# Phase 10.3 results

**Partially complete · BLOCKED — HOST MEMORY ADMISSION.** The checkpoint and admission tooling, analytical profile, and offline portability tests are complete. The initial audit found no authorized local snapshot. The approved follow-up acquired the exact official revision and verified all seven files. CPU and CUDA admission stopped before loading. [Official pinned tree](https://huggingface.co/meta-llama/Llama-3.2-1B/tree/4e20de362430cd3b72f300e6b0f18e50e7166e08) · [Pinned identity](../../experiments/phase10/cross-model/candidate.json)

| Gate | Reached state |
| --- | --- |
| Configuration and revision | Analytical profile for the official 1B base checkpoint |
| Authorized checkpoint available | Available. All seven local files matched the pinned identities, including the weight SHA-256 and tokenizer blob IDs. |
| Model loaded and cached smoke | Not attempted on CPU or CUDA |
| Complete paired admission | Not attempted after a load. The conservative host staging estimate rejected both observed snapshots. |
| Exact Llama parity and mixed-width coverage | Not evaluated |
| Llama KV/logit diagnostics, backing storage and performance | Not measured |
| Offline decoder integration | Tiny GPT-2 and Llama GQA fixture profiles passed; synthetic Llama exercised all three paths, including a wide target forward |

## Analytical geometry and live host observations

Meta's 1B base geometry has 16 layers, 32 query heads, eight KV heads, and width 64 per head (`2048 / 32`). The published context is 131,072 tokens, with scaled RoPE. Dense batch-one FP16 or BF16 KV payload is `2 × 16 × 8 × 64 × 2 = 32,768` bytes per cached position. The published BF16 safetensors file is 2,471,645,608 bytes, about 2.30 GiB. The file size is a residency floor for the estimate. Actual resident weight, cache and workspace bytes require loading the exact checkpoint. [Meta model card](https://dev.meta.ai/llama/docs/model-cards-and-prompt-formats/llama3_2) · [Meta architecture entry](https://github.com/meta-llama/llama-models/blob/main/models/sku_list.py#L2734-L2765)

| Input + 16 outputs | Planned KV payload | Incremental device estimate including reserve |
| --- | ---: | ---: |
| 256 | 8.5 MiB | 359.625 MiB |
| 512 | 16.5 MiB | 510.250 MiB |
| 1,024 | 32.5 MiB | 955.500 MiB |
| 2,048 | 64.5 MiB | 2,422 MiB |
| 4,096 | 128.5 MiB | 7,659 MiB |

The RTX 2050 snapshot showed 3,466,277,684 free device bytes after CUDA initialization, 2,825,609,216 available host bytes, zero PyTorch allocation and reservation, and a process working set of 601,235,456 bytes. The CPU-only snapshot showed 3,133,063,168 available host bytes and a working set of 303,099,904 bytes. The conservative host loading allowance, two file payloads plus 256 MiB, is 5,211,726,672 bytes. Both snapshots were below it. Under a device-only subtraction of the weight-file floor, 256 and 512 are candidates for a live admission check and the 1,024 estimate already exceeds the remainder. No context was admitted for real Llama generation. [CPU probe](../../experiments/phase10/cross-model/cpu.json) · [CUDA probe](../../experiments/phase10/cross-model/cuda.json)

## Verification and remaining gates

The offline baseline passed 115 tests and the expanded suite passed 120. The synthetic GQA fixture tested attention-head geometry, absolute positions, cache shape and logical bytes, and canonical token parity relative to the fixture cached path. It does not measure pretrained Llama 3.2 behavior. Phase 10.1/10.2 experiment files remain byte-identical to the published baseline. [Protocol and commands](cross-model-protocol.md)

To finish Phase 10.3, demonstrate sufficient live host and device headroom for the verified local snapshot, and complete the cached smoke and three-arm paired validation with observed mixed-width decode. Phase 10.4 additionally requires a separately authorized pinned Llama 3.1 8B artifact and a feasible compute and placement configuration. Phase 10.4 was not started.

## Authorized snapshot follow-up

After user approval, the local checkpoint verifier returned `checkpoint_available` for revision `4e20de362430cd3b72f300e6b0f18e50e7166e08`. The weight file was 2,471,645,608 bytes and matched its official SHA-256. The snapshot lives under Git-ignored `models/`. Both `--authorized-local --smoke` probes returned `insufficient_memory` before model loading. Available host RAM was 3,782,615,040 bytes for the CUDA probe and 4,038,750,208 bytes for the CPU probe, below the unchanged 5,211,726,672-byte staging allowance. CUDA reported 3,466,277,684 free device bytes. No cached or paired inference was reached. [CPU admission](../../experiments/phase10/cross-model/cpu-authorized.json) · [CUDA admission](../../experiments/phase10/cross-model/cuda-authorized.json)
