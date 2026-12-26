# Research communication materials

## Research summary

Speculative decoding can score multiple proposed tokens in a target call. Changing the width can also change finite-precision calculations. SpecForge measures exact greedy outputs, full logits while histories still match, sampled retained cache, and paired latency. On an RTX 2050, 32 unpadded SmolLM2-135M requests reached 269,107,200 bytes of occupied cache against 269,030,016 bytes of weights. Canonical verification matched all 36 primary batches. Synchronized mixed width matched three and saved no target calls in that workload. Cache occupancy and execution geometry changed together, so the study leaves causal attribution open.

## Portfolio description

Built a pinned Python research system for cached autoregression, neural and suffix-retrieval speculation, and canonical verification. Designed CUDA admission and physical KV accounting, diagnosed delayed greedy divergence with aligned replay, and published checksummed benchmark artifacts and reproducible CPU tests.

## LinkedIn draft

I wrapped up SpecForge, a reproducible study of speculative decoding on an RTX 2050. One finding was that a wide verification step can change retained numerical state before a later width-one step changes a token.

Using 32 distinct prompts, the occupied KV cache crossed the resident model-weight footprint at 365 positions per request. Across the primary grid, canonical verification matched all 36 cached batches. Synchronized mixed width matched three, and neither schedule cut the target-call count in this workload.

The repository includes the paper, numerical traces, memory accounting, and reproduction commands. https://github.com/SivaPanyam/SpecForge

## Demonstration script

- Open on the test question and the fixed-batch model and GPU configuration.
- Show cached and canonical width-one schedules beside the mixed target forward and crop.
- Show the crossover and the two parity bars. Explain the distinction between row and whole-batch agreement.
- Present the delayed width-one mismatch and the target-call result.
- Close by showing the public artifact index and the offline reproduction command.

## Presentation outline

1. Numerical reference and why execution shape matters.
2. Architecture and state transitions.
3. Aligned divergence case and retained cache.
4. Same-device occupied memory measurement.
5. Paired correctness and performance.
6. Reproduction, limitations, and open questions.

## Resume entry

**SpecForge | Python, PyTorch, CUDA, inference systems** — Built and audited a speculative-decoding research system. Demonstrated occupied KV-cache dominance on an RTX 2050 and verified exact canonical output in 36/36 fixed-batch comparisons. Published a reproducible evaluation bundle with 148 offline tests.
