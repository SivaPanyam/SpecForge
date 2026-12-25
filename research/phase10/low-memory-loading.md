# Phase 10.3 standard loader memory investigation

The standard loader remained selected after fresh headroom passed the existing admission check. This condition uses the original Qwen2.5-0.5B [checkpoint files and hashes](../../experiments/phase10/qwen25-v1/checkpoint.json). The prior smoke rejections remain in the v1 record.

## What the loader does

The installed CUDA environment has PyTorch 2.11.0+cu128, Transformers 5.6.2 and Safetensors 0.8.0. Accelerate was absent. Transformers initializes the model on the meta device in its normal dense loading path. With the local Safetensors file it builds a map of lazy slices before materialization. These mechanisms already avoid a fully initialized duplicate model and an eagerly materialized state dictionary. SpecForge supplies the requested dtype and local-only settings, then moves the materialized model to the requested CUDA device. The observed CUDA allocation remained zero immediately after weight loading and rose to 996,322,304 bytes during placement. Peak process memory also includes Python, library initialization, transient tensors and CPU staging. The measurement cannot attribute every byte to a particular tensor or allocator.

A single-device map would be a separate placement experiment. The findings below use the standard CPU staging path, so they cannot establish a smaller safe bound for direct placement. No loader or admission change was needed.

## Measurement

The [sampling utility](../../benchmarks/phase10_3_profile.py) records process working set and private committed bytes, available host RAM and Windows commit, and CUDA driver and allocator readings every 200 ms and at explicit phase boundaries. Windows working set includes mapped pages and can diverge substantially from private commit. The in-process sampler can miss brief peaks or pause while Python holds the interpreter lock. PyTorch peak counters in the inference report complement the sampled CUDA series.

The CUDA load admission snapshot had 2,494,255,104 bytes (2.32 GiB) available host RAM, above the 2,244,631,104-byte threshold. CUDA had 3,466,277,684 bytes free at initialization. From Python startup to the immediate pre-weight sample, host availability fell from 3,051,286,528 to 2,361,991,168 bytes. CUDA private commit peaked at approximately 4.76 GiB of process usage, with a sampled process working set of 2.58 GiB and a minimum 0.61 GiB of available system RAM. The standard loader retained 988,065,536 bytes of parameters on the device. Loading including placement took 4.17 seconds. Cleanup returned live CUDA allocation below 10 MiB before subprocess exit, with reservation still visible in the allocator.

[CUDA stage trace](../../experiments/phase10/loading-feasibility-v1/cuda-trace.json) · [CUDA smoke](../../experiments/phase10/loading-feasibility-v1/cuda-smoke.json) · [Pretrained parity report](qwen25-results-v2.md)

![Measured available host RAM at CUDA smoke milestones](../../experiments/phase10/loading-feasibility-v1/cuda-host-memory.svg)

CPU BF16 independently passed admission with 3,210,272,768 available host bytes and generated all 16 requested tokens. CPU and CUDA each retained 988,065,536 bytes of model parameters and 3,330,048 bytes of logical and backing KV at 271 resident positions. In the two cold smokes, CPU BF16 reached first token in 25.10 s and completed in 29.29 s, while CUDA FP16 reached first token in 2.10 s and completed in 4.43 s. The CPU trace peaked at 1.42 GiB working set and 1.78 GiB private commit. [CPU stage trace](../../experiments/phase10/loading-feasibility-v1/cpu-trace.json) · [CPU smoke](../../experiments/phase10/loading-feasibility-v1/cpu-smoke.json)
