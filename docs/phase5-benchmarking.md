# Phase 5 benchmark

Run the pinned local checkpoints in the existing CPU or CUDA environments. The harness verifies both safetensors sizes and SHA-256 digests before loading. The CPU uses BF16 and four PyTorch threads. The CUDA path uses FP16 on the local RTX 2050. Both use Transformers 5.6.2 and synchronized forward instrumentation where applicable.

```powershell
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase5_retrieval --device cuda --output results/phase5-cuda.json --warmups 1 --repeats 3
.\.venv-phase1\Scripts\python.exe -m benchmarks.phase5_retrieval --device cpu --validate-only --output results/phase5-cpu.json
```

B0 is cached target-only, B1 is neural speculation, B2 is linear retrieval, B3 is the branch-isolated tree reference, and B4 forces a miss with a minimum suffix of 64 against a maximum indexed suffix of 16. B1, B2, and B3 sweep lengths 1, 2, 4 and 8. The target-only smoke probes precede loading the neural draft. The benchmark then retains both models across arms so shared residency has the same effect across comparisons. Cached and retrieval-only CLI calls need only the target.

The workload includes repetition, common and unseen text, code, short and long contexts, no match, ambiguity, matches across documents, and a source-boundary fixture. The long prompt is capped at 512 tokens on CUDA and 128 on CPU. Each run generates eight tokens with EOS disabled for latency comparability. Separate offline tests exercise EOS and context boundaries. Arm order is shuffled within each prompt and repetition with seed 305. Paired speedup uses B0 from the same prompt and repetition. The small and large index measurements isolate build and lookup scaling from model inference. The paired generation grid uses the larger index.

The output JSON contains measured repetitions, parity failures if any, per-arm summaries, the two index manifests and separate load timing. Run fields include time to first token, prefill and forward timings, lookup, preparation, verification, rollback, target calls and positions, cache payload, proposal utilization and process/device memory. Lookup and verification timings reported per request sum the corresponding round measurements. Tree utilization divides accepted tokens by retained nodes. Per-case paired speedup ranges are descriptive and the synthetic grid cannot establish corpus-scale speedups or a general latency confidence interval. The [project state](../PROJECT_STATE.md) records observed results.

See the [Phase 5 results report](phase5-results.md) for the full measured comparison and the results by workload.
