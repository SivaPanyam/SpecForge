# Guarded verification cost and memory model

Use P for one prompt prefill, D_i for the canonical transition at decode position i, V_k for a width-k block, A for proposal generation, H for controller and synchronization overhead, J for checkpoint creation, R for restore, and T for transfer or physical duplication. Costs are sums of measured or modeled components on the critical path. Total work sums executed operations even when some overlap. Compare the same prompt, realized output budget, hardware and EOS policy.

| Design | Serial latency model | Break-even condition against cached |
| --- | --- | --- |
| Cached | P + sum(D_i) | Reference |
| Canonical adaptive | P + sum(D_i) + A + H, with observed implementation effects measured separately | Needs an offsetting reduction in other critical-path cost |
| Mixed width | P + sum(V_k + A + H) | Per block, actual covered canonical work must exceed block and control costs. Output and state must also qualify. |
| Independent dual cache | P + sum(D_i) + sum(V_k + A) + H + T, plus a second prefill if no verified immutable sharing | A serial implementation cannot remove any D_i. Overlap alone would need to beat contention, synchronization and duplication. |
| Checkpoint and replay | P + sum(V_k + A + H) + sum(J + R + T + replay D_i) | Needs a certificate to avoid some D_i before commitment, or another demonstrated offset |
| Margin or width-invariant guard | P + mixed work + certificate or changed kernel cost + fallback recomputation | Saved canonical work must exceed added overhead while preserving state |

A valid recent checkpoint avoids P and replay before that checkpoint, but an exact check still requires serial width-one replay from the last certified boundary. With maximum interval m, one reconstruction costs at most m transitions from that boundary, or P plus all preceding decode transitions on a full rebuild. This is a per-reconstruction ceiling conditional on the checkpoint actually existing, not a bound on the number of reconstructions. A delayed policy cannot stream provisional output while it waits. At the three historical mismatch indices, rebuilding from the prompt would require one prefill and 3, 1, and 1 serial steps to reach the affected predictors. [Historical margin evidence](logit-margin-stability.md)

At batch one, Qwen resident FP16 KV costs 12,288 bytes per position. At 256 inputs plus a 32-token budget the conservative full logical payload is 3,538,944 bytes. A second independently allocated full cache adds another 3,538,944 bytes at that boundary. A full checkpoint adds that much again where kept concurrently. Proposals add token and metadata buffers, plus temporary verifier logits of up to width times vocab times dtype size, and any generation workspace. A retained crop view may pin wider backing allocations. Request-local tensor shape and unique allocator backing are different measurements.

The frozen admission estimate includes two cache payloads, full prompt logits, and three FP32 dense attention score buffers plus 256 MiB reserve. It is an admission estimate for the existing path. A new dual-cache or checkpoint implementation would need a separate admission estimate for all additional backing allocations, including independent caches, staging, allocator reservation, copy or restore workspace, and proposal buffers. Peak allocation and peak reserved bytes are reported separately. Logical estimates do not establish coexistence under allocator fragmentation or WDDM pressure. [Memory policy](../../docs/model-loading-memory.md) · [Measured baseline](guarded-verification-results.md)

No parallel speedup, checkpoint copy cost, or hypothetical guarded throughput was measured. The serial work comparison rules out a critical-path advantage in the simplified additive model with equal canonical transition costs. It is not a hardware impossibility proof.
