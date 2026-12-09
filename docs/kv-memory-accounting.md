# KV memory accounting

For dense standard attention, payload is 2 × batch × layers × KV heads × head dimension × cached positions × bytes per element. The factor of two accounts for keys and values. MHA uses all query heads as KV heads. GQA uses the configured KV head count. A layer-level sliding-window estimate replaces cached positions with the lesser of positions and window size. The estimate describes logical payload and excludes allocator state and workspace.

The dense DynamicCache inspector enumerates key and value tensors and records length and per-layer logical bytes. Each device/storage pointer contributes its backing allocation once, even when cropped or shared views point to it. The measured final storage can exceed logical bytes. Physical allocator peaks, reserve, free device memory and host RSS remain separate measurements. A domain is cache-dominated only when measured KV storage in it exceeds measured model parameter storage there.

The Phase 10.1 execution adapter supports dense resident full attention. Quantized cache payload estimates would need separate metadata, scale and residual-buffer accounting; offloaded caches require inspecting residency and transfer. Sliding-window estimates are available independently of execution.

[Hardware feasibility](phase10-model-feasibility.md)
