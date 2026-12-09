# Admission and monitoring

The localhost service has one inference thread and a bounded FIFO executor backlog. The default allows one active and two waiting requests. When all slots are occupied, admission returns HTTP 429. A waiting request expires at 30 seconds. An active request has a cooperative 180-second budget. Cancelled queued work can release immediately. A running task retains its slot until its generator closes.

The POST body limit is 64 KiB before JSON parsing. Defaults cap input at 2,048 tokens, output at 128 tokens and their sum at 2,176 tokens or the checkpoint context window, whichever is smaller. The retrieval index limit is 64 MiB including the read budget. Lookahead accepts 1, 2, 4 or 8. The default reserve is 256 MiB. The worker checks live available device memory and, during loading, host RAM against the pinned weight payload and reserve. Per-generation checks estimate KV, logits and draft memory before using the engines' own guards. PyTorch allocation errors report a sanitized 503.

Each job has a 16-event output buffer. A slow client pauses the producer rather than expanding the buffer. On shutdown the service cancels queued work, signals active work and joins the worker. It cannot interrupt a kernel already submitted to CUDA.

Counters and the latest hardware sample are process-local. The sample comes from Torch allocator and driver APIs and psutil after requests. Allocated and reserved VRAM are Torch readings. Free and total VRAM are driver readings. Windows process peak working set is reported when available. [Lifecycle](model-lifecycle.md)
