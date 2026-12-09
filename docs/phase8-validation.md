# Phase 8 local serving validation

Start from the published Phase 7.1 checkpoint `b1cae15a958e3cc1015b43d6f5f5e1c8cbd70d83`. The inference core is shared with the CLI, including the canonical adaptive greedy schedule, existing stochastic verification and per-request caches.

## Reproduction

```powershell
.\.venv-phase1\Scripts\python.exe -m unittest discover -s tests -v
.\.venv-phase1\Scripts\python.exe -m benchmarks.phase8_http --device cpu --output results/phase8-cpu-new.json
.\.venv-cuda\Scripts\python.exe -m benchmarks.phase8_http --device cuda --output results/phase8-cuda-new.json
.\.venv-dashboard\Scripts\python.exe -m benchmarks.phase8_dashboard --output results/phase8-dashboard-new.json
```

The HTTP harness starts a private loopback server and tests all five modes, collected/streamed reconstruction, stochastic retrieval fallback, queue saturation, explicit active and queued cancellation, disconnection, resource cleanup, and single model/index residency. The CUDA path replays the archived 1,024-token Dracula request through actual HTTP and compares the 128 committed IDs against both cached API output and the archived baseline. The dashboard harness starts a second local process and uses Streamlit's agent API to verify live playback, benchmark navigation and hardware readings.

## Offline and CPU evidence

The baseline passed **89/89** offline tests. The expanded suite passed **99/99**, including fixture tests for schema validation, file-path rejection, body size, memory rejection, exact committed SSE, split UTF-8, natural EOS, model reuse, shutdown, failure recovery, artifact integrity, and dashboard connection parsing. The expected injected model error was logged internally and returned a sanitized response.

Pinned CPU BF16 HTTP returned equal token IDs across all five modes on the four-token smoke prompt, reconstructed the SSE output, and disclosed the stochastic retrieval fallback. It admitted 11 jobs, completed eight, cancelled three, and rejected one with HTTP 429. Active and queued counts returned to zero. Explicit active cancellation took about 0.44 seconds in that single observation. The target, draft and index each loaded once. Host peak working set was about 1,337 MiB. The fixture and network smoke tests have different purposes. None of these timings is a throughput claim for the serving layer.

Initial validation caught an adaptive telemetry type mismatch, a shutdown job-registry iteration error, and an overconservative duplicate model-load memory allowance. The serving adapter now distinguishes fixed and adaptive round types, cancels job objects on shutdown, and checks one verified mapped/copied weight payload plus the configured reserve in each memory domain. The engines still perform their own admission checks. [Deployment commands](deployment.md)

## Pinned CUDA integration

The RTX 2050 run used CUDA FP16, PyTorch 2.11.0+cu128, Transformers 5.6.2, SDPA and the pinned target and draft. All five HTTP modes matched on the smoke prompt. The exact archived 1,024-token Dracula input matched all **128** archived output IDs in both cached and adaptive HTTP requests with adaptive exploration enabled. SSE reconstructed the collected output and stochastic retrieval disclosed its cached fallback.

The bounded-load run completed 10 requests, cancelled three, and returned HTTP 429 for the extra request at capacity. Active cancellation took about **0.16 seconds** in that single observation. Disconnect cleanup and a subsequent generation passed. The target, draft and index each loaded once. Process peak CUDA allocation was about **1,175 MiB** and peak host working set was about **2,567 MiB**. Both active count and queue depth ended at zero. These are smoke measurements, with no claim about performance under sustained public load.

## Live dashboard

Streamlit 1.68.0 connected to the loopback CPU API. Its agent API exercised the playground button, observed one completed backend generation, loaded the two separate benchmark experiments, and opened the hardware monitor. The smoke stores a lightweight verification result under the local results directory. Interactive behavior was verified through agent snapshots. A browser screenshot was not captured.
