# Local inference API

The API listens on `127.0.0.1:8000` and uses versioned routes under `/api/v1`. The local OpenAPI explorer is available at `/docs`.

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/health/live` | Process liveness |
| GET | `/health/ready` | Admission readiness and current target residency |
| GET | `/models`, `/runtime` | Approved aliases and actual runtime identity |
| POST | `/generate`, `/generate/stream` | Collected JSON and SSE generation |
| POST | `/requests/{request_id}/cancel` | Cancel queued or active work |
| GET | `/metrics` | Queue/worker counters and last measured memory |
| GET | `/benchmarks`, `/benchmarks/{experiment_id}` | Approved checksummed research summaries |

Send exactly one of `prompt` or `input_ids`. Token IDs enable replay of frozen inputs, with the same context and vocabulary checks as text requests. Optional fields include `model` (the installed alias `SmolLM2-360M`), `mode`, `max_new_tokens`, `do_sample`, `temperature`, `top_k`, `top_p`, `seed`, `draft_length` (1, 2, 4, or 8), `index` (configured alias `local`), `neural`, `explore`, and `ignore_eos`. Unknown fields are rejected. The default is cached greedy decoding with natural EOS.

The result identifies requested and executed modes, any fallback, revision, device, precision, policy, termination, text, committed IDs, and timings. Engine latency and TTFT begin after admission and model/index preparation. Queue, preparation, and request time are separate measurements. Stochastic retrieval executes cached target-only and reports `stochastic_retrieval_cached`.

Public errors contain `code`, `message`, and `status`. Codes include `invalid_settings`, `unsupported_model`, `unsupported_mode`, `missing_index`, `incompatible_index`, `incompatible_tokenizer`, `context_limit`, `resource_admission`, `server_busy`, `model_unavailable`, `request_cancelled`, `queue_timeout`, `request_timeout`, and `internal_inference_error`. Cancellation after a request leaves the registry returns `unknown_request`. [Streaming protocol](sse-protocol.md) · [Resource bounds](resource-admission.md)

## Release validation

The release workflow exercises request validation, SSE, cleanup, and cancellation with synthetic fixtures on Windows and Ubuntu. The archived pretrained smoke covers real HTTP generation and CUDA replay. [Phase 8 measurements](phase8-validation.md) · [Release checklist](release-checklist.md)
