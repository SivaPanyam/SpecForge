"""Versioned localhost inference API and committed-token SSE transport."""
import argparse
import asyncio
from concurrent.futures import CancelledError
from contextlib import asynccontextmanager, aclosing
from hashlib import sha256
import json
from pathlib import Path
from queue import Empty
from time import perf_counter
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, model_validator

from .serving import InferenceService, Limits, ModelManager, PINS, ServiceError

Mode = Literal["uncached", "cached", "speculative", "retrieval", "adaptive"]


class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    prompt: str | None = Field(default=None, min_length=1, max_length=32768, pattern=r"\S")
    input_ids: list[StrictInt] | None = Field(default=None, min_length=1, max_length=4096)
    model: str = Field(default="SmolLM2-360M", max_length=64)
    mode: Mode = "cached"
    max_new_tokens: int = Field(default=32, ge=1, le=1024, strict=True)
    do_sample: bool = False
    temperature: float = Field(default=1, ge=0, le=10)
    top_k: int | None = Field(default=None, ge=1, le=49152, strict=True)
    top_p: float = Field(default=1, gt=0, le=1)
    seed: int | None = Field(default=None, ge=0, le=2**63-1, strict=True)
    draft_length: Literal[1, 2, 4, 8] = 4
    index: str | None = Field(default=None, max_length=32)
    neural: bool = False
    explore: bool = False
    ignore_eos: bool = False

    @model_validator(mode="after")
    def one_input(self):
        if (self.prompt is None) == (self.input_ids is None):
            raise ValueError("provide exactly one input")
        return self


class GenerationMetrics(BaseModel):
    prompt_tokens: int
    generated_tokens: int
    seconds: float
    first_token_seconds: float | None
    queue_seconds: float
    admission_seconds: float
    request_seconds: float
    forwards: int
    tokens_per_second: float | None
    proposed: int | None = None
    accepted: int | None = None
    committed: int | None = None
    retrieval_hits: int | None = None
    retrieval_rounds: int | None = None
    verify_seconds: float | None = None
    cache_sync_seconds: float | None = None
    switches: int | None = None
    fallbacks: int | None = None
    strategies: list[tuple[str, int]] | None = None


class GenerationResponse(BaseModel):
    request_id: str
    text: str
    token_ids: list[int]
    requested_mode: Mode
    executed_mode: Mode
    fallback_reason: str | None
    revision: str | None
    device: str
    precision: str
    policy: str
    termination: Literal["eos", "max_new_tokens", "context_window"]
    metrics: GenerationMetrics


class BenchmarkMethod(BaseModel):
    pairs: int = Field(ge=0)
    total: int = Field(ge=0)
    tps: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    median: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    interval: tuple[float, float] | None = None
    ttft_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    peak_allocated_mib: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class BenchmarkSummary(BaseModel):
    manifest: str
    methods: dict[str, BenchmarkMethod]
    valid_trials: int = Field(ge=0)
    fixed_length_trials: int = Field(ge=0)
    failures: list[dict]
    controller: dict = Field(default_factory=dict)


EXPERIMENTS = {
    "phase7": ("manifest.json", "summary.json", "cuda-setup.json"),
    "phase7-v2": ("performance-manifest.json", "performance-summary.json", "performance-setup.json"),
}


def benchmark(root, name):
    if name not in EXPERIMENTS:
        raise ServiceError("missing_experiment", "Unknown research experiment.", 404)
    folder = (root / name).resolve()
    if folder.parent != root.resolve():
        raise ServiceError("artifact_unavailable", "Experiment path is invalid.", 503)

    def read(filename):
        path = (folder / filename).resolve()
        if path.parent != folder or path.stat().st_size > 1 << 20:
            raise ValueError("invalid artifact location or size")
        return path.read_bytes()

    try:
        hashes = json.loads(read("checksums.json"))["published"]
        manifest_name, summary_name, setup_name = EXPERIMENTS[name]
        manifest_bytes, summary_bytes, setup_bytes = (read(f) for f in EXPERIMENTS[name])
        for filename, data in zip((manifest_name, summary_name, setup_name),
                                  (manifest_bytes, summary_bytes, setup_bytes)):
            if sha256(data).hexdigest() != hashes[filename]:
                raise ValueError("artifact digest differs")
        manifest = json.loads(manifest_bytes)
        summary = BenchmarkSummary.model_validate_json(summary_bytes)
        setup = json.loads(setup_bytes)
        if (manifest["version"] != 1 or summary.manifest != hashes[manifest_name] or
                setup["hash"] != summary.manifest or set(summary.methods) != set(manifest["methods"]) or
                summary.valid_trials > summary.fixed_length_trials or
                any(row.pairs > row.total or (row.pairs and (row.tps is None or row.median is None)) or
                    (row.interval and not 0 < row.interval[0] <= row.interval[1] < float("inf"))
                    for row in summary.methods.values())):
            raise ValueError("artifact identity or schema differs")
    except (OSError, KeyError, ValueError, TypeError, ValidationError):
        raise ServiceError("artifact_unavailable", "Experiment integrity or schema check failed.", 503) from None
    return dict(id=name, provenance=summary.manifest, environment=manifest["environment"],
                policy=manifest.get("identity", {}).get("policy", "historical_v1"),
                labels=manifest["methods"], units=dict(tps="tokens/s", median="ratio",
                    ttft_ms="ms", peak_allocated_mib="MiB"), **summary.model_dump())


class BodyLimit:
    def __init__(self, app, limit):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        buffer = bytearray()
        deadline = perf_counter() + 10
        while True:
            try:
                message = await asyncio.wait_for(receive(), timeout=max(.001, deadline - perf_counter()))
            except TimeoutError:
                error = ServiceError("body_timeout", "Request body deadline expired.", 408)
                await JSONResponse(error.payload(), status_code=408)(scope, receive, send)
                return
            if message["type"] == "http.disconnect":
                return
            data = message.get("body", b"")
            if len(buffer) + len(data) > self.limit:
                error = ServiceError("body_limit", "Request body is too large.", 413)
                await JSONResponse(error.payload(), status_code=413)(scope, receive, send)
                return
            buffer.extend(data)
            if not message.get("more_body"):
                break
        returned = False

        async def replay():
            nonlocal returned
            if returned:
                return await receive()
            returned = True
            return {"type": "http.request", "body": bytes(buffer), "more_body": False}

        await self.app(scope, replay, send)


async def events(service, job, request, streaming):
    sequence = 0
    try:
        yield "started", {"request_id": job.id, "sequence": sequence}
        while True:
            if not streaming and await request.is_disconnected():
                return
            if not job.cancelled.is_set():
                try:
                    kind, payload = job.events.get_nowait()
                except Empty:
                    pass
                else:
                    sequence += 1
                    yield kind, dict(payload, request_id=job.id, sequence=sequence)
                    continue
            if job.future.done():
                try:
                    kind, payload = job.future.result()
                except CancelledError:
                    kind, payload = "cancelled", {}
                if kind == "completed":
                    sequence += 1
                    yield "metrics", dict(payload["metrics"], request_id=job.id, sequence=sequence)
                yield kind, dict(payload, request_id=job.id, sequence=sequence + 1)
                return
            if job.started is None and perf_counter() - job.submitted > service.limits.queue_seconds:
                service.cancel(job.id)
                yield "error", dict(ServiceError("queue_timeout", "Admission wait expired.", 503).payload(),
                                    request_id=job.id, sequence=sequence + 1)
                return
            await asyncio.sleep(.01 if streaming else .005)
    finally:
        service.cancel(job.id)


def create_app(manager, artifact_root=Path("experiments")):
    service = InferenceService(manager)

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            await asyncio.to_thread(service.shutdown)

    app = FastAPI(title="SpecForge Local Inference", lifespan=lifespan)
    app.state.service = service
    app.add_middleware(BodyLimit, limit=manager.limits.body)
    prefix = "/api/v1"

    @app.exception_handler(ServiceError)
    async def service_error(request, error):
        return JSONResponse(error.payload(), status_code=error.status)

    @app.exception_handler(RequestValidationError)
    async def request_error(request, error):
        code = "unsupported_mode" if any(e["loc"][-1] == "mode" for e in error.errors()) else "invalid_settings"
        return JSONResponse(ServiceError(code, "Request settings are invalid.", 422).payload(), status_code=422)

    @app.get(prefix + "/health/live")
    async def live():
        return {"status": "live"}

    @app.get(prefix + "/health/ready")
    async def ready():
        if service.closed:
            raise ServiceError("model_unavailable", "Service is shutting down.", 503)
        return {"status": "ready", "target_resident": manager.target is not None, "loading": "on_demand",
                "limits": {"prompt_tokens": service.limits.prompt, "output_tokens": service.limits.output,
                           "context_tokens": service.limits.context, "queued_requests": service.limits.queue}}

    @app.get(prefix + "/models")
    async def models():
        return {"models": [PINS["target"][0]], "indexes": ["local"] if manager.index_path else []}

    @app.get(prefix + "/runtime")
    async def runtime():
        return manager.runtime()

    @app.get(prefix + "/metrics")
    async def metrics():
        return service.metrics()

    @app.get(prefix + "/benchmarks")
    async def benchmarks():
        return {"experiments": list(EXPERIMENTS)}

    @app.get(prefix + "/benchmarks/{experiment_id}")
    def experiment(experiment_id: str):
        return benchmark(Path(artifact_root), experiment_id)

    def admit(payload):
        if payload.model != PINS["target"][0]:
            raise ServiceError("unsupported_model", "Select an installed model alias.", 404)
        if payload.index is not None and (payload.index != "local" or not manager.index_path):
            raise ServiceError("missing_index", "Select the configured retrieval index.", 404)
        if payload.max_new_tokens > service.limits.output:
            raise ServiceError("invalid_settings", "Output exceeds the server token budget.", 422)
        if payload.input_ids is not None and (len(payload.input_ids) > service.limits.prompt or
                len(payload.input_ids) + payload.max_new_tokens > service.limits.context):
            raise ServiceError("context_limit", "Input and output exceed the context budget.", 422)
        return service.submit(payload)

    @app.post(prefix + "/generate", response_model=GenerationResponse)
    async def generate(payload: GenerationRequest, request: Request):
        async with aclosing(events(service, admit(payload), request, False)) as source:
            async for kind, value in source:
                if kind == "completed":
                    return GenerationResponse.model_validate(value)
                if kind == "error":
                    return JSONResponse(value, status_code=value["status"])
                if kind == "cancelled":
                    raise ServiceError("request_cancelled", "Request was cancelled.", 409)
        raise ServiceError("request_cancelled", "Client disconnected.", 409)

    @app.post(prefix + "/generate/stream")
    async def generate_stream(payload: GenerationRequest, request: Request):
        job = admit(payload)

        async def stream():
            async with aclosing(events(service, job, request, True)) as source:
                async for kind, value in source:
                    yield f"event: {kind}\ndata: {json.dumps(value, ensure_ascii=True, allow_nan=False)}\n\n"

        class RequestStream(StreamingResponse):
            async def __call__(self, scope, receive, send):
                try:
                    await super().__call__(scope, receive, send)
                finally:
                    service.cancel(job.id)

        return RequestStream(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Request-ID": job.id})

    @app.post(prefix + "/requests/{request_id}/cancel")
    async def cancel(request_id: str):
        if not service.cancel(request_id):
            raise ServiceError("unknown_request", "Request is no longer active.", 404)
        return {"request_id": request_id, "cancellation_requested": True}

    return app


def main():
    import uvicorn

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-root", type=Path, default=Path("models/tokenizers"))
    p.add_argument("--index", type=Path)
    p.add_argument("--index-sha256")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--queue", type=int, default=2)
    p.add_argument("--reserve-mib", type=int, default=256)
    args = p.parse_args()
    if bool(args.index) != bool(args.index_sha256):
        p.error("--index requires --index-sha256 and vice versa")
    import logging
    import torch

    logging.basicConfig(level=logging.INFO)
    torch.set_num_threads(4)
    manager = ModelManager(args.model_root, args.device, "float16" if args.device == "cuda" else "bfloat16",
                           index=args.index, index_sha=args.index_sha256,
                           limits=Limits(queue=args.queue, reserve=args.reserve_mib << 20))
    uvicorn.run(create_app(manager), host="127.0.0.1", port=args.port, workers=1,
                limit_concurrency=32, timeout_graceful_shutdown=5)


if __name__ == "__main__":
    main()
