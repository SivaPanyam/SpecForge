"""Pinned model lifecycle and bounded inference worker for the local server."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict, dataclass, field
from hashlib import file_digest
import logging
import json
from pathlib import Path
from queue import Full, Queue
from threading import Event, Lock
from time import perf_counter, time
from uuid import uuid4

import psutil
import torch
import transformers

from .adaptive import AdaptiveEngine, GREEDY_POLICY_VERSION
from .controller import PolicyConfig, hardware
from .generation import AutoregressiveEngine, GenerationConfig
from .kv_cache import kv_bytes
from .model import ModelConfig, load_model
from .retrieval import RetrievalEngine
from .retrieval_index import SuffixIndex
from .speculative import GenerationCancelled, SpeculativeEngine

log = logging.getLogger(__name__)
PINS = {
    "target": ("SmolLM2-360M", "f8027fd0eaeea54caa13c31d31b9fdc459c38b49", 723674912,
               "7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f"),
    "draft": ("SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2", 269060552,
              "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"),
}


class ServiceError(Exception):
    def __init__(self, code, message, status=400):
        self.code, self.message, self.status = code, message, status
        super().__init__(message)

    def payload(self):
        return {"code": self.code, "message": self.message, "status": self.status}


@dataclass(frozen=True)
class Limits:
    prompt: int = 2048
    output: int = 128
    context: int = 2176
    queue: int = 2
    queue_seconds: float = 30
    request_seconds: float = 180
    reserve: int = 256 << 20
    index_bytes: int = 64 << 20
    body: int = 65536

    def __post_init__(self):
        if not (0 <= self.queue <= 32 and min(self.prompt, self.output, self.context, self.body,
                self.index_bytes, self.queue_seconds, self.request_seconds) > 0 and self.reserve >= 0):
            raise ValueError("invalid service limits")


class ModelManager:
    """Only the serving worker calls generation or mutates model residency."""

    def __init__(self, root, device="cpu", dtype="bfloat16", *, index=None, index_sha=None, limits=Limits()):
        self.root, self.device, self.dtype, self.limits = Path(root), torch.device(device), dtype, limits
        self.index_path, self.index_sha = index, index_sha
        self.target = self.draft = self.index = None
        self.loads = {"target": 0, "draft": 0, "index": 0}

    def _load(self, role):
        name, revision, size, sha = PINS[role]
        path = self.root / name
        try:
            if size + self.limits.reserve > min(self.available(), psutil.virtual_memory().available):
                raise ServiceError("resource_admission", "Insufficient memory to load the checkpoint.", 503)
            file = path / "model.safetensors"
            with file.open("rb") as handle:
                if file.stat().st_size != size or file_digest(handle, "sha256").hexdigest() != sha:
                    raise ValueError("checkpoint digest mismatch")
            adapter = load_model(ModelConfig(str(path), revision, str(self.device), self.dtype, offline=True))
        except ServiceError:
            raise
        except (ValueError, OSError, RuntimeError):
            log.exception("Pinned %s load failed", role)
            raise ServiceError("model_unavailable", "Configured checkpoint is unavailable.", 503) from None
        self.loads[role] += 1
        return adapter

    def available(self):
        if self.device.type == "cuda":
            return torch.cuda.mem_get_info(self.device)[0]
        return psutil.virtual_memory().available

    def runtime(self):
        target = self.target
        attention = target.model.config._attn_implementation if target else None
        gpu = torch.cuda.get_device_name(self.device) if self.device.type == "cuda" and target else None
        validated = bool(target and gpu == "NVIDIA GeForce RTX 2050" and
                         str(torch.__version__) == "2.11.0+cu128" and transformers.__version__ == "5.6.2" and
                         target.metadata.dtype == "float16" and attention == "sdpa")
        return dict(model=PINS["target"][0], revision=PINS["target"][1], device=str(self.device),
                    precision=target.metadata.dtype if target else self.dtype, gpu=gpu,
                    torch=str(torch.__version__), transformers=transformers.__version__, cuda_runtime=torch.version.cuda,
                    draft_revision=PINS["draft"][1] if self.draft else None,
                    attention=attention, policy=GREEDY_POLICY_VERSION, pinned_parity_runtime=validated,
                    resident={name: getattr(self, name) is not None for name in self.loads}, loads=dict(self.loads))

    def _index(self):
        if self.index is None:
            try:
                with Path(self.index_path).open("rb") as handle:
                    if Path(self.index_path).stat().st_size * 8 > self.limits.index_bytes:
                        raise ValueError("index exceeds configured memory")
                    if file_digest(handle, "sha256").hexdigest() != self.index_sha:
                        raise ValueError("index hash differs")
                index = SuffixIndex.load(self.index_path, memory_bytes=self.limits.index_bytes)
                index.assert_compatible(self.target)
            except OSError:
                raise ServiceError("missing_index", "Configured retrieval index is unavailable.", 503) from None
            except ValueError:
                raise ServiceError("incompatible_index", "Index integrity, size, or tokenizer check failed.") from None
            self.index = index
            self.loads["index"] += 1
        return self.index

    def prepare(self, req):
        if req.model != PINS["target"][0]:
            raise ServiceError("unsupported_model", "Select an installed model alias.", 404)
        if req.max_new_tokens > self.limits.output:
            raise ServiceError("invalid_settings", "Output exceeds the server token budget.", 422)
        use_index = not (req.do_sample and req.temperature > 0) and (req.mode == "retrieval" or (req.mode == "adaptive" and req.index is not None))
        if (req.index is not None and (req.index != "local" or not self.index_path)) or (use_index and not self.index_path):
            raise ServiceError("missing_index", "Select the configured local retrieval index.", 404)
        if self.target is None:
            self.target = self._load("target")
        target = self.target
        prefix = (tuple(req.input_ids) if req.input_ids is not None else target.encode(req.prompt))
        if any(not 0 <= token < target.metadata.vocabulary_size for token in prefix):
            raise ServiceError("invalid_settings", "Input ID falls outside the target vocabulary.", 422)
        if len(prefix) > self.limits.prompt or len(prefix) + req.max_new_tokens > min(
                self.limits.context, target.metadata.context_window):
            raise ServiceError("context_limit", "Prompt and output exceed the context budget.", 422)
        end = len(prefix) + req.max_new_tokens
        logits = (end if req.mode == "uncached" else max(len(prefix), req.draft_length + 1))
        budget = 2 * kv_bytes(target.model, end) + logits * target.metadata.vocabulary_size * target.model.dtype.itemsize
        need_draft = req.mode == "speculative" or (req.mode == "adaptive" and req.neural)
        if budget + self.limits.reserve > self.available():
            raise ServiceError("resource_admission", "Insufficient memory for generation.", 503)
        if need_draft and self.draft is None:
            self.draft = self._load("draft")
        if need_draft:
            budget += 2 * kv_bytes(self.draft.model, end) + req.draft_length * target.metadata.vocabulary_size * 8
        if budget + self.limits.reserve > self.available():
            raise ServiceError("resource_admission", "Insufficient memory for generation.", 503)
        index = self._index() if use_index else None
        config = GenerationConfig(max_new_tokens=req.max_new_tokens, do_sample=req.do_sample,
                                  temperature=req.temperature, top_k=req.top_k, top_p=req.top_p,
                                  eos_token_ids=() if req.ignore_eos else None,
                                  seed=req.seed, cache_mode=req.mode, profile=True)
        fallback = None
        if req.mode == "retrieval" and config.stochastic:
            config = GenerationConfig(**{**vars(config), "cache_mode": "cached"})
            fallback = "stochastic_retrieval_cached"
        try:
            if req.mode == "speculative":
                engine = SpeculativeEngine(target, self.draft, draft_length=req.draft_length,
                                           reserve_bytes=self.limits.reserve)
            elif req.mode == "adaptive":
                engine = AdaptiveEngine(target, draft=self.draft if need_draft else None, index=index,
                                        policy=PolicyConfig(lookaheads=(req.draft_length,),
                                                            reserve_bytes=self.limits.reserve,
                                                            exploration=req.explore))
            elif index is not None and req.mode == "retrieval":
                engine = RetrievalEngine(target, index, draft_length=req.draft_length,
                                         reserve_bytes=self.limits.reserve)
            else:
                engine = AutoregressiveEngine(target)
        except ValueError:
            raise ServiceError("incompatible_tokenizer", "Model or index tokenizer is incompatible.") from None
        return engine, prefix, config, fallback


@dataclass
class Job:
    id: str = field(default_factory=lambda: uuid4().hex)
    submitted: float = field(default_factory=perf_counter)
    cancelled: Event = field(default_factory=Event)
    events: Queue = field(default_factory=lambda: Queue(maxsize=16))
    started: float | None = None
    future: object = None


class InferenceService:
    def __init__(self, manager):
        self.manager, self.limits = manager, manager.limits
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="specforge")
        self.lock, self.jobs = Lock(), {}
        self.closed = False
        self.counts = {name: 0 for name in ("admitted", "rejected", "completed", "cancelled", "error")}
        self.memory = None

    def submit(self, req):
        with self.lock:
            if self.closed or len(self.jobs) >= 1 + self.limits.queue:
                self.counts["rejected"] += 1
                raise ServiceError("server_busy", "Inference queue is full or shutting down.", 429)
            job = Job()
            self.jobs[job.id] = job
            job.future = self.worker.submit(self._work, job, req)
            self.counts["admitted"] += 1
        job.future.add_done_callback(lambda future: self._done(job, future))
        return job

    def _done(self, job, future):
        status = "cancelled" if future.cancelled() else future.result()[0]
        with self.lock:
            self.jobs.pop(job.id, None)
            self.counts[status] += 1

    def cancel(self, request_id):
        with self.lock:
            job = self.jobs.get(request_id)
        if job is None or job.future.done():
            return False
        job.cancelled.set()
        job.future.cancel()
        return True

    def metrics(self):
        with self.lock:
            active = sum(job.started is not None for job in self.jobs.values())
            return dict(active=active, queued=len(self.jobs) - active, counters=dict(self.counts), memory=self.memory)

    def shutdown(self):
        with self.lock:
            self.closed = True
            jobs = list(self.jobs.values())
        for job in reversed(jobs):
            self.cancel(job.id)
        self.worker.shutdown(wait=True, cancel_futures=True)

    def _work(self, job, req):
        with self.lock:
            job.started = perf_counter()
        deadline = job.started + self.limits.request_seconds
        queue_seconds = job.started - job.submitted

        def stopped():
            return job.cancelled.is_set() or perf_counter() >= deadline

        def check():
            if perf_counter() >= deadline and not job.cancelled.is_set():
                raise ServiceError("request_timeout", "Generation exceeded its time budget.", 504)
            if stopped():
                raise GenerationCancelled("cancelled")

        def send(event):
            while True:
                check()
                try:
                    job.events.put(event, timeout=.05)
                    return
                except Full:
                    pass

        result = None
        prefix, fallback, stats, error_code = (), None, {}, None
        status = "error"
        try:
            check()
            if queue_seconds > self.limits.queue_seconds:
                raise ServiceError("queue_timeout", "Admission wait expired.", 503)
            engine, prefix, config, fallback = self.manager.prepare(req)
            check()
            admitted = perf_counter()
            options = {} if isinstance(engine, AutoregressiveEngine) else {"cancelled": stopped}
            remainder = ""
            with closing(engine.stream_ids(prefix, config, **options)) as stream:
                while True:
                    check()
                    event = next(stream, None)
                    check()
                    if event is None:
                        break
                    if event.final is not None:
                        result = event.final
                        remainder = event.text_delta
                    elif event.token_id is not None:
                        send(("token", dict(token_id=event.token_id, text_delta=event.text_delta,
                                            position=event.position)))
            if result is None:
                raise RuntimeError("engine did not produce a terminal result")
            stats = dict(prompt_tokens=len(prefix), generated_tokens=result.generated_token_count,
                         seconds=result.duration_seconds, first_token_seconds=result.first_token_seconds,
                         queue_seconds=queue_seconds, forwards=result.forward_pass_count,
                         admission_seconds=admitted-job.started, request_seconds=perf_counter()-job.submitted,
                         tokens_per_second=(result.generated_token_count / result.duration_seconds
                                            if result.duration_seconds else None))
            rounds = list(getattr(result, "rounds", ())) or [d.observed for d in getattr(result, "decisions", ())]
            if rounds:
                stats.update(proposed=sum(r.proposed for r in rounds), accepted=sum(r.accepted for r in rounds),
                             committed=sum(r.committed for r in rounds))
            if rounds and hasattr(getattr(rounds[0], "lookup", None), "reason"):
                stats.update(retrieval_hits=sum(r.lookup.reason == "hit" for r in rounds),
                             retrieval_rounds=len(rounds), verify_seconds=sum(r.verification_seconds for r in rounds),
                             cache_sync_seconds=sum(r.rollback_seconds for r in rounds))
            elif rounds and hasattr(rounds[0], "target_seconds"):
                stats.update(verify_seconds=sum(r.target_seconds for r in rounds),
                             cache_sync_seconds=sum(r.synchronization_seconds for r in rounds))
            if hasattr(result, "decisions"):
                stats.update(switches=result.switches, fallbacks=result.fallbacks,
                             strategies=[list(d.executed) for d in result.decisions],
                             retrieval_hits=sum(r.hit is True for r in rounds),
                             retrieval_rounds=sum(r.hit is not None for r in rounds),
                             verify_seconds=sum(r.verify for r in rounds),
                             cache_sync_seconds=sum(r.sync for r in rounds))
            status = "completed"
            return status, dict(text=result.text, token_ids=result.generated_token_ids,
                                requested_mode=req.mode, executed_mode=result.cache_mode, fallback_reason=fallback,
                                revision=result.model.revision, device=result.model.device, precision=result.model.dtype,
                                policy=GREEDY_POLICY_VERSION, termination=result.termination, metrics=stats,
                                text_delta=remainder)
        except GenerationCancelled:
            if not job.cancelled.is_set():
                error_code = "request_timeout"
                return status, ServiceError("request_timeout", "Generation exceeded its time budget.", 504).payload()
            status = "cancelled"
            return status, {}
        except ServiceError as error:
            error_code = error.code
            return status, error.payload()
        except torch.OutOfMemoryError:
            error_code = "resource_admission"
            log.exception("Backend memory allocation failed request=%s", job.id)
            return status, ServiceError(error_code, "Insufficient memory for generation.", 503).payload()
        except ValueError:
            error_code = "invalid_settings"
            return status, ServiceError("invalid_settings", "Generation settings are incompatible.", 422).payload()
        except Exception:
            error_code = "internal_inference_error"
            log.exception("Inference failed request=%s", job.id)
            return status, ServiceError("internal_inference_error", "Inference failed.", 500).payload()
        finally:
            try:
                memory = asdict(hardware(self.manager.device))
                memory["peak_host_rss"] = getattr(psutil.Process().memory_info(), "peak_wset", None)
            except (RuntimeError, OSError, psutil.Error):
                memory = None
            with self.lock:
                self.memory = memory
            log.info("%s", json.dumps(dict(event="inference", request_id=job.id, timestamp=time(),
                                           status=status, requested_mode=req.mode,
                                           executed_mode=result.cache_mode if result else None,
                                           revision=PINS["target"][1], policy=GREEDY_POLICY_VERSION,
                                           elapsed_seconds=perf_counter()-job.submitted,
                                           prompt_tokens=len(prefix), fallback_reason=fallback,
                                           generated_tokens=stats.get("generated_tokens",0),
                                           tokens_per_second=stats.get("tokens_per_second"),
                                           error_code=error_code, resources=memory)))
