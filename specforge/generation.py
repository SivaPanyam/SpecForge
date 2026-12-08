"""Batch-one autoregressive decoding over a full prefix or a request-local cache."""

from contextlib import nullcontext
from dataclasses import dataclass
from time import perf_counter
from typing import Callable, Iterator, Literal, Sequence

from tokenizers.decoders import ByteLevel, DecodeStream
import torch

from .kv_cache import CachePosition, RequestCache, kv_bytes, require_headroom
from .model import ModelAdapter, ModelMetadata
from .sampling import SamplingConfig, probabilities, random_generator, select_token

Termination = Literal["eos", "max_new_tokens", "context_window"]
CacheMode = Literal["uncached", "cached", "speculative", "retrieval", "adaptive"]


@dataclass(frozen=True)
class GenerationConfig(SamplingConfig):
    max_new_tokens: int = 32
    eos_token_ids: tuple[int, ...] | None = None
    cache_mode: CacheMode = "uncached"
    profile: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")
        if self.eos_token_ids is not None and any(type(i) is not int or i < 0 for i in self.eos_token_ids):
            raise ValueError("EOS IDs must be nonnegative integers")
        if self.cache_mode not in ("uncached", "cached", "speculative", "retrieval", "adaptive"):
            raise ValueError("cache_mode must be uncached, cached, speculative, retrieval, or adaptive")


@dataclass(frozen=True)
class ForwardStep:
    input_positions: int
    seconds: float | None
    cache_resident: int | None


@dataclass(frozen=True)
class GenerationResult:
    prompt: str
    input_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    text: str
    termination: Termination
    model: ModelMetadata
    duration_seconds: float
    cache_mode: CacheMode = "uncached"
    forwards: tuple[ForwardStep, ...] = ()
    final_cache_position: CachePosition | None = None
    first_token_seconds: float | None = None
    cache_payload_bytes: int | None = None

    @property
    def input_token_count(self) -> int:
        return len(self.input_token_ids)

    @property
    def generated_token_count(self) -> int:
        return len(self.generated_token_ids)

    @property
    def forward_pass_count(self) -> int:
        return len(self.forwards)

    @property
    def prefill_seconds(self) -> float | None:
        return self.forwards[0].seconds if self.forwards else None

    @property
    def decode_seconds(self) -> float | None:
        if self.prefill_seconds is None or len(self.forwards) < 2:
            return None
        return sum(step.seconds for step in self.forwards[1:] if step.seconds is not None)


@dataclass(frozen=True)
class StreamEvent:
    token_id: int | None = None
    position: int | None = None
    text_delta: str = ""
    final: GenerationResult | None = None
    cache_position: CachePosition | None = None


class AutoregressiveEngine:
    def __init__(self, model: ModelAdapter):
        self.model = model

    def stream(self, prompt: str, config: GenerationConfig = GenerationConfig(),
               *, chat_template: bool = False) -> Iterator[StreamEvent]:
        start = self._start(config)
        input_ids = self.model.encode(prompt, chat_template=chat_template)
        yield from self._stream(prompt, input_ids, config, start)

    def stream_ids(self, input_ids: Sequence[int],
                   config: GenerationConfig = GenerationConfig()) -> Iterator[StreamEvent]:
        """Run an exact token-ID workload, with no tokenization or special-token insertion."""
        start = self._start(config)
        yield from self._stream("", tuple(input_ids), config, start)

    def _start(self, config: GenerationConfig) -> float:
        if config.profile and self.model.device.type == "cuda":
            torch.cuda.synchronize(self.model.device)
        return perf_counter()

    def _stream(self, prompt: str, input_ids: tuple[int, ...],
                config: GenerationConfig, start: float, *,
                excluded_mask: torch.Tensor | None = None,
                record_proposal: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
                reserve_bytes: int = 64 << 20) -> Iterator[StreamEvent]:
        if config.cache_mode in ("speculative", "retrieval", "adaptive"):
            raise ValueError("this cache mode requires its corresponding generation engine")
        adapter = self.model
        meta = adapter.metadata
        prompt_length = len(input_ids)
        if not input_ids:
            raise ValueError("prompt must contain at least one token")
        if prompt_length > meta.context_window:
            raise ValueError(f"prompt exceeds the model context window ({meta.context_window} tokens)")
        eos = meta.eos_token_ids if config.eos_token_ids is None else config.eos_token_ids
        if any(type(token) is not int or not 0 <= token < meta.vocabulary_size for token in (*input_ids, *eos)):
            raise ValueError("input or EOS token ID is outside the model vocabulary")
        if config.top_k is not None and config.top_k > meta.vocabulary_size:
            raise ValueError("top_k exceeds the model vocabulary")

        limit = min(config.max_new_tokens, meta.context_window - prompt_length)
        termination: Termination = "context_window" if limit < config.max_new_tokens else "max_new_tokens"
        generator = random_generator(adapter.device, config.seed) if config.stochastic else None
        backend = getattr(adapter.tokenizer, "backend_tokenizer", None)
        decoder = DecodeStream(skip_special_tokens=True) if isinstance(getattr(backend, "decoder", None), ByteLevel) else None
        emitted: list[str] = []
        generated: list[int] = []
        forwards: list[ForwardStep] = []
        first_token_seconds = None
        cached = config.cache_mode == "cached" and limit > 0
        if cached:
            # Allow for dynamic concatenation, prompt logits and unmodeled temporary buffers.
            logits_bytes = prompt_length * meta.vocabulary_size * adapter.model.dtype.itemsize
            probability_bytes = limit * meta.vocabulary_size * 8 if record_proposal is not None else 0
            require_headroom(adapter.model, 2 * kv_bytes(adapter.model, prompt_length + limit)
                             + logits_bytes + probability_bytes, reserve_bytes)
        cache_context = RequestCache(adapter.model, meta.context_window, prompt_length) if cached else nullcontext()
        final_position = None
        payload_bytes = None
        with cache_context as cache:
            with torch.inference_mode():
                ids = torch.empty((1, prompt_length + limit), dtype=torch.long, device=adapter.device)
                ids[0, :prompt_length] = torch.tensor(input_ids, device=adapter.device)
                mask = torch.ones_like(ids)
            for position in range(limit):
                end = prompt_length + position
                offset = 0 if cache is None else cache.position.next_position
                # Exit inference mode before yielding to the caller.
                with torch.inference_mode():
                    before = perf_counter() if config.profile else None
                    if cache is None:
                        logits = adapter.next_logits(ids[:, :end], mask[:, :end])
                        resident = None
                    else:
                        logits = cache.forward(ids[:, offset:end], mask[:, :end])
                        resident = cache.position.resident
                    if config.profile and adapter.device.type == "cuda":
                        torch.cuda.synchronize(adapter.device)
                    elapsed = None if before is None else perf_counter() - before
                    forwards.append(ForwardStep(end - offset, elapsed, resident))
                    if record_proposal is not None and logits.shape != (meta.vocabulary_size,):
                        raise ValueError("draft logits do not match the sampling vocabulary")
                    if excluded_mask is not None:
                        logits = logits.masked_fill(excluded_mask, float("-inf"))
                    law = probabilities(logits, config)
                    token = select_token(law, config, generator)
                    if record_proposal is not None:
                        record_proposal(law, token)
                    del law
                    del logits
                    ids[0, end:end + 1] = token
                    token_id = int(token.item())
                    if cache is not None:
                        cache.commit_token()
                        final_position = cache.position
                generated.append(token_id)
                if token_id in eos:
                    termination = "eos"
                delta = (decoder.step(backend, token_id) or "") if decoder is not None else ""
                emitted.append(delta)
                if position == 0:
                    first_token_seconds = perf_counter() - start
                yield StreamEvent(token_id, position, delta, cache_position=final_position)
                if termination == "eos":
                    break

            if config.profile and cache is not None:
                payload_bytes = cache.payload_bytes()

        text = adapter.decode(generated)
        prefix = "".join(emitted)
        if not text.startswith(prefix):
            raise RuntimeError("incremental tokenizer output did not match final decoded text")
        yield StreamEvent(
            text_delta=text[len(prefix):],
            final=GenerationResult(prompt, input_ids, tuple(generated), text, termination, meta,
                                   perf_counter() - start, config.cache_mode, tuple(forwards),
                                   final_position, first_token_seconds, payload_bytes),
            cache_position=final_position,
        )

    def generate(self, prompt: str, config: GenerationConfig = GenerationConfig(),
                 *, chat_template: bool = False) -> GenerationResult:
        return self._collect(self.stream(prompt, config, chat_template=chat_template))

    def generate_ids(self, input_ids: Sequence[int],
                     config: GenerationConfig = GenerationConfig()) -> GenerationResult:
        return self._collect(self.stream_ids(input_ids, config))

    @staticmethod
    def _collect(events: Iterator[StreamEvent]) -> GenerationResult:
        for event in events:
            if event.final is not None:
                return event.final
        raise RuntimeError("generation ended without a final event")
