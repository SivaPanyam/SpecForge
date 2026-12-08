"""Batch-one autoregressive decoding with a full-prefix forward for each token."""

from dataclasses import dataclass
from time import perf_counter
from typing import Iterator, Literal

from tokenizers.decoders import ByteLevel, DecodeStream
import torch

from .model import ModelAdapter, ModelMetadata
from .sampling import SamplingConfig, probabilities, random_generator, select_token

Termination = Literal["eos", "max_new_tokens", "context_window"]


@dataclass(frozen=True)
class GenerationConfig(SamplingConfig):
    max_new_tokens: int = 32
    eos_token_ids: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a nonnegative integer")
        if self.eos_token_ids is not None and any(type(i) is not int or i < 0 for i in self.eos_token_ids):
            raise ValueError("EOS IDs must be nonnegative integers")


@dataclass(frozen=True)
class GenerationResult:
    prompt: str
    input_token_ids: tuple[int, ...]
    generated_token_ids: tuple[int, ...]
    text: str
    termination: Termination
    model: ModelMetadata
    duration_seconds: float

    @property
    def input_token_count(self) -> int:
        return len(self.input_token_ids)

    @property
    def generated_token_count(self) -> int:
        return len(self.generated_token_ids)


@dataclass(frozen=True)
class StreamEvent:
    token_id: int | None = None
    position: int | None = None
    text_delta: str = ""
    final: GenerationResult | None = None


class AutoregressiveEngine:
    def __init__(self, model: ModelAdapter):
        self.model = model

    def stream(self, prompt: str, config: GenerationConfig = GenerationConfig(),
               *, chat_template: bool = False) -> Iterator[StreamEvent]:
        start = perf_counter()
        adapter = self.model
        input_ids = adapter.encode(prompt, chat_template=chat_template)
        meta = adapter.metadata
        if len(input_ids) > meta.context_window:
            raise ValueError(f"prompt exceeds the model context window ({meta.context_window} tokens)")
        eos = meta.eos_token_ids if config.eos_token_ids is None else config.eos_token_ids
        if any(not 0 <= token < meta.vocabulary_size for token in (*input_ids, *eos)):
            raise ValueError("input or EOS token ID is outside the model vocabulary")
        if config.top_k is not None and config.top_k > meta.vocabulary_size:
            raise ValueError("top_k exceeds the model vocabulary")

        limit = min(config.max_new_tokens, meta.context_window - len(input_ids))
        termination: Termination = "context_window" if limit < config.max_new_tokens else "max_new_tokens"
        generator = random_generator(adapter.device, config.seed) if config.stochastic else None
        backend = getattr(adapter.tokenizer, "backend_tokenizer", None)
        decoder = DecodeStream(skip_special_tokens=True) if isinstance(getattr(backend, "decoder", None), ByteLevel) else None
        emitted: list[str] = []
        generated: list[int] = []
        with torch.inference_mode():
            ids = torch.empty((1, len(input_ids) + limit), dtype=torch.long, device=adapter.device)
            ids[0, :len(input_ids)] = torch.tensor(input_ids, device=adapter.device)
            mask = torch.ones_like(ids)
        for position in range(limit):
            end = len(input_ids) + position
            # Exit inference mode before yielding back to the caller.
            with torch.inference_mode():
                logits = adapter.next_logits(ids[:, :end], mask[:, :end])
                token = select_token(probabilities(logits, config), config, generator)
                ids[0, end:end + 1] = token
                token_id = int(token.item())
            generated.append(token_id)
            if token_id in eos:
                termination = "eos"
            delta = (decoder.step(backend, token_id) or "") if decoder is not None else ""
            emitted.append(delta)
            yield StreamEvent(token_id, position, delta)
            if termination == "eos":
                break

        text = adapter.decode(generated)
        prefix = "".join(emitted)
        if not text.startswith(prefix):
            raise RuntimeError("incremental tokenizer output did not match final decoded text")
        yield StreamEvent(
            text_delta=text[len(prefix):],
            final=GenerationResult(prompt, input_ids, tuple(generated), text, termination, meta, perf_counter() - start),
        )

    def generate(self, prompt: str, config: GenerationConfig = GenerationConfig(),
                 *, chat_template: bool = False) -> GenerationResult:
        for event in self.stream(prompt, config, chat_template=chat_template):
            if event.final is not None:
                return event.final
        raise RuntimeError("generation ended without a final event")
