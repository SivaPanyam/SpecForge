"""Independent neural proposals over a shared token-ID vocabulary."""

from dataclasses import dataclass
import json
from typing import Sequence

import torch
from torch import Tensor

from .generation import AutoregressiveEngine, GenerationConfig, GenerationResult
from .model import ModelAdapter
from .sampling import SamplingConfig


@dataclass(frozen=True)
class SamplingVocabulary:
    size: int
    token_ids: frozenset[int]
    excluded_ids: tuple[int, ...]

    @classmethod
    def from_model(cls, adapter: ModelAdapter, disallowed_ids: Sequence[int] = ()) -> "SamplingVocabulary":
        width = adapter.metadata.vocabulary_size
        ids = frozenset(adapter.vocabulary().values())
        if not ids or min(ids) < 0 or max(ids) >= width or len(ids) != len(adapter.tokenizer):
            raise ValueError("tokenizer IDs do not fit the model output vocabulary")
        excluded = set(range(width)) - ids
        if any(type(token) is not int or token not in ids for token in disallowed_ids):
            raise ValueError("disallowed IDs must belong to the tokenizer vocabulary")
        excluded.update(disallowed_ids)
        pad = adapter.tokenizer.pad_token_id
        # Some causal checkpoints alias padding to EOS or BOS.
        if pad is not None and pad not in (*adapter.metadata.eos_token_ids, adapter.metadata.bos_token_id):
            excluded.add(pad)
        if len(excluded) == width:
            raise ValueError("sampling vocabulary cannot exclude every token")
        return cls(width, ids, tuple(sorted(excluded)))

    def mask(self, device: torch.device) -> Tensor | None:
        if not self.excluded_ids:
            return None
        mask = torch.zeros(self.size, device=device, dtype=torch.bool)
        mask[list(self.excluded_ids)] = True
        return mask


def validate_compatibility(target: ModelAdapter, draft: ModelAdapter,
                           disallowed_ids: Sequence[int] = ()) -> SamplingVocabulary:
    """Check independently loaded checkpoints, including actual forward output width."""
    if target.model is draft.model:
        raise ValueError("target and draft must be separate model instances")
    if target.device != draft.device or target.model.dtype != draft.model.dtype:
        raise ValueError("target and draft require the same device and dtype for a matched pair")

    def tokenizer_signature(adapter: ModelAdapter) -> tuple:
        tokenizer = adapter.tokenizer
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is None:
            raise ValueError("pair validation requires an inspectable fast tokenizer")
        data = json.loads(backend.to_str())
        return (tokenizer.get_vocab(), tokenizer.special_tokens_map, tokenizer.bos_token_id,
                tokenizer.eos_token_id, tokenizer.pad_token_id,
                tuple(data.get(key) for key in
                      ("normalizer", "pre_tokenizer", "post_processor", "decoder", "model", "added_tokens")))

    def model_specials(adapter: ModelAdapter) -> tuple:
        config = adapter.model.config
        return (getattr(config, "bos_token_id", None), getattr(config, "eos_token_id", None),
                getattr(config, "pad_token_id", None), adapter.metadata.eos_token_ids)

    if tokenizer_signature(target) != tokenizer_signature(draft):
        raise ValueError("target and draft tokenizer mapping, normalization or special tokens differ")
    if model_specials(target) != model_specials(draft):
        raise ValueError("target and draft model special-token policies differ")
    shared = SamplingVocabulary.from_model(target, disallowed_ids)
    if shared != SamplingVocabulary.from_model(draft, disallowed_ids):
        raise ValueError("target and draft declared output vocabularies differ")

    with torch.inference_mode():
        for adapter in (target, draft):
            ids = torch.tensor([[min(shared.token_ids)]], dtype=torch.long, device=adapter.device)
            logits = adapter.next_logits(ids, torch.ones_like(ids))
            if logits.shape != (shared.size,):
                raise ValueError(f"{adapter.metadata.identifier} actual output vocabulary does not match {shared.size}")
    return shared


@dataclass(frozen=True)
class DraftProposal:
    requested_length: int
    sampling: SamplingConfig
    generation: GenerationResult
    distributions: tuple[Tensor, ...]
    selected_probabilities: Tensor
    eos_token_ids: tuple[int, ...]

    @property
    def token_ids(self) -> tuple[int, ...]:
        return self.generation.generated_token_ids

    @property
    def effective_length(self) -> int:
        return self.generation.generated_token_count

    @property
    def committed_prefix_length(self) -> int:
        return self.generation.input_token_count

    def summary(self) -> dict:
        """Compact serializable metrics. Full device distributions remain in this object."""
        from dataclasses import asdict

        result = self.generation
        position = result.final_cache_position
        return {
            "model": asdict(result.model), "requested_length": self.requested_length,
            "committed_prefix_length": self.committed_prefix_length,
            "effective_length": self.effective_length, "token_ids": self.token_ids, "text": result.text,
            "selected_probabilities": self.selected_probabilities.tolist(), "sampling": asdict(self.sampling),
            "stop_reason": result.termination, "eos_token_ids": self.eos_token_ids,
            "cache_position": asdict(position) if position else None,
            "pending_tokens": position.pending if position else None, "kv_payload_bytes": result.cache_payload_bytes,
            "forward_count": result.forward_pass_count,
            "tokens_processed": sum(step.input_positions for step in result.forwards),
            "prefill_seconds": result.prefill_seconds, "decode_seconds": result.decode_seconds,
            "latency_seconds": result.duration_seconds,
        }


class DraftGenerator:
    def __init__(self, draft: ModelAdapter, vocabulary: SamplingVocabulary | None = None,
                 *, reserve_bytes: int = 64 << 20):
        if type(reserve_bytes) is not int or reserve_bytes < 0:
            raise ValueError("memory reserve must be a nonnegative byte count")
        self._engine = AutoregressiveEngine(draft)
        self.vocabulary = vocabulary or SamplingVocabulary.from_model(draft)
        expected = SamplingVocabulary.from_model(draft, [
            token for token in self.vocabulary.excluded_ids if token in self.vocabulary.token_ids
        ])
        if self.vocabulary != expected:
            raise ValueError("sampling vocabulary does not match the draft model")
        self.reserve_bytes = reserve_bytes

    def propose(self, committed_prefix: Sequence[int], draft_length: int,
                sampling: SamplingConfig = SamplingConfig(), *,
                eos_token_ids: tuple[int, ...] | None = None, profile: bool = False) -> DraftProposal:
        prefix = tuple(committed_prefix)
        if any(type(token) is not int or token not in self.vocabulary.token_ids for token in prefix):
            raise ValueError("committed prefix includes an unmapped token")
        eos = self._engine.model.metadata.eos_token_ids if eos_token_ids is None else eos_token_ids
        if any(type(token) is not int or token not in self.vocabulary.token_ids for token in eos):
            raise ValueError("EOS policy includes an unmapped token")
        config = GenerationConfig(
            do_sample=sampling.do_sample, temperature=sampling.temperature, top_k=sampling.top_k,
            top_p=sampling.top_p, seed=sampling.seed, max_new_tokens=draft_length, eos_token_ids=eos,
            cache_mode="cached", profile=profile,
        )
        laws: list[Tensor] = []
        selected: list[Tensor] = []

        def record(law: Tensor, token: Tensor) -> None:
            laws.append(law)
            selected.append(law.gather(0, token))

        start = self._engine._start(config)
        device = self._engine.model.device
        mask = self.vocabulary.mask(device)
        stream = self._engine._stream(
            "", prefix, config, start, excluded_mask=mask, record_proposal=record,
            reserve_bytes=self.reserve_bytes,
        )
        generation = self._engine._collect(stream)
        chosen = torch.cat(selected) if selected else torch.empty(0, device=device)
        return DraftProposal(draft_length, sampling, generation, tuple(laws), chosen, eos)
