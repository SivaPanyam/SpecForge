"""Exact fixed-length neural speculation over independent request caches."""

from dataclasses import dataclass
from time import perf_counter
from typing import Callable, Iterator, Sequence

import torch
from tokenizers.decoders import ByteLevel, DecodeStream
from torch import Tensor

from .drafting import validate_compatibility
from .generation import AutoregressiveEngine, GenerationConfig, GenerationResult, StreamEvent, Termination
from .kv_cache import CachePosition, RequestCache, kv_bytes, require_headroom
from .model import ModelAdapter
from .sampling import SamplingConfig, probabilities, random_generator, select_token

DRAFT_LENGTHS = (1, 2, 4, 8)


def normalized_law(values: Tensor) -> Tensor:
    """Validate a categorical law and remove floating-point summation error."""
    if values.ndim != 1 or values.numel() == 0 or not values.is_floating_point():
        raise ValueError("expected a floating-point categorical vector")
    values = values.double()
    if not torch.all(torch.isfinite(values) & (values >= 0)).item():
        raise ValueError("categorical law contains non-finite or negative values")
    total = values.sum()
    if abs(total.item() - 1) > 1e-6:
        raise ValueError("categorical law is not normalized")
    return values / total


def residual_law(target: Tensor, draft: Tensor) -> Tensor:
    if target.shape != draft.shape or target.device != draft.device:
        raise ValueError("target and draft laws must share a vocabulary and device")
    residual = (target - draft).clamp_min(0)
    mass = residual.sum()
    if not torch.isfinite(mass).item() or mass.item() <= 0:
        raise RuntimeError("a rejection requires strictly positive residual mass")
    return residual / mass


@dataclass(frozen=True)
class VerificationResult:
    accepted_ids: tuple[int, ...]
    rejected_at: int | None
    correction: int | None
    bonus: int | None
    committed_ids: tuple[int, ...]
    stop_reason: Termination | None


class SpeculativeVerifier:
    def verify(self, tokens: Sequence[int], laws: Sequence[Tensor] | None, target_law: Callable[[int], Tensor],
               sampling: SamplingConfig, rng: torch.Generator | None, remaining: int,
               eos: tuple[int, ...] = ()) -> VerificationResult:
        if (laws is not None and len(tokens) != len(laws)) or not 0 <= len(tokens) <= remaining:
            raise ValueError("proposal size does not match its laws or the remaining budget")
        if sampling.stochastic and rng is None:
            raise ValueError("stochastic verification requires a target RNG")
        if sampling.stochastic and tokens and laws is None:
            raise ValueError("stochastic proposals require conditional draft laws")
        accepted: list[int] = []

        def finish(extra: int | None = None, *, rejected: int | None = None) -> VerificationResult:
            committed = tuple(accepted) + (() if extra is None else (extra,))
            reason: Termination | None = None
            if committed and committed[-1] in eos:
                reason = "eos"
            elif len(committed) == remaining:
                reason = "max_new_tokens"
            return VerificationResult(tuple(accepted), rejected, extra if rejected is not None else None,
                                      extra if rejected is None else None, committed, reason)

        if remaining == 0:
            return finish()
        for index, token in enumerate(tokens):
            draft = laws[index] if laws is not None else None
            target = target_law(index)
            if (type(token) is not int or not 0 <= token < target.numel() or
                    (draft is not None and (draft.shape != target.shape or draft.device != target.device))):
                raise ValueError("proposal token and laws must match the target vocabulary")
            if sampling.stochastic:
                p, q = normalized_law(target), normalized_law(draft)
                if q[token].item() <= 0:
                    raise ValueError("a sampled draft token has zero proposal probability")
                # Cross multiplication avoids both division by a tiny q and an epsilon floor.
                uniform = torch.rand((), dtype=torch.float64, device=p.device, generator=rng)
                matches = bool((uniform * q[token] < p[token]).item())
                if not matches:
                    correction = select_token(residual_law(p, q), sampling, rng)
            else:
                if draft is not None and draft[token].item() != 1:
                    raise ValueError("greedy draft proposals require a point mass at the chosen token")
                correction = select_token(target, sampling, rng)
                matches = correction.item() == token
            if not matches:
                return finish(int(correction.item()), rejected=index)
            accepted.append(token)
            if token in eos or len(accepted) == remaining:
                return finish()
        bonus_law = target_law(len(tokens))
        if sampling.stochastic:
            bonus_law = normalized_law(bonus_law)
        return finish(int(select_token(bonus_law, sampling, rng).item()))


@dataclass(frozen=True)
class SpeculativeRound:
    proposed: int
    accepted: int
    committed: int
    rejected_at: int | None
    correction: int | None
    bonus: int | None
    target_cache: CachePosition
    draft_cache: CachePosition
    target_positions: int
    draft_positions: tuple[int, ...]
    target_seconds: float
    draft_seconds: float
    decision_seconds: float
    synchronization_seconds: float


@dataclass(frozen=True)
class SpeculativeResult(GenerationResult):
    rounds: tuple[SpeculativeRound, ...] = ()
    draft_prefill_seconds: float | None = None


class GenerationCancelled(RuntimeError):
    """Raised at a safe boundary when the request's cancellation signal is set."""


class SpeculativeEngine:
    def __init__(self, target: ModelAdapter, draft: ModelAdapter, *, draft_length: int = 4,
                 reserve_bytes: int = 256 << 20, disallowed_ids: Sequence[int] = ()):
        if type(draft_length) is not int or draft_length not in DRAFT_LENGTHS:
            raise ValueError(f"draft length must be one of {DRAFT_LENGTHS}")
        if type(reserve_bytes) is not int or reserve_bytes < 0:
            raise ValueError("reserve must be a nonnegative byte count")
        self.vocabulary = validate_compatibility(target, draft, disallowed_ids)
        self.target, self.draft = target, draft
        self.draft_length, self.reserve_bytes = draft_length, reserve_bytes
        self.verifier = SpeculativeVerifier()

    def _sync(self, config: GenerationConfig) -> None:
        if config.profile and self.target.device.type == "cuda":
            torch.cuda.synchronize(self.target.device)

    def stream(self, prompt: str, config: GenerationConfig = GenerationConfig(),
               *, chat_template: bool = False, cancelled: Callable[[], bool] | None = None) -> Iterator[StreamEvent]:
        self._sync(config)
        start = perf_counter()
        prefix = self.target.encode(prompt, chat_template=chat_template)
        yield from self._stream(prefix, prompt, config, start, cancelled)

    def stream_ids(self, prefix: Sequence[int], config: GenerationConfig = GenerationConfig(),
                   *, cancelled: Callable[[], bool] | None = None) -> Iterator[StreamEvent]:
        self._sync(config)
        yield from self._stream(tuple(prefix), "", config, perf_counter(), cancelled)

    def generate(self, prompt: str, config: GenerationConfig = GenerationConfig(),
                 *, chat_template: bool = False) -> SpeculativeResult:
        return AutoregressiveEngine._collect(self.stream(prompt, config, chat_template=chat_template))

    def generate_ids(self, prefix: Sequence[int], config: GenerationConfig = GenerationConfig()) -> SpeculativeResult:
        return AutoregressiveEngine._collect(self.stream_ids(prefix, config))

    def _stream(self, prefix: tuple[int, ...], prompt: str, config: GenerationConfig,
                start: float, cancelled: Callable[[], bool] | None) -> Iterator[StreamEvent]:
        from contextlib import ExitStack
        from .generation import ForwardStep

        meta, device = self.target.metadata, self.target.device
        context = min(meta.context_window, self.draft.metadata.context_window)
        eos = meta.eos_token_ids if config.eos_token_ids is None else config.eos_token_ids
        if not prefix or any(type(i) is not int or i not in self.vocabulary.token_ids for i in (*prefix, *eos)):
            raise ValueError("prompt and EOS IDs must belong to the shared vocabulary and prompt must be nonempty")
        if len(prefix) > context:
            raise ValueError(f"prompt exceeds the shared context window ({context} tokens)")
        if config.top_k is not None and config.top_k > self.vocabulary.size:
            raise ValueError("top_k exceeds the model vocabulary")
        limit = min(config.max_new_tokens, context - len(prefix))
        reason: Termination = "context_window" if limit < config.max_new_tokens else "max_new_tokens"
        generated: list[int] = []
        rounds: list[SpeculativeRound] = []
        forwards: list[ForwardStep] = []
        deltas: list[str] = []
        first_seconds = draft_prefill = payload = final_position = None
        backend = getattr(self.target.tokenizer, "backend_tokenizer", None)
        decoder = DecodeStream(skip_special_tokens=True) if isinstance(getattr(backend, "decoder", None), ByteLevel) else None
        def check_cancel() -> None:
            if cancelled is not None and cancelled():
                raise GenerationCancelled("speculative generation cancelled")

        check_cancel()
        if limit:
            max_size = len(prefix) + limit
            working = 2 * (kv_bytes(self.target.model, max_size) + kv_bytes(self.draft.model, max_size))
            working += (max(len(prefix), self.draft_length + 1) * meta.vocabulary_size * self.target.model.dtype.itemsize
                        + self.draft_length * meta.vocabulary_size * 8)
            require_headroom(self.target.model, working, self.reserve_bytes)
            mask = self.vocabulary.mask(device)
            target_rng = random_generator(device, config.seed) if config.stochastic else None
            seed = None if config.seed is None else config.seed ^ 0x9E3779B97F4A7C15
            draft_rng = random_generator(device, seed) if config.stochastic else None

            def law(logits: Tensor) -> Tensor:
                if logits.shape != (self.vocabulary.size,):
                    raise ValueError("model logits do not match the shared vocabulary")
                return probabilities(logits if mask is None else logits.masked_fill(mask, float("-inf")), config)

            with ExitStack() as stack:
                target = stack.enter_context(RequestCache(self.target.model, context, len(prefix)))
                draft = stack.enter_context(RequestCache(self.draft.model, context, len(prefix)))
                with torch.inference_mode():
                    ids = torch.tensor([prefix], device=device)
                    attention = torch.ones_like(ids)
                    before = perf_counter()
                    target_next = target.forward(ids, attention).clone()
                    self._sync(config)
                    forwards.append(ForwardStep(len(prefix), perf_counter() - before, len(prefix)))
                    before = perf_counter()
                    draft_next = draft.forward(ids, attention).clone()
                    self._sync(config)
                    draft_prefill = perf_counter() - before

                while len(generated) < limit:
                    remaining = limit - len(generated)
                    length = min(self.draft_length, remaining)
                    history = (*prefix, *generated)
                    boundary = len(history)
                    with torch.inference_mode(), draft.transaction() as dt, target.transaction() as tt:
                        before = perf_counter()
                        draft_sizes: list[int] = []
                        if dt.resident < boundary:
                            draft_sizes.append(boundary - dt.resident)
                            draft_next = dt.append(history[dt.resident:])[-1]
                        candidates: list[int] = []
                        laws: list[Tensor] = []
                        for index in range(length):
                            check_cancel()
                            q = law(draft_next)
                            token = int(select_token(q, config, draft_rng).item())
                            candidates.append(token)
                            laws.append(q)
                            if index + 1 < length:
                                draft_next = dt.append((token,))[-1]
                                draft_sizes.append(1)
                        self._sync(config)
                        draft_seconds = perf_counter() - before
                        before = perf_counter()
                        pending = boundary - tt.resident
                        check_cancel()
                        block = tt.append((*history[tt.resident:], *candidates))
                        check_cancel()
                        self._sync(config)
                        target_seconds = perf_counter() - before
                        forwards.append(ForwardStep(pending + length, target_seconds, tt.resident))

                        def aligned(index: int) -> Tensor:
                            row = pending + index - 1
                            return law(target_next if row == -1 else block[row])

                        before = perf_counter()
                        verified = self.verifier.verify(candidates, laws, aligned, config, target_rng, remaining, eos)
                        self._sync(config)
                        decision_seconds = perf_counter() - before
                        before = perf_counter()
                        check_cancel()
                        accepted_end = boundary + len(verified.accepted_ids)
                        committed_end = boundary + len(verified.committed_ids)
                        tt.commit(committed_end, accepted_end)
                        dt.commit(committed_end, min(dt.resident, accepted_end))
                        final_position = target.position
                        self._sync(config)
                        sync_seconds = perf_counter() - before
                        rounds.append(SpeculativeRound(
                            length, len(verified.accepted_ids), len(verified.committed_ids),
                            verified.rejected_at, verified.correction, verified.bonus,
                            target.position, draft.position, pending + length, tuple(draft_sizes),
                            target_seconds, draft_seconds, decision_seconds, sync_seconds,
                        ))
                        del block, laws, q, draft_next
                    # A nonterminal round always ends with a pending correction or bonus.
                    draft_next = target_next = None
                    if verified.stop_reason == "eos":
                        reason = "eos"
                    for token in verified.committed_ids:
                        check_cancel()
                        delta = (decoder.step(backend, token) or "") if decoder else ""
                        generated.append(token)
                        deltas.append(delta)
                        if first_seconds is None:
                            first_seconds = perf_counter() - start
                        yield StreamEvent(token, len(generated) - 1, delta, cache_position=final_position)
                    if verified.stop_reason:
                        break
                payload = target.payload_bytes() if config.profile else None

        text = self.target.decode(generated)
        emitted = "".join(deltas)
        if not text.startswith(emitted):
            raise RuntimeError("incremental tokenizer output did not match final decoded text")
        yield StreamEvent(
            text_delta=text[len(emitted):], cache_position=final_position,
            final=SpeculativeResult(
                prompt, prefix, tuple(generated), text, reason, meta, perf_counter() - start,
                "speculative", tuple(forwards), final_position, first_seconds, payload,
                tuple(rounds), draft_prefill,
            ),
        )
