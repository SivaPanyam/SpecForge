"""Greedy retrieval proposals verified over transactional target caches."""
from dataclasses import dataclass, replace
from heapq import heappop, heappush
from time import perf_counter

import torch
from tokenizers.decoders import ByteLevel, DecodeStream

from .generation import AutoregressiveEngine, ForwardStep, GenerationConfig, GenerationResult, StreamEvent
from .kv_cache import CachePosition, RequestCache, kv_bytes, require_headroom
from .retrieval_index import Lookup
from .sampling import probabilities
from .speculative import DRAFT_LENGTHS, GenerationCancelled


def build_trie(candidates, node_budget):
    """Return retained prefix nodes. Heap expansion always retains ancestors."""
    counts = {}
    children = {}
    for candidate in candidates:
        for depth in range(1, len(candidate.tokens) + 1):
            node = candidate.tokens[:depth]
            counts[node] = counts.get(node, 0) + candidate.frequency
            children.setdefault(node[:-1], set()).add(node)
    queue = [(-counts[node], node) for node in children.get((), ())]
    queue.sort()
    retained = set()
    while queue and len(retained) < node_budget:
        _, node = heappop(queue)
        retained.add(node)
        for child in children.get(node, ()):
            heappush(queue, (-counts[child], child))
    return retained


@dataclass(frozen=True)
class RetrievalRound:
    lookup: Lookup
    proposed: int
    accepted: int
    committed: int
    cache: CachePosition
    lookup_seconds: float
    prepare_seconds: float
    verification_seconds: float
    rollback_seconds: float


@dataclass(frozen=True)
class RetrievalGeneration(GenerationResult):
    rounds: tuple[RetrievalRound, ...] = ()
    fallback_reason: str | None = None


class RetrievalEngine:
    def __init__(self, target, index, *, strategy="linear", draft_length=4, max_candidates=4,
                 min_suffix=1, timeout_ms=50., reserve_bytes=256 << 20):
        index.assert_compatible(target)
        if (strategy not in ("linear", "tree-reference") or draft_length not in DRAFT_LENGTHS
                or not 1 <= max_candidates <= 64 or not 1 <= min_suffix <= 64
                or not 0 <= timeout_ms <= 60_000 or reserve_bytes < 0):
            raise ValueError("invalid retrieval configuration")
        self.target, self.index, self.strategy = target, index, strategy
        self.draft_length, self.max_candidates = draft_length, max_candidates
        self.min_suffix, self.timeout_ms, self.reserve_bytes = min_suffix, timeout_ms, reserve_bytes

    def stream(self, prompt, config=GenerationConfig(), *, chat_template=False, cancelled=None):
        start = self._start(config)
        prefix = self.target.encode(prompt, chat_template=chat_template)
        yield from self._stream(prompt, prefix, start, config, cancelled)

    def stream_ids(self, prefix, config=GenerationConfig(), *, cancelled=None):
        yield from self._stream("", tuple(prefix), self._start(config), config, cancelled)

    def generate(self, prompt, config=GenerationConfig(), *, chat_template=False):
        return AutoregressiveEngine._collect(self.stream(prompt, config, chat_template=chat_template))

    def generate_ids(self, prefix, config=GenerationConfig()):
        return AutoregressiveEngine._collect(self.stream_ids(prefix, config))

    def _sync(self, config):
        if config.profile and self.target.device.type == "cuda":
            torch.cuda.synchronize(self.target.device)

    def _start(self, config):
        self._sync(config)
        return perf_counter()

    def _stream(self, prompt, prefix, start, config, cancelled):
        def check_cancel():
            if cancelled is not None and cancelled():
                raise GenerationCancelled("retrieval generation cancelled")

        check_cancel()
        adapter = self.target
        if config.stochastic:
            baseline = AutoregressiveEngine(adapter)
            events = baseline._stream(prompt, prefix, replace(config, cache_mode="cached"), start)
            from contextlib import closing
            with closing(events):
                for event in events:
                    check_cancel()
                    if event.final is not None:
                        event = replace(event, final=RetrievalGeneration(
                            **vars(event.final), fallback_reason="stochastic target-only sampling"
                        ))
                    yield event
            return

        meta = adapter.metadata
        eos = meta.eos_token_ids if config.eos_token_ids is None else config.eos_token_ids
        if not prefix or any(type(i) is not int or not 0 <= i < meta.vocabulary_size for i in (*prefix, *eos)):
            raise ValueError("prompt and EOS IDs must be valid and prompt must be nonempty")
        if len(prefix) > meta.context_window:
            raise ValueError("prompt exceeds the target context window")
        if config.top_k is not None and config.top_k > meta.vocabulary_size:
            raise ValueError("top_k exceeds the model vocabulary")
        limit = min(config.max_new_tokens, meta.context_window - len(prefix))
        reason = "context_window" if limit < config.max_new_tokens else "max_new_tokens"
        generated, rounds, forwards, deltas = [], [], [], []
        first = payload = position = None
        backend = adapter.tokenizer.backend_tokenizer
        decoder = DecodeStream(skip_special_tokens=True) if isinstance(backend.decoder, ByteLevel) else None

        def choose(logits):
            return int(probabilities(logits, config).argmax().item())

        if limit:
            working = 2 * kv_bytes(adapter.model, len(prefix) + limit)
            working += max(len(prefix), self.draft_length + 1) * meta.vocabulary_size * adapter.model.dtype.itemsize
            require_headroom(adapter.model, working, self.reserve_bytes)
            with RequestCache(adapter.model, meta.context_window, len(prefix)) as cache:
                with torch.inference_mode():
                    ids = torch.tensor([prefix], device=adapter.device)
                    before = perf_counter()
                    initial = cache.forward(ids, torch.ones_like(ids)).clone()
                    self._sync(config)
                    forwards.append(ForwardStep(len(prefix), perf_counter() - before, len(prefix)))

                def append(transaction, ids):
                    check_cancel()
                    before = perf_counter()
                    logits = transaction.append(ids)
                    self._sync(config)
                    forwards.append(ForwardStep(len(ids), perf_counter() - before, transaction.resident))
                    check_cancel()
                    return logits

                while len(generated) < limit:
                    check_cancel()
                    history = (*prefix, *generated)
                    boundary, remaining = len(history), limit - len(generated)
                    before = perf_counter()
                    lookup = self.index.retrieve(history, min(self.draft_length, remaining),
                                                 min_suffix=self.min_suffix, max_candidates=self.max_candidates,
                                                 timeout_ms=self.timeout_ms)
                    lookup_time = perf_counter() - before
                    before = perf_counter()
                    line = lookup.candidates[0].tokens if lookup.candidates else ()
                    nodes = build_trie(lookup.candidates, min(64, self.max_candidates * self.draft_length)
                                       ) if self.strategy == "tree-reference" else set()
                    parents = {node[:-1] for node in nodes}
                    leaves = sorted(nodes - parents)
                    preparation = perf_counter() - before
                    before = perf_counter()
                    rollback = 0.
                    pending = history[cache.position.resident:]
                    with torch.inference_mode():
                        guesses = {}
                        if leaves:
                            for leaf in leaves:
                                with cache.transaction() as trial:
                                    block = append(trial, (*pending, *leaf))
                                    for depth in range(len(leaf) + 1):
                                        row = len(pending) + depth - 1
                                        context = leaf[:depth]
                                        if context not in guesses:
                                            guesses[context] = choose(initial if row == -1 else block[row])
                                    del block
                                    rollback_start = perf_counter()
                                self._sync(config)
                                rollback += perf_counter() - rollback_start

                        with cache.transaction() as transaction:
                            block = None if leaves or not (pending or line) else append(transaction, (*pending, *line))
                            accepted = ()
                            extra = None
                            while len(accepted) < remaining:
                                if leaves:
                                    token = guesses[accepted]
                                    matches = (*accepted, token) in nodes
                                else:
                                    depth = len(accepted)
                                    row = len(pending) + depth - 1
                                    token = choose(initial if row == -1 else block[row])
                                    matches = depth < len(line) and line[depth] == token
                                if not matches:
                                    extra = token
                                    break
                                accepted = (*accepted, token)
                                if token in eos:
                                    break
                            if leaves and (pending or accepted):
                                append(transaction, (*pending, *accepted))
                            committed = accepted if extra is None else (*accepted, extra)
                            verification = max(0., perf_counter() - before - rollback)
                            before = perf_counter()
                            check_cancel()
                            transaction.commit(boundary + len(committed), boundary + len(accepted))
                            position = cache.position
                            self._sync(config)
                            rollback += perf_counter() - before
                            del block
                    initial = None
                    rounds.append(RetrievalRound(lookup, len(nodes) if leaves else len(line),
                                                 len(accepted), len(committed), position,
                                                 lookup_time, preparation, verification, rollback))
                    for token in committed:
                        check_cancel()
                        if first is None:
                            first = perf_counter() - start
                        generated.append(token)
                        delta = (decoder.step(backend, token) or "") if decoder else ""
                        deltas.append(delta)
                        yield StreamEvent(token, len(generated) - 1, delta, cache_position=position)
                    if generated[-1] in eos:
                        reason = "eos"
                        break
                payload = cache.payload_bytes() if config.profile else None

        check_cancel()
        text = adapter.decode(generated)
        emitted = "".join(deltas)
        if not text.startswith(emitted):
            raise RuntimeError("incremental tokenizer output did not match final decoded text")
        yield StreamEvent(text_delta=text[len(emitted):], cache_position=position, final=RetrievalGeneration(
            prompt, prefix, tuple(generated), text, reason, meta, perf_counter() - start, "retrieval",
            tuple(forwards), position, first, payload, tuple(rounds),
        ))
