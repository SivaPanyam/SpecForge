"""Adaptive generation over one target cache and committed token stream."""
from contextlib import ExitStack
from dataclasses import dataclass
import json
from time import perf_counter

import psutil
import torch
from tokenizers.decoders import ByteLevel, DecodeStream

from .controller import (CACHED, Arm, Calibration, ControllerState, Decision, PolicyConfig,
                         RoundObservation, hardware, projection)
from .drafting import validate_compatibility
from .generation import AutoregressiveEngine, ForwardStep, GenerationConfig, GenerationResult, StreamEvent
from .kv_cache import RequestCache
from .sampling import probabilities, random_generator, select_token
from .speculative import GenerationCancelled, SpeculativeVerifier, VerificationResult


GREEDY_POLICY_VERSION = "phase7-parity-v2"


@dataclass(frozen=True)
class AdaptiveResult(GenerationResult):
    decisions: tuple[Decision, ...] = ()
    switches: int = 0
    fallbacks: int = 0


def calibration_identity(target, draft, index, config):
    device = target.device
    identity = {
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else torch.get_num_threads(),
        "device": device.type, "torch": str(torch.__version__), "dtype": str(target.model.dtype),
        "target": target.metadata.revision or target.metadata.identifier,
        "draft": (draft.metadata.revision or draft.metadata.identifier) if draft else None,
        "index": index.manifest()["corpus_sha256"] if index else None,
        "sampling": [config.stochastic, config.temperature, config.top_k, config.top_p],
    }
    if not config.stochastic:
        identity["greedy_execution"] = GREEDY_POLICY_VERSION
    return json.dumps(identity, sort_keys=True)


class AdaptiveEngine:
    def __init__(self, target, *, draft=None, index=None, policy=PolicyConfig(), calibration: Calibration | None = None):
        self.target, self.draft, self.index = target, draft, index
        self.policy, self.calibration = policy, calibration
        self.vocabulary = validate_compatibility(target, draft) if draft is not None else None
        if index is not None:
            index.assert_compatible(target)
        self.verifier = SpeculativeVerifier()

    def stream(self, prompt, config=GenerationConfig(), *, chat_template=False, cancelled=None):
        start = self._start(config)
        prefix = self.target.encode(prompt, chat_template=chat_template)
        yield from self._stream(prompt, prefix, config, start, cancelled, None)

    def stream_ids(self, prefix, config=GenerationConfig(), *, cancelled=None):
        yield from self._stream("", tuple(prefix), config, self._start(config), cancelled, None)

    def generate(self, prompt, config=GenerationConfig(), *, chat_template=False):
        return AutoregressiveEngine._collect(self.stream(prompt, config, chat_template=chat_template))

    def generate_ids(self, prefix, config=GenerationConfig()):
        return AutoregressiveEngine._collect(self.stream_ids(prefix, config))

    def calibration_run(self, prefix, config, arm: Arm):
        """Measure an explicitly requested arm with normal cache and memory checks."""
        return AutoregressiveEngine._collect(
            self._stream("", tuple(prefix), config, self._start(config), None, arm)
        )

    def _sync(self, config):
        if config.profile and self.target.device.type == "cuda":
            torch.cuda.synchronize(self.target.device)

    def _start(self, config):
        self._sync(config)
        return perf_counter()

    def _canonical_target(self, config):
        return not config.stochastic

    def _stream(self, prompt, prefix, config, start, cancelled, training_arm):
        target, meta, policy = self.target, self.target.metadata, self.policy
        canonical = self._canonical_target(config)
        eos = meta.eos_token_ids if config.eos_token_ids is None else config.eos_token_ids
        if (not prefix or len(prefix) > meta.context_window or
                any(type(i) is not int or not 0 <= i < meta.vocabulary_size for i in (*prefix, *eos))):
            raise ValueError("invalid adaptive prefix or EOS IDs")
        if config.top_k is not None and config.top_k > meta.vocabulary_size:
            raise ValueError("top_k exceeds the model vocabulary")
        limit = min(config.max_new_tokens, meta.context_window - len(prefix))
        termination = "context_window" if limit < config.max_new_tokens else "max_new_tokens"
        estimates = {}
        if self.calibration and self.calibration.identity == calibration_identity(target, self.draft, self.index, config):
            estimates = {(bucket, arm): estimate for bucket, arm, estimate in self.calibration.entries}
        state = ControllerState(policy, estimates, sampling=config)
        target_rng = random_generator(target.device, config.seed) if config.stochastic else None
        draft_seed = None if config.seed is None else config.seed ^ 0x9E3779B97F4A7C15
        draft_rng = random_generator(target.device, draft_seed) if config.stochastic and self.draft else None
        backend = target.tokenizer.backend_tokenizer
        decoder = DecodeStream(skip_special_tokens=True) if isinstance(backend.decoder, ByteLevel) else None
        generated, deltas, forwards = [], [], []
        first = position = payload = None

        def check_cancel():
            if cancelled is not None and cancelled():
                raise GenerationCancelled("adaptive generation cancelled")

        def sample_hardware():
            try:
                return hardware(target.device)
            except (RuntimeError, OSError, psutil.Error):
                return None

        check_cancel()
        if limit:
            snapshot = sample_hardware()
            host = snapshot.host_available if snapshot else policy.conservative_bytes
            free = snapshot.free if snapshot and target.device.type == "cuda" else host
            prefill = projection(target, None, len(prefix), len(prefix), CACHED)
            if prefill.device_bytes + policy.reserve_bytes > free:
                raise RuntimeError("adaptive target prefill exceeds the measured memory budget")
            history = list(prefix)
            with RequestCache(target.model, meta.context_window, len(prefix)) as tc, ExitStack() as draft_stack:
                dc = None
                with torch.inference_mode():
                    ids = torch.tensor([prefix], device=target.device)
                    before = perf_counter()
                    initial = tc.forward(ids, torch.ones_like(ids)).clone()
                    self._sync(config)
                    forwards.append(ForwardStep(len(prefix), perf_counter() - before, len(prefix)))
                while len(generated) < limit:
                    check_cancel()
                    started = perf_counter()
                    boundary, remaining = len(history), limit - len(generated)
                    if tc.position.committed != boundary or tc.position.pending not in (0, 1):
                        raise RuntimeError("adaptive target cache lost its committed boundary")
                    if state.rounds % policy.poll_rounds == 0:
                        snapshot = sample_hardware()
                    candidates = {CACHED: projection(target, None, boundary, 1, CACHED,
                                                    target_resident=tc.position.resident)}
                    for length in sorted(set(policy.lookaheads)):
                        actual = min(length, remaining)
                        if self.draft and boundary + actual <= self.draft.metadata.context_window:
                            # Only use a full shared vocabulary so switching preserves cached sampling.
                            if self.vocabulary.size == len(self.vocabulary.token_ids) and all(
                                i in self.vocabulary.token_ids for i in eos
                            ):
                                arm = ("neural", length)
                                candidates[arm] = projection(target, self.draft, boundary + actual, actual + 1,
                                                             arm, target_resident=tc.position.resident,
                                                             draft_resident=dc.position.resident if dc else 0)
                        if self.index and not state.sampling.stochastic:
                            arm = ("retrieval", length)
                            candidates[arm] = projection(target, None, boundary + actual, actual + 1,
                                                         arm, target_resident=tc.position.resident)
                    choice, considered = state.choose(boundary, remaining, candidates, snapshot, target.device,
                                                     training_arm=training_arm)
                    planned = choice.arm
                    if planned != CACHED and state.rounds % policy.poll_rounds:
                        # Refresh before admitting a new strategy or a growing speculative block.
                        snapshot = sample_hardware()
                        choice, considered = state.choose(boundary, remaining, candidates, snapshot, target.device,
                                                         training_arm=training_arm)
                        planned = choice.arm
                    overhead = perf_counter() - started
                    previous = state.current
                    draft_time = lookup_time = sync_time = transition = 0.
                    fallback = None
                    hit = None
                    proposal = ()
                    if planned == CACHED and previous != CACHED and previous not in candidates:
                        fallback = "strategy_unavailable"
                    elif planned == CACHED and any(item.arm == previous and item.reason == "memory" for item in considered):
                        fallback = "memory"
                    if training_arm is not None and planned != training_arm:
                        fallback = "training_arm_unavailable"
                    with torch.inference_mode():
                        before = perf_counter()
                        if dc is not None and planned[0] != "neural":
                            draft_stack.close()
                            dc = None
                        draft_next = None
                        if planned[0] == "neural" and dc is None:
                            dc = draft_stack.enter_context(RequestCache(self.draft.model,
                                                                         self.draft.metadata.context_window, boundary))
                            ids = torch.tensor([history], device=target.device)
                            draft_next = dc.forward(ids, torch.ones_like(ids)).clone()
                        if previous[0] != planned[0]:
                            self._sync(config)
                            transition = perf_counter() - before
                        actual = min(planned[1], remaining)
                        if planned[0] == "retrieval":
                            before = perf_counter()
                            try:
                                lookup = self.index.retrieve(history, actual)
                            except OSError:
                                fallback = "retrieval_unavailable"
                                hit = False
                            else:
                                hit = bool(lookup.candidates)
                                if hit:
                                    proposal = lookup.candidates[0].tokens
                                else:
                                    fallback = "retrieval_" + lookup.reason
                            lookup_time = perf_counter() - before

                        with ExitStack() as transactions:
                            dt = transactions.enter_context(dc.transaction()) if dc is not None else None
                            tt = transactions.enter_context(tc.transaction())
                            laws = None
                            if dt is not None:
                                before = perf_counter()
                                if dt.resident < boundary:
                                    draft_next = dt.append(history[dt.resident:])[-1]
                                draft_ids = []
                                laws = []
                                for i in range(actual):
                                    check_cancel()
                                    q = probabilities(draft_next, config)
                                    token = int(select_token(q, config, draft_rng).item())
                                    draft_ids.append(token)
                                    laws.append(q)
                                    if i + 1 < actual:
                                        draft_next = dt.append((token,))[-1]
                                proposal = tuple(draft_ids)
                                self._sync(config)
                                draft_time = perf_counter() - before

                            pending = boundary - tt.resident
                            check_cancel()
                            before = perf_counter()
                            def score(ids):
                                check_cancel()
                                started_forward = perf_counter()
                                logits = tt.append(ids)
                                self._sync(config)
                                forwards.append(ForwardStep(len(ids), perf_counter() - started_forward, tt.resident))
                                return logits

                            if canonical:
                                # Score an accepted token only when its successor is needed, as in cached decoding.
                                pending_ids = history[tt.resident:]
                                next_logits = score(pending_ids)[0] if pending_ids else initial

                                def law(index):
                                    logits = next_logits if index == 0 else score((proposal[index - 1],))[0]
                                    return probabilities(logits, config)
                            else:
                                block_ids = (*history[tt.resident:], *proposal)
                                block = score(block_ids) if block_ids else None

                                def law(index):
                                    row = pending + index - 1
                                    return probabilities(initial if row == -1 else block[row], config)

                            if proposal:
                                verified = self.verifier.verify(proposal, laws, law, config, target_rng, remaining, eos)
                            else:
                                token = int(select_token(law(0), config, target_rng).item())
                                stop = "eos" if token in eos else "max_new_tokens" if remaining == 1 else None
                                verified = VerificationResult((), None, None, token, (token,), stop)
                            self._sync(config)
                            verify_time = perf_counter() - before
                            before = perf_counter()
                            check_cancel()
                            accepted = len(verified.accepted_ids)
                            committed = len(verified.committed_ids)
                            resident = min(tt.resident, boundary + accepted)
                            if canonical and (tt.resident != resident or boundary + committed - resident != 1):
                                raise RuntimeError("canonical greedy cache did not retain exactly one pending token")
                            tt.commit(boundary + committed, resident)
                            if dt is not None:
                                dt.commit(boundary + committed, min(dt.resident, boundary + accepted))
                            position = tc.position
                            self._sync(config)
                            sync_time = perf_counter() - before
                            del law, laws, draft_next
                            if canonical:
                                del next_logits
                            else:
                                del block
                        initial = None

                    active = CACHED if fallback and planned[0] == "retrieval" else planned
                    observed = RoundObservation(planned, boundary, actual, committed, accepted, len(proposal), draft_time,
                                                lookup_time, verify_time, sync_time, transition, overhead,
                                                perf_counter() - started, hit, verified.stop_reason)
                    state.switched(active, boundary)
                    state.update(observed)
                    state.fallbacks += int(fallback is not None)
                    error = None if choice.predicted_seconds is None else observed.seconds - choice.predicted_seconds
                    state.recent.append(Decision(state.rounds, boundary, remaining, previous, considered,
                                                 choice, active, snapshot, fallback, observed, error))
                    history.extend(verified.committed_ids)
                    if verified.stop_reason == "eos":
                        termination = "eos"
                    for token in verified.committed_ids:
                        check_cancel()
                        delta = (decoder.step(backend, token) or "") if decoder else ""
                        if first is None:
                            first = perf_counter() - start
                        generated.append(token)
                        deltas.append(delta)
                        yield StreamEvent(token, len(generated) - 1, delta, cache_position=position)
                    if verified.stop_reason:
                        break
                payload = tc.payload_bytes() if config.profile else None
        check_cancel()
        text, emitted = target.decode(generated), "".join(deltas)
        if not text.startswith(emitted):
            raise RuntimeError("incremental tokenizer output did not match final decoded text")
        yield StreamEvent(text_delta=text[len(emitted):], cache_position=position, final=AdaptiveResult(
            prompt, prefix, tuple(generated), text, termination, meta, perf_counter() - start, "adaptive",
            tuple(forwards), position, first, payload, tuple(state.recent), state.switches, state.fallbacks,
        ))
