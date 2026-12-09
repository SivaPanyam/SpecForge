from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from test_autoregression import tiny_adapter
from test_retrieval import doc
from specforge.adaptive import AdaptiveEngine, calibration_identity
from specforge.controller import (CACHED, Calibration, ControllerState, Estimate, HardwareSnapshot,
                                  MemoryProjection, PolicyConfig, context_bucket, hardware)
from specforge.generation import AutoregressiveEngine, GenerationConfig
from specforge.retrieval_index import SuffixIndex
from specforge.sampling import probabilities
from specforge.speculative import GenerationCancelled


def drive(arms):
    choose = ControllerState.choose

    def select(self, *args, **kwargs):
        kwargs["training_arm"] = arms[self.rounds % len(arms)]
        return choose(self, *args, **kwargs)

    return patch.object(ControllerState, "choose", select)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cpu")
        self.snapshot = HardwareSnapshot(10, 1024)
        self.policy = PolicyConfig(reserve_bytes=1, min_observations=2, min_rounds=0, cooldown_tokens=0)
        self.arms = {CACHED: MemoryProjection(10, 0), ("neural", 2): MemoryProjection(80, 0),
                     ("retrieval", 4): MemoryProjection(50, 10)}

    def test_cold_start_and_lookahead_and_memory(self):
        state = ControllerState(self.policy, {
            (64, CACHED): Estimate(5, .01, 1.),
            (64, ("neural", 2)): Estimate(5, .03, 2.),
            (64, ("retrieval", 4)): Estimate(5, .012, 3.),
        })
        self.assertEqual(state.choose(15, 6, self.arms, self.snapshot, self.device)[0].arm, CACHED)
        state.rounds = 1
        self.assertEqual(state.choose(15, 6, self.arms, self.snapshot, self.device)[0].arm, ("retrieval", 4))
        self.assertEqual(state.choose(15, 1, self.arms, self.snapshot, self.device)[0].arm, CACHED)
        choice, considered = state.choose(15, 6, self.arms, HardwareSnapshot(10, 40), self.device)
        self.assertEqual(choice.arm, CACHED)
        self.assertEqual([item.reason for item in considered][1:], ["memory", "memory"])
        with self.assertRaisesRegex(RuntimeError, "memory"):
            state.choose(15, 6, self.arms, None, self.device)
        self.assertEqual(context_bucket(64), 64)
        self.assertEqual(context_bucket(65), 512)
        self.assertEqual(context_bucket(513), 2048)

    def test_hysteresis_cooldown_and_missing_calibration(self):
        state = ControllerState(replace(self.policy, cooldown_tokens=4), {})
        state.rounds = 3
        self.assertEqual(state.choose(30, 6, self.arms, self.snapshot, self.device)[0].arm, CACHED)
        state.estimates = {(64, CACHED): Estimate(10, .010, 1.),
                           (64, ("retrieval", 4)): Estimate(10, .019, 2.)}
        state.last_switch = 29
        self.assertEqual(state.choose(30, 6, self.arms, self.snapshot, self.device)[0].arm, CACHED)
        self.assertEqual(state.choose(35, 6, self.arms, self.snapshot, self.device)[0].arm, CACHED)
        state.estimates[(64, ("retrieval", 4))] = Estimate(10, .012, 2., transition=.012)
        self.assertEqual(state.choose(35, 6, self.arms, self.snapshot, self.device)[0].arm, CACHED)

    def test_exploration_and_hard_ceiling(self):
        state = ControllerState(replace(self.policy, exploration=True, memory_gating=False), {})
        state.rounds = 1
        selection, _ = state.choose(10, 5, self.arms, self.snapshot, self.device)
        self.assertEqual(selection.reason, "explore")
        gpu = HardwareSnapshot(10, 1000, total=1024, free=60, allocated=500, reserved=700)
        selection, considered = state.choose(10, 5, self.arms, gpu, torch.device("cuda"))
        self.assertEqual(selection.arm, ("retrieval", 4))
        self.assertEqual(considered[1].reason, "memory")
        self.assertIsNone(hardware(self.device).free)

    def test_calibration_round_trip_and_validation(self):
        calibration = Calibration("fixture", ((64, CACHED, Estimate(4, .002, 1.)),))
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory, "calibration.json")
            calibration.save(destination)
            self.assertEqual(Calibration.load(destination), calibration)
            with self.assertRaises(FileExistsError):
                calibration.save(destination)
        for bad in ((3,), (), (-1,)):
            with self.assertRaises(ValueError):
                PolicyConfig(lookaheads=bad)


class AdaptiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target, cls.draft = tiny_adapter(), tiny_adapter()
        cls.target.metadata = replace(cls.target.metadata, revision="a" * 40)
        cls.draft.metadata = replace(cls.draft.metadata, revision="b" * 40)
        cls.index = SuffixIndex.build(cls.target, [doc("source", "aaaaaaaaaaaaaaaaaaaa"),
                                                  doc("alternate", "baaaaaaaaa")])
        cls.policy = PolicyConfig(lookaheads=(1, 2, 4, 8), reserve_bytes=1, min_rounds=0, cooldown_tokens=0)
        cls.engine = AdaptiveEngine(cls.target, draft=cls.draft, index=cls.index, policy=cls.policy)
        cls.baseline = AutoregressiveEngine(cls.target)
        cls.config = GenerationConfig(cache_mode="cached", max_new_tokens=12, eos_token_ids=(), profile=True)

    def scripted(self, adapter, values):
        original = adapter.model.forward
        scores = torch.tensor(values)

        def forward(**kwargs):
            output = original(**kwargs)
            output.logits.copy_(scores.expand_as(output.logits))
            return output

        return patch.object(adapter.model, "forward", side_effect=forward)

    def test_all_greedy_transitions_stream_order_and_shared_cache(self):
        r, n = ("retrieval", 1), ("neural", 1)
        sequence = (CACHED, r, CACHED, n, CACHED, n, r, n)
        scores = [-20., -20., 10., -20., -20., -20., -20.]
        with self.scripted(self.target, scores), self.scripted(self.draft, scores), drive(sequence):
            ref = self.baseline.generate_ids((2,), self.config)
            events = list(self.engine.stream_ids((2,), self.config))
        result = events[-1].final
        self.assertEqual(result.generated_token_ids, ref.generated_token_ids)
        self.assertEqual("".join(event.text_delta for event in events), ref.text)
        actual = [item.selected.arm for item in result.decisions]
        self.assertEqual(actual[:len(sequence)], list(sequence))
        self.assertGreaterEqual(result.switches, 7)
        self.assertEqual(sum(step.input_positions == 1 for step in result.forwards[:1]), 1)
        self.assertEqual(result.final_cache_position.committed, 13)
        self.assertIn(result.final_cache_position.pending, (0, 1))
        self.assertTrue(all(item.observed.controller > 0 for item in result.decisions))

    def test_cold_cache_rng_isolation_context_and_eos(self):
        engine = AdaptiveEngine(self.target, policy=self.policy)
        cfg = replace(self.config, do_sample=True, temperature=.8, top_k=5, top_p=.9, seed=610)
        baseline = self.baseline.generate_ids((2,), cfg)
        first = engine.generate_ids((2,), cfg)
        self.assertEqual(first.generated_token_ids, baseline.generated_token_ids)
        self.assertEqual(engine.generate_ids((2,), cfg).generated_token_ids, first.generated_token_ids)
        self.assertEqual(first.switches, 0)
        self.assertEqual([item.id for item in first.decisions], list(range(1, 13)))
        context = engine.generate_ids((2,) * 15, cfg)
        self.assertEqual(context.termination, "context_window")
        eos = engine.generate_ids((2,), replace(cfg, eos_token_ids=tuple(range(7))))
        self.assertEqual(eos.termination, "eos")
        self.assertEqual(eos.generated_token_count, 1)

    def test_safe_lookup_failure_and_refused_corrupt_target(self):
        arm = ("retrieval", 1)
        with drive((arm,)), patch.object(self.index, "retrieve", side_effect=OSError("unavailable")):
            result = self.engine.generate_ids((2,), self.config)
        self.assertEqual(result.generated_token_ids, self.baseline.generate_ids((2,), self.config).generated_token_ids)
        self.assertEqual(result.fallbacks, result.generated_token_count)
        self.assertTrue(all(item.fallback == "retrieval_unavailable" for item in result.decisions))
        with drive((arm,)):
            result = self.engine.generate_ids((6,), replace(self.config, max_new_tokens=1))
        self.assertEqual(result.decisions[0].fallback, "retrieval_miss")

        original = self.target.model.forward

        def fail(**kwargs):
            if kwargs["position_ids"][0, 0] != 0:
                raise RuntimeError("target failure")
            return original(**kwargs)

        with patch.object(self.target.model, "forward", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "target failure"):
                self.engine.generate_ids((2,), self.config)
        self.assertEqual(self.engine.generate_ids((2,), self.config).generated_token_count, 12)

    def test_cancellation_and_bounded_telemetry(self):
        engine = AdaptiveEngine(self.target, policy=replace(self.policy, telemetry_rounds=3))
        cancel = False
        stream = engine.stream_ids((2,), self.config, cancelled=lambda: cancel)
        self.assertIsNotNone(next(stream).token_id)
        cancel = True
        with self.assertRaises(GenerationCancelled):
            next(stream)
        result = engine.generate_ids((2,), self.config)
        self.assertEqual([item.id for item in result.decisions], [10, 11, 12])

    def test_updates_count_zero_acceptance_and_reject_mismatched_snapshot(self):
        identity = calibration_identity(self.target, None, self.index, self.config)
        snapshot = Calibration(identity + "wrong", ((64, ("retrieval", 1), Estimate(20, 0., 2.)),))
        engine = AdaptiveEngine(self.target, index=self.index, policy=self.policy, calibration=snapshot)
        result = engine.generate_ids((6,), self.config)
        cached = [item for item in result.decisions[-1].considered if item.arm == CACHED][0]
        self.assertEqual(cached.evidence, 11)
        self.assertEqual(result.decisions[-1].observed.accepted, 0)
        self.assertEqual(result.switches, 0)

    def test_stochastic_distribution_across_switches(self):
        target_scores = [-20., -20., .4, .1, -.1, -20., -20.]
        draft_scores = [-20., -20., -.2, .4, .1, -20., -20.]
        for settings in ((.7, 3, .95), (1.2, None, .8)):
            with self.subTest(settings=settings):
                temperature, top_k, top_p = settings
                config = replace(self.config, max_new_tokens=4, do_sample=True, temperature=temperature,
                                 top_k=top_k, top_p=top_p, profile=False)
                expected = probabilities(torch.tensor(target_scores), config)
                counts = torch.zeros(4, 7)
                trials = 180
                with (self.scripted(self.target, target_scores), self.scripted(self.draft, draft_scores),
                      drive((CACHED, ("neural", 1)))):
                    for seed in range(trials):
                        result = self.engine.generate_ids((2,), replace(config, seed=seed))
                        self.assertTrue(any(item.selected.arm[0] == "neural" for item in result.decisions))
                        for i, token in enumerate(result.generated_token_ids):
                            counts[i, token] += 1
                self.assertLess(float((counts / trials - expected).abs().max()), .14)

    def test_adaptive_cli_optional_draft_and_trace(self):
        import contextlib
        import io
        import json
        from specforge.__main__ import main

        args = ["specforge", "generate", "--model", "tiny", "--prompt", "a", "--cache-mode", "adaptive",
                "--max-new-tokens", "2", "--controller-telemetry", "--reserve-mib", "0"]
        with (patch("sys.argv", args), patch("specforge.model.load_model", return_value=self.target) as load,
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as output):
            self.assertEqual(main(), 0)
        load.assert_called_once()
        trace = json.loads(output.getvalue())
        self.assertEqual(trace["switches"], 0)
        self.assertEqual(trace["decisions"][0]["executed"], ["cached", 0])
        self.assertNotIn("prompt", output.getvalue())

    def test_long_context_near_tie_is_independent_of_strategy_block_sizes(self):
        from benchmarks.phase7_diagnose import ArchivedBlockAdaptiveEngine

        prefix = (2,) * 1024
        target, draft = tiny_adapter(1042), tiny_adapter(1042)
        target.metadata = replace(target.metadata, revision="a" * 40)
        draft.metadata = replace(draft.metadata, revision="b" * 40)
        index = SuffixIndex.build(target, [doc("matched", "a" * 40)])
        kwargs = dict(draft=draft, index=index, policy=self.policy)
        prior = ArchivedBlockAdaptiveEngine(target, **kwargs)
        repaired = AdaptiveEngine(target, **kwargs)
        baseline = AutoregressiveEngine(target)
        original = target.model.forward
        width_calls = []

        def shape_sensitive(**options):
            output = original(**options)
            ids = options["input_ids"]
            if options.get("use_cache"):
                width_calls.append(ids.shape[1])
                self.assertEqual(options["attention_mask"].shape[-1], int(options["position_ids"][0, -1]) + 1)
            output.logits.fill_(-10)
            output.logits[..., 2:4] = 1.
            if 1 < ids.shape[1] < len(prefix):
                output.logits[..., 3] += 2**-10
            return output

        retrieval, neural = ("retrieval", 1), ("neural", 1)
        schedule = (CACHED, retrieval, CACHED, neural, CACHED, neural, retrieval, neural)
        config = replace(self.config, max_new_tokens=18)
        with (patch.object(target.model, "forward", side_effect=shape_sensitive),
              self.scripted(draft, [-20., -20., 10., -20., -20., -20., -20.]), drive(schedule)):
            expected = baseline.generate_ids(prefix, config)
            failed = prior.generate_ids(prefix, config)
            self.assertNotEqual(failed.generated_token_ids, expected.generated_token_ids)
            self.assertTrue(any(1 < width < len(prefix) for width in width_calls))
            width_calls.clear()
            actual = repaired.generate_ids(prefix, config)
        self.assertEqual(actual.generated_token_ids, expected.generated_token_ids)
        self.assertEqual(width_calls, [len(prefix)] + [1] * 17)
        self.assertEqual(actual.final_cache_position, expected.final_cache_position)
        self.assertEqual(actual.termination, "max_new_tokens")
        self.assertEqual([item.selected.arm for item in actual.decisions[:8]], list(schedule))

    def test_terminal_proposal_is_pending_with_eos_and_context_cap(self):
        config = replace(self.config, max_new_tokens=12, eos_token_ids=(2,))
        scores = [-20., -20., 10., -20., -20., -20., -20.]
        with self.scripted(self.target, scores), drive((("retrieval", 1),)):
            result = self.engine.generate_ids((2,), config)
            self.assertEqual(result.termination, "eos")
            self.assertEqual(result.final_cache_position.pending, 1)
            self.assertEqual(len(result.forwards), 1)
        with self.scripted(self.target, scores), drive((("retrieval", 1),)):
            result = self.engine.generate_ids((2,) * 15, replace(config, eos_token_ids=()))
        self.assertEqual(result.termination, "context_window")
        self.assertEqual(result.final_cache_position.pending, 1)

    def test_greedy_calibration_identity_is_versioned_without_changing_stochastic(self):
        import json
        from specforge.adaptive import GREEDY_POLICY_VERSION

        greedy = json.loads(calibration_identity(self.target, self.draft, self.index, self.config))
        self.assertEqual(greedy["greedy_execution"], GREEDY_POLICY_VERSION)
        sampled = json.loads(calibration_identity(self.target, self.draft, self.index,
                                                  replace(self.config, do_sample=True)))
        self.assertNotIn("greedy_execution", sampled)
