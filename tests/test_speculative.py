"""Verification law, transactional cursors, and finite-vocabulary sequence tests."""

from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from specforge.generation import AutoregressiveEngine, GenerationConfig
from specforge.kv_cache import CachePosition, RequestCache
from specforge.sampling import SamplingConfig
from specforge.speculative import GenerationCancelled, SpeculativeEngine, SpeculativeVerifier, normalized_law, residual_law
from test_autoregression import tiny_adapter


class VerifierTests(unittest.TestCase):
    def setUp(self):
        self.verifier = SpeculativeVerifier()
        self.greedy = SamplingConfig()
        self.sample = SamplingConfig(do_sample=True)
        self.rng = torch.Generator().manual_seed(5)
        self.a = torch.tensor([1., 0., 0.])
        self.b = torch.tensor([0., 1., 0.])
        self.e = torch.tensor([0., 0., 1.])

    def run_round(self, tokens, q, p, remaining=4, eos=(), sampling=None):
        return self.verifier.verify(tokens, q, lambda i: p[i], sampling or self.sample, self.rng, remaining, eos)

    def test_identical_and_bonus(self):
        result = self.run_round([0, 1], [self.a, self.b], [self.a, self.b, self.e])
        self.assertEqual(result.accepted_ids, (0, 1))
        self.assertEqual(result.bonus, 2)
        self.assertEqual(result.committed_ids, (0, 1, 2))

    def test_partial_residual_and_invalid_support(self):
        p = torch.tensor([.5, .2, .3])
        q = torch.tensor([.2, .6, .2])
        torch.testing.assert_close(residual_law(normalized_law(p), normalized_law(q)),
                                   torch.tensor([.75, 0., .25], dtype=torch.float64), atol=1e-7, rtol=1e-7)
        with self.assertRaisesRegex(RuntimeError, "positive residual"):
            residual_law(self.a, self.a)
        for bad in (torch.tensor([0., 0.]), torch.tensor([float("nan"), 1.]), torch.tensor([1.1, -.1])):
            with self.assertRaises(ValueError):
                normalized_law(bad)
        with self.assertRaisesRegex(ValueError, "zero proposal"):
            self.run_round([0], [self.b], [self.a])

    def test_first_middle_last_rejection_and_no_suffix_scoring(self):
        for reject in range(3):
            with self.subTest(reject=reject):
                p = [self.a] * reject + [self.b]
                for policy in (self.sample, self.greedy):
                    result = self.run_round([0] * 3, [self.a] * 3, p, sampling=policy)
                    self.assertEqual(result.rejected_at, reject)
                    self.assertEqual(result.committed_ids, (0,) * reject + (1,))
                    self.assertEqual(result.correction, 1)
                    self.assertIsNone(result.bonus)

    def test_eos_and_budget_skip_further_laws(self):
        cases = [
            ([2, 0], [self.e, self.a], [self.e], 3, (2,), (2,), "eos"),
            ([0], [self.a], [self.e], 2, (2,), (2,), "eos"),
            ([0], [self.a], [self.a, self.e], 2, (2,), (0, 2), "eos"),
            ([], [], [], 0, (), (), "max_new_tokens"),
            ([0], [self.a], [self.a], 1, (), (0,), "max_new_tokens"),
        ]
        for tokens, q, p, remaining, eos, expected, reason in cases:
            result = self.run_round(tokens, q, p, remaining, eos)
            self.assertEqual(result.committed_ids, expected)
            self.assertEqual(result.stop_reason, reason)

    def test_enumerated_conditional_law_with_eos(self):
        # Fixed tolerances before sampling. Seven sequence bins times three experiments.
        # Hoeffding + union bound at delta .05 gives a simultaneous radius < .04 at n=2500.
        count, tolerance = 2500, .04
        p = {(): torch.tensor([.50, .30, .20], dtype=torch.float64),
             (0,): torch.tensor([.20, .30, .50], dtype=torch.float64),
             (1,): torch.tensor([.65, .25, .10], dtype=torch.float64)}
        exact = {(2,): p[()][2].item()}
        exact.update({(i, j): (p[()][i] * p[(i,)][j]).item() for i in (0, 1) for j in (0, 1, 2)})
        # Seven bins times three experiments, still within the declared radius.
        for mode in ("identical", "partial", "strong"):
            rng = torch.Generator().manual_seed({"identical": 71, "partial": 72, "strong": 73}[mode])
            observed = Counter()
            for _ in range(count):
                prefix = ()
                while len(prefix) < 2 and (not prefix or prefix[-1] != 2):
                    n = 2 - len(prefix)
                    guesses, laws = [], []
                    for _ in range(n):
                        history = prefix + tuple(guesses)
                        base = p.get(history, self.e.double())
                        q = base if mode == "identical" else (base.roll(1) if mode == "partial" else self.e.double())
                        guesses.append(torch.multinomial(q, 1, generator=rng).item())
                        laws.append(q)
                    result = self.verifier.verify(
                        guesses, laws, lambda i: p[prefix + tuple(guesses[:i])],
                        self.sample, rng, n, (2,),
                    )
                    prefix += result.committed_ids
                observed[prefix] += 1
            self.assertEqual(set(observed), set(exact))
            maximum = max(abs(observed[k] / count - expected) for k, expected in exact.items())
            print(f"Phase 4 exact-law fixture {mode}: n={count}, max bin error={maximum:.5f}, tolerance={tolerance}")
            self.assertLessEqual(maximum, tolerance)


class SpeculativeCacheTests(unittest.TestCase):
    def setUp(self):
        self.target, self.draft = tiny_adapter(), tiny_adapter()

    def test_rollback_restores_payload_and_boundary_on_error(self):
        with torch.inference_mode(), RequestCache(self.target.model, 16, 2) as cache:
            prompt = torch.tensor([[2, 3]])
            cache.forward(prompt, torch.ones_like(prompt))
            before = [(k.clone(), v.clone()) for k, v, _ in cache.storage]
            with self.assertRaisesRegex(RuntimeError, "abort"):
                with cache.transaction() as txn:
                    txn.append((2, 3, 2))
                    self.assertEqual(cache.position, CachePosition(2, 2))
                    raise RuntimeError("abort")
            self.assertEqual(cache.position, CachePosition(2, 2))
            for (k, v, _), (ok, ov) in zip(cache.storage, before):
                torch.testing.assert_close(k, ok)
                torch.testing.assert_close(v, ov)

    def test_block_alignment_against_independent_full_prefix(self):
        with torch.inference_mode(), RequestCache(self.target.model, 16, 2) as cache:
            prefix = (2, 3)
            ids = torch.tensor([prefix])
            first = cache.forward(ids, torch.ones_like(ids))
            for pending in ((), (2,)):
                if pending:
                    cache.commit_token()
                prefix_now = prefix + pending
                candidates = (3, 2, 3)
                with cache.transaction() as txn:
                    rows = txn.append(pending + candidates)
                    for i in range(4):
                        index = len(pending) + i - 1
                        logits = first if index == -1 else rows[index]
                        check = torch.tensor([prefix_now + candidates[:i]])
                        expected = self.target.next_logits(check, torch.ones_like(check))
                        torch.testing.assert_close(logits, expected, atol=1e-6, rtol=1e-5)

    def test_forced_rejections_synchronize_both_caches_and_continue(self):
        for reject in range(3):
            with self.subTest(reject=reject):
                target_original, draft_original = self.target.model.forward, self.draft.model.forward

                def script(original, wrong_at=None):
                    def change(**kw):
                        output = original(**kw)
                        positions = kw.get("position_ids")
                        output.logits.fill_(-5)
                        output.logits[..., 2] = 5
                        if wrong_at is not None and positions is not None:
                            output.logits[0, positions[0] == wrong_at, 3] = 10
                        return output
                    return change

                with patch.object(self.target.model, "forward", side_effect=script(target_original)), \
                     patch.object(self.draft.model, "forward", side_effect=script(draft_original, 1 + reject)):
                    engine = SpeculativeEngine(self.target, self.draft, draft_length=4)
                    result = engine.generate_ids((2, 3), GenerationConfig(max_new_tokens=8))
                self.assertEqual(result.rounds[0].rejected_at, reject)
                self.assertEqual(result.rounds[0].target_cache, CachePosition(3 + reject, 2 + reject))
                self.assertEqual(result.rounds[0].draft_cache, CachePosition(3 + reject, 2 + reject))
                self.assertEqual(result.generated_token_ids, (2,) * 8)
                self.assertGreater(len(result.rounds), 1)

    def test_greedy_parity_stream_context_and_seed_isolation(self):
        baseline = AutoregressiveEngine(self.target)
        for length in (1, 2, 4, 8):
            engine = SpeculativeEngine(self.target, self.draft, draft_length=length)
            for ids, budget in [((2, 3), 0), ((2,)*15, 8), ((2,3), 11)]:
                config = GenerationConfig(max_new_tokens=budget, eos_token_ids=(), cache_mode="cached")
                expected = baseline.generate_ids(ids, config)
                events = list(engine.stream_ids(ids, config))
                result = events[-1].final
                self.assertEqual(tuple(e.token_id for e in events[:-1]), expected.generated_token_ids)
                self.assertEqual("".join(e.text_delta for e in events), expected.text)
                self.assertEqual(result.termination, expected.termination)
            config = GenerationConfig(max_new_tokens=8, do_sample=True, temperature=.7, top_k=4, seed=37)
            before = torch.random.get_rng_state()
            self.assertEqual(engine.generate_ids((2,3), config).generated_token_ids,
                             engine.generate_ids((2,3), config).generated_token_ids)
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_cancel_during_draft_and_target_verification_releases_request(self):
        engine = SpeculativeEngine(self.target, self.draft, draft_length=4)
        keep = self.target.model.forward
        for during_draft in (True, False):
            status = {"cancel": False}
            selected = self.draft if during_draft else self.target
            original = selected.model.forward

            def interrupt(_module, _args, kwargs):
                if kwargs["past_key_values"].get_seq_length():
                    status["cancel"] = True
                return None

            with selected.model.register_forward_pre_hook(interrupt, with_kwargs=True):
                with self.assertRaises(GenerationCancelled):
                    list(engine.stream_ids((2, 3), GenerationConfig(max_new_tokens=6),
                                           cancelled=lambda: status["cancel"]))
            self.assertEqual(selected.model.forward, original)
            self.assertEqual(self.target.model.forward, keep)
            cfg = GenerationConfig(max_new_tokens=4, eos_token_ids=())
            self.assertEqual(engine.generate_ids((2, 3), cfg).generated_token_count, 4)

    def test_failure_after_target_writes_recovers_next_request(self):
        engine = SpeculativeEngine(self.target, self.draft, draft_length=4)
        original = self.target.model.forward

        def fail_after_write(**kwargs):
            initialized = kwargs.get("past_key_values")
            fail = initialized is not None and initialized.get_seq_length() > 0
            output = original(**kwargs)
            if fail:
                raise RuntimeError("target failed after append")
            return output

        cfg = GenerationConfig(max_new_tokens=5, eos_token_ids=())
        with patch.object(self.target.model, "forward", side_effect=fail_after_write):
            with self.assertRaisesRegex(RuntimeError, "target failed"):
                engine.generate_ids((2, 3), cfg)
        self.assertEqual(engine.generate_ids((2, 3), cfg).generated_token_ids,
                         AutoregressiveEngine(self.target).generate_ids((2, 3), cfg).generated_token_ids)

    def test_benchmark_record_has_forward_and_round_metrics(self):
        from benchmarks.phase4_speculative import measure

        engine = SpeculativeEngine(self.target, self.draft, draft_length=2)
        record = measure(engine, (2, 3), GenerationConfig(max_new_tokens=5, eos_token_ids=(), profile=True),
                         self.target.device)
        self.assertEqual(record["output_tokens"], 5)
        self.assertGreater(record["target_forward_calls"], 0)
        self.assertGreater(record["draft_forward_calls"], 0)
        self.assertEqual(sum(r["committed"] for r in record["rounds"]), 5)
        self.assertGreater(record["first_token_seconds"], 0)

    def test_cli_local_checkpoints(self):
        with tempfile.TemporaryDirectory() as root:
            paths = [Path(root) / name for name in ("target", "draft")]
            for adapter, path in zip((self.target, self.draft), paths):
                adapter.model.save_pretrained(path)
                adapter.tokenizer.save_pretrained(path)
            args = ["specforge", "generate", "--model", str(paths[0]), "--draft-model", str(paths[1]),
                    "--prompt", "ab", "--max-new-tokens", "4", "--offline", "--device", "cpu",
                    "--cache-mode", "speculative", "--draft-length", "2", "--stream"]
            buffer = StringIO()
            with patch.object(sys, "argv", args), redirect_stdout(buffer), self.assertRaises(SystemExit) as result:
                runpy.run_module("specforge", run_name="__main__")
            self.assertEqual(result.exception.code, 0)
            expected = AutoregressiveEngine(self.target).generate("ab", GenerationConfig(max_new_tokens=4))
            self.assertEqual(buffer.getvalue(), expected.text + "\n")
