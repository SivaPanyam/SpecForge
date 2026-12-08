"""Draft policy, replay, and request isolation on local tiny checkpoints."""

from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from benchmarks.phase3_draft import summarize, trial
from specforge.drafting import DraftGenerator, SamplingVocabulary, validate_compatibility
from specforge.generation import AutoregressiveEngine, GenerationConfig
from specforge.kv_cache import CachePosition, RequestCache
from specforge.sampling import SamplingConfig, probabilities
from test_autoregression import tiny_adapter


class DraftTests(unittest.TestCase):
    def setUp(self):
        self.target, self.draft = tiny_adapter(), tiny_adapter()
        self.vocabulary = validate_compatibility(self.target, self.draft)
        self.engine = DraftGenerator(self.draft, self.vocabulary)
        self.prefix = (2, 3)

    def test_checks_real_logit_width_mapping_specials_and_pad_policy(self):
        with patch.object(self.draft, "next_logits", return_value=torch.zeros(8)):
            with self.assertRaisesRegex(ValueError, "actual output vocabulary"):
                validate_compatibility(self.target, self.draft)
        original = self.draft.metadata
        self.draft.metadata = replace(original, vocabulary_size=8)
        with self.assertRaisesRegex(ValueError, "declared output"):
            validate_compatibility(self.target, self.draft)
        self.draft.metadata = original
        self.draft.tokenizer.pad_token = "<stop>"
        with self.assertRaisesRegex(ValueError, "special tokens"):
            validate_compatibility(self.target, self.draft)
        vocab = SamplingVocabulary.from_model(self.draft, (3,))
        self.assertEqual(vocab.excluded_ids, (3, 6))
        self.draft.tokenizer.pad_token = "<eos>"
        self.assertEqual(SamplingVocabulary.from_model(self.draft).excluded_ids, ())
        from tokenizers.normalizers import Lowercase
        self.draft.tokenizer.backend_tokenizer.normalizer = Lowercase()
        self.target.tokenizer.pad_token = "<eos>"
        with self.assertRaisesRegex(ValueError, "normalization"):
            validate_compatibility(self.target, self.draft)

    def test_greedy_against_full_prefix_and_request_boundaries(self):
        cfg = GenerationConfig(max_new_tokens=4, eos_token_ids=())
        expected = AutoregressiveEngine(self.draft).generate_ids(self.prefix, cfg)
        proposal = self.engine.propose(self.prefix, 4, eos_token_ids=(), profile=True)
        self.assertEqual(proposal.token_ids, expected.generated_token_ids)
        self.assertEqual(proposal.effective_length, 4)
        self.assertEqual(proposal.committed_prefix_length, 2)
        self.assertEqual(proposal.generation.final_cache_position, CachePosition(6, 5))
        self.assertEqual(proposal.selected_probabilities.tolist(), [1.] * 4)
        for index, law in enumerate(proposal.distributions):
            self.assertEqual(law.argmax().item(), proposal.token_ids[index])
            self.assertEqual(law.sum().item(), 1)
        zero = self.engine.propose(self.prefix, 0)
        self.assertEqual(zero.effective_length, 0)
        self.assertIsNone(zero.generation.final_cache_position)
        bounded = self.engine.propose((2,) * 15, 6, eos_token_ids=())
        self.assertEqual(bounded.effective_length, 1)
        self.assertEqual(bounded.generation.termination, "context_window")
        with self.assertRaisesRegex(ValueError, "context"):
            self.engine.propose((2,) * 17, 1)

    def test_full_conditional_replay_under_temperature_top_k_top_p_and_mask(self):
        sampling = SamplingConfig(do_sample=True, temperature=.7, top_k=4, top_p=.8, seed=22)
        vocabulary = validate_compatibility(self.target, self.draft, (1,))
        engine = DraftGenerator(self.draft, vocabulary)
        proposal = engine.propose(self.prefix, 4, sampling, eos_token_ids=())
        self.assertEqual(len(proposal.distributions), 4)
        mask = vocabulary.mask(self.draft.device)
        repeated = engine.propose(self.prefix, 4, sampling, eos_token_ids=())
        self.assertEqual(proposal.token_ids, repeated.token_ids)
        with torch.inference_mode():
            for index, (token, q) in enumerate(zip(proposal.token_ids, proposal.distributions)):
                ids = torch.tensor([self.prefix + proposal.token_ids[:index]])
                logits = self.draft.next_logits(ids, torch.ones_like(ids))
                expected = probabilities(logits.masked_fill(mask, float("-inf")), sampling)
                torch.testing.assert_close(q, expected, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(q, repeated.distributions[index])
                torch.testing.assert_close(q.sum(), torch.tensor(1.))
                torch.testing.assert_close(proposal.selected_probabilities[index], q[token])
                self.assertEqual(q[1].item(), 0)
                self.assertGreater(q[token].item(), 0)
                self.assertGreaterEqual(q.min().item(), 0)
                self.assertFalse(q.requires_grad)

    def test_exact_selected_policy_and_eos_on_first_candidate(self):
        forward = self.draft.model.forward
        calls = []

        def scripted(**kwargs):
            calls.append((kwargs["position_ids"].tolist(), kwargs["attention_mask"].tolist(),
                          kwargs["past_key_values"]))
            output = forward(**kwargs)
            output.logits[0, -1] = torch.tensor([4., 3., 2., 1., 0., -1., -2.])
            return output

        with patch.object(self.draft.model, "forward", side_effect=scripted):
            eos = self.engine.propose(self.prefix, 5)
            self.assertEqual(eos.token_ids, (0,))
            self.assertEqual(eos.generation.termination, "eos")
            self.assertEqual(eos.generation.final_cache_position, CachePosition(3, 2))
            sampling = SamplingConfig(do_sample=True, temperature=2., top_k=3, top_p=.75, seed=7)
            p = self.engine.propose(self.prefix, 2, sampling, eos_token_ids=())
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[1][:2], ([[0, 1]], [[1, 1]]))
        self.assertEqual(calls[2][:2], ([[2]], [[1, 1, 1]]))
        self.assertIsNot(calls[0][2], calls[1][2])
        self.assertIs(calls[1][2], calls[2][2])
        expected = torch.tensor([0., -.5]).softmax(0)
        for law in p.distributions:
            torch.testing.assert_close(law[:2], expected)
            self.assertEqual(law[2:].count_nonzero().item(), 0)

    def test_failure_cleanup_and_target_weights_cache_rng_isolation(self):
        target_generator = torch.Generator().manual_seed(19)
        rng_before = target_generator.get_state()
        global_rng = torch.random.get_rng_state()
        weights = next(self.target.model.parameters()).detach().clone()
        external_prefix = list(self.prefix)
        with torch.inference_mode(), RequestCache(self.target.model, 16, 2) as cache:
            ids = torch.tensor([self.prefix])
            cache.forward(ids, torch.ones_like(ids))
            before = tuple((k.clone(), v.clone()) for k, v, _ in cache.storage)
            actual_close = RequestCache.close
            closed = []

            def record(cache):
                actual_close(cache)
                closed.append(cache)

            with patch.object(RequestCache, "close", record):
                with patch.object(self.target.model, "forward", side_effect=AssertionError("target forward")):
                    with patch.object(self.draft.model, "forward", side_effect=RuntimeError("draft failure")):
                        with self.assertRaisesRegex(RuntimeError, "draft failure"):
                            self.engine.propose(external_prefix, 3, SamplingConfig(do_sample=True, seed=4))
                    self.engine.propose(external_prefix, 3, SamplingConfig(do_sample=True, seed=4))
            self.assertEqual(len(closed), 2)
            self.assertTrue(all(c is not cache and c.storage is None for c in closed))
            self.assertEqual(cache.position, CachePosition(2, 2))
            for (old_k, old_v), (k, v, _) in zip(before, cache.storage):
                torch.testing.assert_close(k, old_k)
                torch.testing.assert_close(v, old_v)
            cache.commit_token()
            cache.forward(torch.tensor([[2]]), torch.ones((1, 3), dtype=torch.long))
        torch.testing.assert_close(next(self.target.model.parameters()), weights)
        self.assertTrue(torch.equal(rng_before, target_generator.get_state()))
        self.assertTrue(torch.equal(global_rng, torch.random.get_rng_state()))
        self.assertEqual(external_prefix, list(self.prefix))

    def test_draft_cli_loads_local_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.draft.model.save_pretrained(path)
            self.draft.tokenizer.save_pretrained(path)
            output = StringIO()
            argv = ["specforge", "draft", "--model", str(path), "--prompt", "ab",
                    "--device", "cpu", "--draft-length", "2", "--temperature", "0", "--offline"]
            with patch.object(sys, "argv", argv), redirect_stdout(output), self.assertRaises(SystemExit) as exit_code:
                runpy.run_module("specforge", run_name="__main__")
            self.assertEqual(exit_code.exception.code, 0)
            data = json.loads(output.getvalue())
            self.assertEqual(data["requested_length"], 2)
            self.assertEqual(data["selected_probabilities"], [1.] * data["effective_length"])
            self.assertNotIn("distributions", data)

    def test_benchmark_schema_has_compact_probability_and_step_metrics(self):
        target_engine = AutoregressiveEngine(self.target)
        one = trial(target_engine, self.engine, self.vocabulary, self.prefix, 1, 42, ["draft", "target"], 0)
        two = trial(target_engine, self.engine, self.vocabulary, self.prefix, 2, 42, ["target", "draft"], 0)
        self.assertIsNone(one["draft_over_target_step_ratio"])
        self.assertGreater(two["draft_over_target_step_ratio"], 0)
        self.assertEqual(two["draft"]["forward_count"], 2)
        self.assertEqual(two["draft"]["tokens_processed"], 3)
        self.assertNotIn("distributions", two["draft"])
        self.assertGreater(summarize([two])["selected_probability_median"], 0)
        json.dumps(two)
