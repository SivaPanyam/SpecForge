"""Offline tests for the categorical sampler and its probability laws."""

import unittest

import torch

from specforge.sampling import SamplingConfig, probabilities, random_generator, select_token


class SamplingTests(unittest.TestCase):
    def test_greedy_ties_and_zero_temperature(self):
        logits = torch.tensor([2., 2., 1.])
        for cfg in (SamplingConfig(), SamplingConfig(do_sample=True, temperature=0)):
            torch.testing.assert_close(probabilities(logits, cfg), torch.tensor([1., 0., 0.]))

    def test_temperature_and_normalization(self):
        logits = torch.tensor([10001., 10000., float("-inf")])
        cfg = SamplingConfig(do_sample=True, temperature=0.5)
        law = probabilities(logits, cfg)
        torch.testing.assert_close(law, torch.tensor([0., -2., float("-inf")]).softmax(0))
        self.assertLessEqual(abs(float(law.sum()) - 1), torch.finfo(law.dtype).eps)

    def test_extreme_positive_temperatures(self):
        logits = torch.tensor([1., 2., float("-inf")])
        for temperature, expected in ((1e-100, [0., 1., 0.]), (1e100, [.5, .5, 0.])):
            law = probabilities(logits, SamplingConfig(do_sample=True, temperature=temperature))
            torch.testing.assert_close(law, torch.tensor(expected, dtype=law.dtype))

    def test_top_k_and_top_p_order(self):
        logits = torch.tensor([0.5, 0.25, 0.25]).log()
        cfg = SamplingConfig(do_sample=True, top_k=2, top_p=0.6)
        torch.testing.assert_close(probabilities(logits, cfg), torch.tensor([1., 0., 0.]))
        cfg = SamplingConfig(do_sample=True, top_p=0.6)
        torch.testing.assert_close(probabilities(logits, cfg), torch.tensor([2/3, 1/3, 0.]))

    def test_seed_does_not_consume_global_rng(self):
        cfg = SamplingConfig(do_sample=True, seed=42)
        law = torch.tensor([.1, .3, .6])
        state = torch.random.get_rng_state()
        def draw():
            rng = random_generator(law.device, cfg.seed)
            return [select_token(law, cfg, rng).item() for _ in range(24)]
        self.assertEqual(draw(), draw())
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_invalid_configs(self):
        for options in ({"temperature": -1}, {"temperature": float("inf")}, {"top_p": 0},
                        {"top_p": float("nan")}, {"top_k": 0}, {"top_k": True}, {"seed": -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                SamplingConfig(**options)
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            probabilities(torch.ones(2), SamplingConfig(top_k=3))

    def test_invalid_and_degenerate_distributions(self):
        cfg = SamplingConfig(do_sample=True)
        for logits in ([], [float("nan"), 0.], [float("inf"), 0.], [float("-inf")] * 3):
            with self.subTest(logits=logits), self.assertRaises(ValueError):
                probabilities(torch.tensor(logits), cfg)
        torch.testing.assert_close(probabilities(torch.tensor([0., float("-inf")]), cfg), torch.tensor([1., 0.]))
