"""Offline invariants for the Phase 10.3.1 diagnostic harness."""

from hashlib import sha256
from pathlib import Path
import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from benchmarks.phase10_3_divergence import aligned_margins, compare_capture, difference, earliest_difference, margin_row, width_case
from benchmarks.phase10_3_divergence_export import backend_status
from specforge.model import ModelAdapter
from test_autoregression import tiny_adapter


class NumericalDivergenceTests(unittest.TestCase):
    def test_strict_bound_and_exact_tie(self):
        strong = margin_row(torch.tensor([4., 2., 0.]), torch.tensor([3.5, 2.5, 0.]))
        self.assertTrue(strong["strict_bound"])
        self.assertFalse(strong["changed"])
        tied = margin_row(torch.tensor([1., 1., 0.]), torch.tensor([1., 1.25, 0.]))
        self.assertEqual(tied["reference"]["margin"], 0)
        self.assertEqual(tied["reference"]["selected"], 0)
        self.assertFalse(tied["strict_bound"])
        self.assertTrue(tied["changed"])
        boundary = margin_row(torch.tensor([0., 2.]), torch.tensor([1., 1.]))
        self.assertFalse(boundary["strict_bound"])
        self.assertTrue(boundary["changed"])

    def test_alignment_and_difference(self):
        baseline = dict(rows={4: dict(history="a"), 5: dict(history="b")},
                        scores={4: torch.tensor([1., 0.]), 5: torch.tensor([1., 0.])})
        candidate = dict(rows={4: dict(history="different"), 5: dict(history="b")},
                         scores={4: torch.tensor([0., 10.]), 5: torch.tensor([2., 0.])})
        rows = aligned_margins(baseline, candidate)
        self.assertEqual([row["position"] for row in rows], [5])
        self.assertEqual(rows[0]["error"]["relative_linf"], 1)
        with self.assertRaisesRegex(ValueError, "same aligned shape"):
            difference(torch.zeros(1), torch.zeros(2))

    def test_backend_failure_and_admission_are_distinct(self):
        self.assertEqual(backend_status({"error": "No available kernel. Aborting execution."}),
                         "unavailable_for_request")
        self.assertEqual(backend_status({"load_admission": "insufficient_memory"}), "load_rejected")
        self.assertEqual(backend_status({"load_admission": "feasible_estimate",
                                         "replay": {"status": "measured"}}), "measured")

    def test_earliest_diff_uses_forward_order(self):
        value = torch.tensor([[1., 2.]])
        reference = {name: (value, [1, 1, 2]) for name in ("norm", "q_proj", "attention")}
        candidate = dict(reference, q_proj=(value + 1, [1, 5, 2]), attention=(value + 2, [1, 5, 2]))
        self.assertEqual(earliest_difference(compare_capture(reference, candidate)), "q_proj")
        self.assertIsNone(earliest_difference(compare_capture(reference, reference)))

    def test_historical_qwen_manifest_preserved(self):
        archive = Path("experiments/phase10/qwen25-v2/manifest.json")
        observed = sha256(archive.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        self.assertEqual(observed, "0a122e9784add31f75e1baf6d4edd68db97042bd51f89258c142dbade3ff4724")

    def test_bounded_hooks_and_retained_crop(self):
        base = tiny_adapter(context_window=32)
        config = Qwen2Config(vocab_size=7, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             max_position_embeddings=32)
        with torch.random.fork_rng():
            torch.manual_seed(2)
            target = ModelAdapter(Qwen2ForCausalLM(config), base.tokenizer, "fixture")
        result = width_case(target, [2, 3, 2], [3, 2, 3, 2, 3], 5)
        self.assertEqual(result["crop_change"]["differing"], 0)
        self.assertEqual(result["cursor"], dict(committed=5, resident=5))
        self.assertTrue(result["rows"])
        self.assertTrue(all(value.shape[0] == 1 and shape[1] == 5
                            for value, shape in result["rows"].values()))
        self.assertFalse(any(module._forward_hooks for module in target.model.modules()))


if __name__ == "__main__":
    unittest.main()
