import unittest

import torch

from benchmarks.long_context.memory import Layer, inventory
from benchmarks.phase10_4 import occupied_crossover, positions, ratios


class CacheDominanceTests(unittest.TestCase):
    def test_strict_crossover_for_batched_smol(self):
        shape = (Layer(3, 64),)*30
        self.assertIsNone(occupied_crossover(shape, 269030016, 8192))
        self.assertEqual(occupied_crossover(shape, 269030016, 8192, batch=32), 365)
        self.assertEqual(occupied_crossover((Layer(1, 1),), 16, 10), 5)

    def test_saturating_hybrid_geometry(self):
        layers = (Layer(3, 2, 2), Layer(1, 2))
        self.assertEqual(occupied_crossover(layers, 64, 10), 3)
        self.assertIsNone(occupied_crossover((Layer(1, 2, 4),), 32, 100))
        with self.assertRaises(ValueError):
            occupied_crossover(layers, 0, 8)

    def test_alias_backing_is_deduplicated_and_capacity_capped(self):
        t = torch.zeros(24)
        measured = inventory([(t[:2],t[1:4])])["devices"]
        self.assertEqual(measured["cpu"]["storage"], 96)
        row = ratios({"cpu":{"storage":32}, "cuda:0":{"storage":1}}, measured, 12)["cpu"]
        self.assertEqual(row["backing_ratio"], 3)
        self.assertEqual(row["occupied_ratio"], .375)
        self.assertEqual(ratios({"cuda:0":{"storage":1}}, measured,12), {})
        self.assertEqual(ratios({"cpu":{"storage":0}}, measured,12), {})

    def test_positions_preserve_absolute_chunk_boundary(self):
        self.assertEqual(positions(128, 3, "cpu").tolist(), [[128,129,130]])
