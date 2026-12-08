"""Check paired experiment records using a tiny local Transformers fixture."""

from random import Random
import unittest

from benchmarks.phase2_profile import reference_check, run_case, summarize
from specforge.generation import AutoregressiveEngine
from test_autoregression import tiny_adapter


class PhaseTwoProfileTests(unittest.TestCase):
    def test_real_reference_harness_with_tiny_checkpoint(self):
        report = reference_check(AutoregressiveEngine(tiny_adapter()), "aba")
        self.assertTrue(report["cache_modes_equal"])
        for method in report["methods"].values():
            self.assertEqual(method["generated_ids"], method["transformers_ids"])

    def test_paired_records_and_cache_payload(self):
        engine = AutoregressiveEngine(tiny_adapter())
        case = run_case(engine, (2, 3), 3, warmups=1, repetitions=2, rng=Random(42))
        self.assertEqual(case["status"], "complete", case["errors"])
        self.assertEqual(len(case["orders"]), 3)
        self.assertEqual(len(case["runs"]), 4)
        self.assertEqual([run["forward_calls"] for run in case["runs"]], [3] * 4)
        for run in case["runs"]:
            self.assertIsNone(run["gpu_peak_allocated_bytes"])
            self.assertGreater(run["total_seconds"], 0)
            self.assertGreater(run["prefill_seconds"], 0)
            if run["method"] == "cached":
                self.assertEqual(run["input_positions_per_forward"], [2, 1, 1])
                self.assertEqual(run["cache_lengths"], [2, 3, 4])
                self.assertEqual(run["final_pending_tokens"], 1)
                self.assertEqual(run["theoretical_kv_bytes"], run["observed_kv_tensor_bytes"])
            else:
                self.assertEqual(run["input_positions_per_forward"], [2, 3, 4])
                self.assertIsNone(run["final_pending_tokens"])
        summary, = summarize([case])
        self.assertEqual(summary["observations_per_method"], 2)
        self.assertGreater(summary["paired_speedup_median"], 0)

    def test_workload_outside_context_is_unsupported(self):
        engine = AutoregressiveEngine(tiny_adapter())
        case = run_case(engine, (2,) * 16, 1, 0, 1, Random(42))
        self.assertEqual(case["status"], "unsupported")
        self.assertIn("context", case["errors"][0])
        self.assertEqual(case["runs"], [])
        self.assertEqual(summarize([case]), [])
