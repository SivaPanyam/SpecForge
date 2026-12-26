"""Offline invariants for the final closure ledger."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks.phase10_3_final import PLAN, cells, record
from benchmarks.phase10_3_final_export import aggregate, summarize, timing_arms


class ClosureTests(unittest.TestCase):
    def test_counterbalanced_unique_grid(self):
        plan = json.loads(PLAN.read_bytes())
        rows = list(cells(plan))
        self.assertEqual(len(rows), 60)
        self.assertEqual(len({tuple(row[:3]) for row in rows}), 60)
        for length in plan["lengths"]:
            subset = [row[3][0] for row in rows if row[0] == length]
            self.assertEqual([subset.count(name) for name in plan["methods"]], [5, 5, 5])

    def test_resume_preserves_completed_and_interrupted_evidence(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "cell.started").write_text("old", encoding="utf-8")
            (root / "cell.partial").write_text("partial", encoding="utf-8")
            record(root, "cell", lambda: {"measured": 1})
            record(root, "cell", lambda: self.fail("overwrites completed evidence"))
            self.assertEqual(json.loads((root / "cell.json").read_bytes()), {"measured": 1})
            self.assertEqual((root / "cell.interrupted-1").read_text(), "old")
            self.assertEqual((root / "cell.partial-1").read_text(), "partial")

    def test_duplicate_plan_is_rejected_before_aggregation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = json.loads(PLAN.read_bytes())
            manifest["sources"] *= 2
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                aggregate(root, root)

    def test_paired_statistics_retain_incorrect_runs(self):
        rows = []
        for index, seconds in enumerate((1.0, 10.0, 20.0)):
            memory = dict(peak_allocated_bytes=1, peak_reserved_bytes=2,
                          process_peak_rss_bytes=3, free_vram_bytes=4)
            rows.append(dict(duration=seconds, ttft=0.1, decode=seconds, forward_count=2,
                             widths=[256, 5], parity={"exact": index != 0, "first_mismatch": 0},
                             memory_before=memory, memory_after=memory, logical_cache_bytes=5))
        report = summarize(rows, [9.0, 0.2, 0.4], [0.2, 0.4], 128)
        self.assertEqual(report["paired"], 0.4)
        self.assertEqual(report["exact"], 2)
        self.assertAlmostEqual(report["qualified_paired"], 0.3)
        arm = timing_arms({"cached": {"output": [1], "pending_token": 1, "widths": [256, 1]}})["cached"]
        self.assertNotIn("output", arm)
        self.assertNotIn("pending_token", arm)
        self.assertIn("output_sha256", arm)
