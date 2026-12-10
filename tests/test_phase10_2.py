"""Offline regressions for the frozen Phase 10.2 protocol and reporting."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from benchmarks.long_context.diagnostics import aligned, relative_stats
from benchmarks.long_context.phase10_2 import BUDGET, LENGTHS, frozen_grid
from benchmarks.long_context.report10_2 import canonical, read_results, summarize


class ControlledGridTests(unittest.TestCase):
    def test_length_major_grid_has_independent_sources_and_three_repeats(self):
        grid = frozen_grid()
        self.assertEqual(len(grid), 45)
        self.assertEqual(grid, frozen_grid())
        self.assertEqual([cell["input"] for cell in grid], sorted(cell["input"] for cell in grid))
        self.assertEqual({cell["input"] for cell in grid}, set(LENGTHS))
        self.assertTrue(all(cell["budget"] == BUDGET for cell in grid))
        self.assertEqual(len({cell["source"] for cell in grid}), 5)
        self.assertEqual(len({(c["input"],c["source"],c["repetition"]) for c in grid}),45)
        self.assertEqual(sum(c["diagnostic_rows"] > 0 for c in grid), 15)

    def test_scaled_relative_difference_and_zero_baseline(self):
        base = torch.tensor([[2., -4.], [0., 0.]])
        candidate = torch.tensor([[3., -4.], [2., 0.]])
        stats = relative_stats(base, candidate)
        self.assertEqual(stats[0], dict(max_abs=1, relative_linf=.25, mean_abs=.5, differing=1, count=2))
        self.assertIsNone(stats[1]["relative_linf"])

    def test_full_logits_detect_non_top_two_change_and_exclude_wrong_history(self):
        keys = torch.zeros(2, 4)
        a = dict(history="aligned", margin=1., top_ids=[0,1], top_logits=[3.,2.])
        ref = dict(rows={4:a,5:a}, samples={4:keys},
                   scores={4:torch.tensor([3.,2.,1.])})
        candidate = dict(rows={4:a,5:dict(a,history="different")}, samples={4:keys},
                         scores={4:torch.tensor([3.,2.,0.])})
        report = aligned(ref,candidate)
        self.assertEqual(report["first_full_logit_difference"],4)
        self.assertIsNone(report["first_sampled_kv_difference"])
        self.assertEqual(report["history_mismatches_excluded"],1)

    def test_missing_incomplete_and_rejected_cells_remain_visible(self):
        grid = [dict(source=s,input=8064,budget=128,repetition=0) for s in ("natural","code","technical")]
        cfg = dict(grid=grid, sources={s:{"nested":{"8064":s}} for s in ("natural","code","technical")})
        identity = sha256(canonical(cfg)).hexdigest()
        with TemporaryDirectory() as root:
            directory = Path(root)/identity
            directory.mkdir()
            (directory/"manifest.json").write_bytes(canonical(dict(cfg,experiment_id=identity)))
            (directory/"8064-128-0.started").touch()
            path = directory/"8064-128-1.json"
            record = dict(experiment_id=identity,cell="8064-128-1",case=grid[1],prompt_sha256="code",
                          status="rejected",admission={"status":"insufficient_memory"})
            path.write_bytes(canonical(record))
            _, cells, rows = read_results(directory)
            self.assertEqual(summarize(cells,rows)["status_counts"],
                             dict(missing=1,incomplete=1,rejected=1))
            recovery = dict(record, status="failed", failed_method="experimental_mixed_width",
                            methods={"cached":{"memory_after":{"free_vram_bytes":0}}})
            (directory/"8064-128-1001.json").write_bytes(canonical(recovery))
            _, attempts, metrics = read_results(directory)
            self.assertEqual(attempts[1]["status"], "rejected")
            self.assertEqual(attempts[1]["recovery"]["status"], "failed")
            self.assertEqual(metrics, [])
            self.assertEqual(summarize(attempts,metrics)["status_counts"]["failed"],1)
            record["prompt_sha256"] = "bad"
            path.write_text(json.dumps(record),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"frozen case"):
                read_results(directory)
