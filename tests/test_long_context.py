"""Offline checks for the Phase 10 research harness."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from benchmarks.long_context.analysis import summarize
from benchmarks.long_context.config import Ledger, digest, model_profile, prefix, prompt_source, write_new
from benchmarks.long_context.diagnostics import aligned, parity, trace
from benchmarks.long_context.memory import Layer, compare_tensors, crossover, feasibility, geometry, inventory, payload
from benchmarks.long_context.runner import TailSchedule, methods
from benchmarks.phase7_diagnose import ArchivedBlockAdaptiveEngine
from specforge.adaptive import AdaptiveEngine
from specforge.generation import GenerationConfig
from test_autoregression import tiny_adapter


class MemoryTests(unittest.TestCase):
    def test_gqa_and_mha(self):
        cfg = SimpleNamespace(num_attention_heads=8, hidden_size=512, num_hidden_layers=4)
        self.assertEqual(payload(geometry(cfg), 32), 262144)
        cfg.num_key_value_heads = 2
        self.assertEqual(payload(geometry(cfg), 32, batch=2, itemsize=4), 262144)
        cfg.num_key_value_heads = 3
        with self.assertRaises(ValueError):
            geometry(cfg)

    def test_layer_specific_windows(self):
        self.assertEqual(payload([Layer(2, 4), Layer(4, 8, 2)], 8), 512)

    def test_llama_reference_and_crossover(self):
        root = Path(__file__).resolve().parents[1]
        cfg = json.loads((root / "experiments/phase10/model-profiles/llama-3.1-8b.json").read_bytes())
        layer = [Layer(cfg["kv_heads"], cfg["head_dim"])] * cfg["layers"]
        self.assertEqual(payload(layer, 1), 131072)
        self.assertEqual(payload(layer, cfg["configured_context"]), 16 << 30)
        self.assertEqual(crossover(cfg["approximate_weight_bytes"], payload(layer, 1)), 37385)
        self.assertIsNone(cfg["validated_context"])

    def test_unique_storage(self):
        array = torch.zeros(20, dtype=torch.float16)
        measured = inventory([(array[:6], array[6:12]), (array.clone(),)])
        self.assertEqual(measured["devices"]["cpu"], {"logical":64, "storage":80})
        self.assertEqual(measured["layers"][0][1]["unique"], 0)

    def test_admission_and_context(self):
        self.assertEqual(feasibility(32, 32, 1, {"cpu": (999, 100)}, 32), "unsupported_context")
        self.assertEqual(feasibility(32, 16, 8, {"cpu": (109, 100)}, 10), "insufficient_memory")
        self.assertEqual(feasibility(32, 16, 8, {"cpu": (110, 100)}, 10), "feasible_estimate")
        self.assertEqual(feasibility(32, 16, 8, {"cpu": (None, 100)}, 10), "unknown_feasibility")
        self.assertEqual(feasibility(32, 16, 8, {"cuda": (60, 100)}, 10,
                                     alternative="requires_offloading"), "requires_offloading")

    def test_chunked_difference(self):
        a = torch.arange(10)
        b = a.clone()
        b[1], b[9] = 3, 60
        self.assertEqual(compare_tensors(a,b,chunk=1,cap=4),
                         {"max_abs":2,"mean_abs":.5,"differing":1,"count":4})


class ManifestTests(unittest.TestCase):
    def test_resume_and_missing_artifact(self):
        with TemporaryDirectory() as directory:
            config = dict(cases=[dict(requested_input=4, effective_input=None, budget=16, token_sha=None)],
                          repetitions=3, provenance={"source":"fixture"})
            run = Ledger(directory, config)
            path = run.begin("4-16-0")
            write_new(path, dict(experiment_id=run.id, cell="4-16-0", case=config["cases"][0],
                                 status="unsupported_context"))
            self.assertIsNotNone(run.begin("4-16-1"))
            resumed = Ledger(directory, config)
            self.assertEqual(run.id, resumed.id)
            self.assertEqual(digest({"a":1,"b":2}), digest({"b":2,"a":1}))
            self.assertIsNone(resumed.begin("4-16-0"))
            self.assertIsNone(resumed.begin("4-16-1"))
            statuses = summarize(run.directory)["status_counts"]
            self.assertEqual(statuses, {"unsupported_context":1, "incomplete":1, "missing":1})
            with self.assertRaises(FileExistsError):
                write_new(path, {})
            self.assertEqual(json.loads(path.read_bytes())["status"], "unsupported_context")

    def test_prompt_hash_and_prefix(self):
        adapter = tiny_adapter()
        from dataclasses import replace
        adapter.metadata = replace(adapter.metadata, revision="a"*40)
        data = b"abababab"
        with TemporaryDirectory() as directory:
            path = Path(directory)/"prompt.txt"
            path.write_bytes(data)
            sha = sha256(data).hexdigest()
            one = prompt_source(adapter, path, sha, "code", "fixture", "Apache-2.0")
            self.assertEqual(one, prompt_source(adapter, path, sha, "code", "fixture", "Apache-2.0"))
            self.assertEqual(prefix(one[0],2,1,8), prefix(one[0],4,1,8)[:2])
            with self.assertRaises(ValueError):
                prefix(one[0],8,1,8)
            with self.assertRaises(ValueError):
                prompt_source(adapter, path, "invalid", "code", "fixture", "Apache-2.0")

    def test_model_profile_pin(self):
        from dataclasses import replace
        adapter = tiny_adapter()
        with self.assertRaises(ValueError):
            model_profile(adapter, "fixture")
        adapter.metadata = replace(adapter.metadata, revision="a"*40)
        profile = model_profile(adapter, "fixture")
        self.assertIsNone(profile["validated_context"])
        self.assertEqual(profile["revision"], "a"*40)
        self.assertGreater(profile["weight_storage"]["cpu"]["storage"], 0)


class DiagnosticTests(unittest.TestCase):
    def test_token_parity_and_length_mismatch(self):
        self.assertTrue(parity([1],[1],8)["exact"])
        self.assertEqual(parity([1,2],[1,4],8)["absolute_position"], 9)
        self.assertEqual(parity([1,2],[1],8)["first_mismatch"], 1)

    def test_mismatched_history_is_excluded(self):
        ref = dict(rows={1:{"history":"a"}},samples={})
        candidate = dict(rows={1:{"history":"b"}},samples={})
        self.assertEqual(aligned(ref,candidate)["history_mismatches_excluded"],1)

    def test_paths_and_bounded_samples(self):
        adapter = tiny_adapter()
        cfg = GenerationConfig(cache_mode="cached", max_new_tokens=4, eos_token_ids=(), profile=True)
        tokens = tuple(adapter.encode("aba"))
        runners = methods(adapter, cfg, tokens, 1, 2, TailSchedule())
        base, ref = trace(runners["cached"], len(tokens), 2, 3)
        fixed, current = trace(runners["canonical_adaptive"], len(tokens), 2, 3)
        _, mixed = trace(runners["experimental_mixed_width"], len(tokens), 2, 3)
        self.assertEqual(base, fixed)
        self.assertEqual([row["width"] for row in current["forwards"][1:]], [1]*3)
        self.assertTrue(any(row["width"] > 1 for row in mixed["forwards"][1:]))
        self.assertIsNone(aligned(ref,current)["first_sampled_difference"])
        self.assertLessEqual(len(current["rows"]),2)
        self.assertTrue(all(tensor.numel() <= 3 for row in current["samples"].values() for tensor in row))
        self.assertTrue(AdaptiveEngine(adapter)._canonical_target(cfg))
        self.assertFalse(ArchivedBlockAdaptiveEngine(adapter)._canonical_target(cfg))
