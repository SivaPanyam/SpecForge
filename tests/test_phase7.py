"""Protocol, correctness-gate and statistical tests for the Phase 7 artifacts."""
import json
from pathlib import Path
import tempfile
import unittest

from test_autoregression import tiny_adapter
from specforge.retrieval_index import CorpusDocument, SuffixIndex
from benchmarks.phase7_analysis import calibration_errors, interval, oracle_rows, paired_rows, summary_for
from benchmarks.phase7_design import book_body, digest, json_bytes, validate_manifest
from benchmarks.phase7_figures import make_figures
from benchmarks.phase7_run import block_id, checkpoint, match_rows, order_for


def method(seconds, output=(2, 3), *, allocation=99):
    return dict(seconds=seconds, output=list(output), tokens=len(output), ttft=seconds / 2,
                memory=dict(peak_allocated_bytes=allocation, peak_reserved_bytes=100, process_rss_bytes=500),
                selection={})


def design():
    ids = [2, 3]
    case = dict(id="case", split="test", source="book", context=2, budget=2, condition="external",
                arms=["B0", "B7"], eos=False, hash=digest(json_bytes(ids)))
    manifest = dict(version=1, cases=[case], sources={"book": {"split": "test"}},
                    methods={"B0": "cached", "B7": "linear"}, repetitions=2,
                    resamples=50, bootstrap_seed=8)
    return manifest, {"case": ids}


class Phase7Tests(unittest.TestCase):
    def test_edition_boundaries_and_byte_hash(self):
        book = b"Before\n*** START OF THE PROJECT GUTENBERG EBOOK Example ***\nContent\n" \
               b"*** END OF THE PROJECT GUTENBERG EBOOK Example ***\nAfter"
        self.assertEqual(book_body(book), "Content")
        self.assertEqual(len(digest(book)), 64)
        self.assertNotEqual(digest(book), digest(book + b"\n"))
        with self.assertRaises(ValueError):
            book_body(b"unmarked")

    def test_manifest_uses_exact_tokens_and_source_split(self):
        manifest, prompts = design()
        validate_manifest(manifest, prompts)
        with self.assertRaisesRegex(ValueError, "token content"):
            validate_manifest(manifest, {"case": [2, 2]})
        manifest["sources"]["book"]["split"] = "calibration"
        with self.assertRaisesRegex(ValueError, "provenance"):
            validate_manifest(manifest, prompts)

    def test_duplicate_ids_and_invalid_arms_are_rejected(self):
        manifest, prompts = design()
        manifest["cases"].append(dict(manifest["cases"][0]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_manifest(manifest, prompts)
        manifest["cases"].pop()
        manifest["cases"][0]["arms"] = ["B7", "B7"]
        with self.assertRaisesRegex(ValueError, "arm"):
            validate_manifest(manifest, prompts)

    def test_external_contamination_screen_excludes_heldout_overlap(self):
        adapter = tiny_adapter()
        from dataclasses import replace
        adapter.metadata = replace(adapter.metadata, revision="a" * 40)
        docs = [CorpusDocument(name, "fixture", "v1", "MIT", split, text)
                for name, split, text in (("copy", "build", "a a b a a b a a b"),
                                          ("answers", "test", "a a b a a b a a b"),
                                          ("validate", "validation", "b b b"),
                                          ("independent", "build", "a a a"))]
        rows = SuffixIndex.build(adapter, docs, kind="external").manifest()["documents"]
        self.assertIn("excluded", next(row for row in rows if row["id"] == "copy"))
        self.assertNotIn("end", next(row for row in rows if row["id"] == "answers"))

    def test_deterministic_arm_order_and_unique_repetition_ids(self):
        arms = ["B10", "B0", "B7", "B11"]
        self.assertEqual(order_for("c", arms, 2, 9), order_for("c", reversed(arms), 2, 9))
        self.assertEqual(set(order_for("c", arms, 2, 9)), set(arms))
        self.assertEqual(len({block_id({"id": "c"}, repeat) for repeat in range(-1, 5)}), 6)

    def test_atomic_checkpoint_never_overwrites(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "case.json"
            checkpoint(path, {"data": 1})
            with self.assertRaises(FileExistsError):
                checkpoint(path, {"data": 2})
            self.assertEqual(json.loads(path.read_bytes()), {"data": 1})
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_parity_gate_keeps_mismatches_budget_failures_and_errors(self):
        rows = {"B0": method(2), "B7": method(1), "wrong": method(.1, (2, 2)),
                "failed": {"error": "fixture"}, "memory": method(.1, allocation=101),
                "nonfinite": method(float("inf"))}
        match_rows(rows, 2, False, 100)
        self.assertEqual(rows["B7"]["speedup"], 2.)
        self.assertEqual(rows["wrong"]["first_mismatch"], 1)
        self.assertTrue(all(not rows[key]["valid"] for key in ("wrong", "failed", "memory", "nonfinite")))
        short = {"B0": method(2, (3,)), "B7": method(1, (3,))}
        match_rows(short, 2, False, 100)
        self.assertFalse(short["B7"]["valid"])
        match_rows(short, 2, True, 100)
        self.assertTrue(short["B7"]["valid"])

    def test_missing_and_misaligned_pairs(self):
        manifest, _ = design()
        case = manifest["cases"][0]
        rows = {"B0": method(2), "B7": method(1)}
        match_rows(rows, 2, False, 100)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            checkpoint(directory / "case--00.json", dict(manifest="m", case=case, repeat=0, rows=rows))
            paired, missing = paired_rows(directory, manifest, "m")
            self.assertEqual(missing, ["case--01"])
            self.assertEqual(paired[1]["delta"], -1.)
            summarized = summary_for([paired[1]], manifest)
            self.assertIsNone(summarized["interval"])
            self.assertEqual(summarized["tps"], 2.)
            self.assertEqual(summarized["arithmetic"], summarized["geometric"])
            with self.assertRaisesRegex(ValueError, "misaligned"):
                paired_rows(directory, manifest, "different")

    def test_cluster_bootstrap_and_one_source_limit(self):
        clusters = {"one": [1.] * 5, "two": [3.] * 5}
        self.assertEqual(interval(clusters, seed=11, draws=500), [1., 3.])
        self.assertEqual(interval(clusters, seed=11, draws=500),
                         interval(dict(reversed(list(clusters.items()))), seed=11, draws=500))
        self.assertIsNone(interval({"only": [1., 3., 5.]}))
        self.assertIsNone(interval({}))

    def test_oracle_regret_and_unexecuted_summary(self):
        family = []
        for arm, elapsed in (("B0", 2.), ("B7", 1.), ("B10", 1.5), ("B11", .9)):
            family.append(dict(method(elapsed), block="b", source="s", valid=True, arm=arm, switches=0))
        row, = oracle_rows(family)
        self.assertEqual(row["fastest"], "B7")
        self.assertEqual(row["B10-regret"], .5)
        self.assertTrue(row["missed_retrieval"])
        self.assertLess(row["B11-regret"], 0)
        self.assertEqual(summary_for([], {})["pairs"], 0)

    def test_calibration_error_sign_and_groups(self):
        pred = dict(context=32, budget=16, arm=["cached", 0], actual=.08, predicted=.1, switched=False)
        summary = calibration_errors([dict(arm="B10", valid=True, context=32, budget=16, predictions=[pred])])
        self.assertAlmostEqual(summary["all"]["median_absolute_ms"], 20.)
        self.assertAlmostEqual(summary["strategy:cached"]["signed_bias_ms"], 20.)
        self.assertAlmostEqual(summary["switched:False"]["median_absolute_relative"], .25)

    def test_figures_require_measured_correctness_gated_records(self):
        manifest, _ = design()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "manifest.json").write_bytes(json_bytes(manifest))
            output = directory / "figures"
            with self.assertRaisesRegex(ValueError, "measured, valid"):
                make_figures(directory, output)
            self.assertFalse(output.exists())

    def test_v2_timing_gate_requires_every_arm_of_every_parity_block(self):
        from benchmarks.phase7_v2 import require_parity

        manifest, _ = design()
        case = manifest["cases"][0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "raw").mkdir()
            manifest_bytes = json_bytes(manifest)
            (path / "manifest.json").write_bytes(manifest_bytes)
            sha = digest(manifest_bytes)
            (path / "raw/ledger.json").write_bytes(json_bytes(dict(
                manifest=sha, missing=[], invalid_arm_records=0, completed=["case--00"]
            )))
            block = dict(manifest=sha, case=case, repeat=0, rows={"B0": {"valid": True}})
            (path / "raw/case--00.json").write_bytes(json_bytes(block))
            with self.assertRaisesRegex(ValueError, "invalid parity block"):
                require_parity(path, manifest)
            block["rows"]["B7"] = {"valid": True}
            (path / "raw/case--00.json").write_bytes(json_bytes(block))
            self.assertEqual(require_parity(path, manifest), sha)
