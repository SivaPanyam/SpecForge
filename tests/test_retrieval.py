from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_autoregression import tiny_adapter
from specforge.generation import AutoregressiveEngine, GenerationConfig
from specforge.retrieval import RetrievalEngine, build_trie
from specforge.retrieval_index import Candidate, CorpusDocument, IndexConfig, SuffixIndex
from specforge.speculative import GenerationCancelled


def doc(identifier, text, split="build"):
    return CorpusDocument(identifier, "offline fixture", "v1", "CC0-1.0", split, text)


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = tiny_adapter()
        cls.adapter.metadata = replace(cls.adapter.metadata, revision="a" * 40)
        cls.baseline = AutoregressiveEngine(cls.adapter)

    def index(self, *documents, **options):
        return SuffixIndex.build(self.adapter, documents, **options)

    def test_longest_suffix_boundary_and_lookup_caps(self):
        index = self.index(doc("a", "aab"), doc("b", "bb"), doc("c", "baa"))
        match = index.retrieve((3, 2, 2), 4)
        self.assertEqual(match.suffix_length, 2)
        self.assertEqual(match.candidates, (Candidate((3,), 1, (("a", 2),)),))
        self.assertEqual(index.retrieve((6,), 1).reason, "miss")
        self.assertEqual(index.retrieve((2,), 1, timeout_ms=0).reason, "timeout")
        self.assertLessEqual(len(index.retrieve((2,), 1, occurrence_limit=1).candidates), 1)

    def test_round_trip_order_checksum_and_limits(self):
        with tempfile.TemporaryDirectory() as directory:
            left, right = (Path(directory) / name for name in ("a.sfi", "b.sfi"))
            rows = (doc("a", "aab"), doc("b", "bbb"))
            self.index(*rows).save(left)
            self.index(*reversed(rows)).save(right)
            self.assertEqual(left.read_bytes(), right.read_bytes())
            loaded = SuffixIndex.load(left)
            result = loaded.retrieve((2,), 2)
            original = self.index(*rows).retrieve((2,), 2)
            self.assertEqual(replace(result, seconds=0.), replace(original, seconds=0.))
            self.assertGreater(result.occurrences_inspected, 0)
            self.assertEqual(result.index_id, loaded.manifest()["corpus_sha256"])
            with self.assertRaises(ValueError):
                SuffixIndex.load(left, memory_bytes=1)
            data = bytearray(left.read_bytes())
            data[-33] ^= 1
            left.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "checksum"):
                SuffixIndex.load(left)
            with self.assertRaisesRegex(ValueError, "budget"):
                self.index(*rows, config=IndexConfig(max_tokens=2))

    def test_holdout_dedup_and_compatibility(self):
        source = doc("a", "aab")
        index = self.index(source, doc("b", "bab"), doc("c", "aab", "test"))
        manifest = index.manifest()
        self.assertIn("excluded", manifest["documents"][0])
        self.assertNotIn("end", manifest["documents"][2])
        with self.assertRaises(ValueError):
            self.index(source, kind="external")
        other = tiny_adapter()
        other.metadata = replace(other.metadata, revision="b" * 40)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            RetrievalEngine(other, index)

    def test_trie_caps_and_stable_ancestor_membership(self):
        candidates = (Candidate((2, 3, 3), 4, ()), Candidate((2, 2), 5, ()))
        self.assertEqual(build_trie(candidates, 2), {(2,), (2, 2)})
        self.assertEqual(build_trie(candidates, 4), {(2,), (2, 2), (2, 3), (2, 3, 3)})

    def test_greedy_streaming_and_cache_boundaries(self):
        index = self.index(doc("a", "aaaaaaaaaa"), doc("b", "ababababab"), doc("c", "aabbaabb"))
        config = GenerationConfig(max_new_tokens=7, eos_token_ids=(), cache_mode="cached", profile=True)
        for prefix in ((2,), (2, 3), (6,), (2,) * 15):
            baseline = self.baseline.generate_ids(prefix, config)
            for strategy in ("linear", "tree-reference"):
                with self.subTest(prefix=prefix, strategy=strategy):
                    engine = RetrievalEngine(self.adapter, index, strategy=strategy)
                    events = list(engine.stream_ids(prefix, config))
                    result = events[-1].final
                    self.assertEqual(result.generated_token_ids, baseline.generated_token_ids)
                    self.assertEqual(result.termination, baseline.termination)
                    self.assertEqual("".join(event.text_delta for event in events), baseline.text)
                    boundary = len(prefix)
                    for round in result.rounds:
                        self.assertEqual(round.cache.resident, boundary + round.accepted)
                        boundary += round.committed
                        self.assertEqual(round.cache.committed, boundary)
                        self.assertIn(round.cache.pending, (0, 1))

    def test_stochastic_uses_same_target_draws(self):
        index = self.index(doc("a", "ababababab"))
        config = GenerationConfig(max_new_tokens=5, cache_mode="cached", do_sample=True,
                                  top_k=5, top_p=.8, seed=543, eos_token_ids=())
        baseline = self.baseline.generate_ids((2,), config)
        with patch.object(index, "retrieve", side_effect=AssertionError("retrieval was called")):
            result = RetrievalEngine(self.adapter, index).generate_ids((2,), config)
        self.assertEqual(result.generated_token_ids, baseline.generated_token_ids)
        self.assertEqual(result.cache_mode, "cached")
        self.assertIsNotNone(result.fallback_reason)

    def test_eos_and_cancellation_leave_next_request_usable(self):
        index = self.index(doc("a", "aaaaaaaaaa"), doc("b", "ababababab"))
        config = GenerationConfig(max_new_tokens=7, eos_token_ids=(2, 3, 0, 1, 4, 5, 6))
        engine = RetrievalEngine(self.adapter, index)
        cancelled = False
        events = engine.stream_ids((2,), config, cancelled=lambda: cancelled)
        self.assertIsNotNone(next(events).token_id)
        cancelled = True
        with self.assertRaises(GenerationCancelled):
            next(events)
        result = engine.generate_ids((2,), config)
        self.assertEqual(len(result.generated_token_ids), 1)
        self.assertEqual(result.termination, "eos")


    def test_scripted_mismatch_and_bonus_at_all_offsets(self):
        original = self.adapter.model.forward
        index = self.index(doc("a", "aaaaaaaaaa"), doc("b", "abbb"))
        config = GenerationConfig(max_new_tokens=5, eos_token_ids=(), cache_mode="cached")
        for mismatch in (0, 1, 3, 4):
            def scripted(**kwargs):
                output = original(**kwargs)
                output.logits.fill_(-20)
                for row, absolute in enumerate(kwargs["position_ids"][0].tolist()):
                    output.logits[0, row, 3 if absolute == mismatch else 2] = 20
                return output

            with self.subTest(mismatch=mismatch), patch.object(self.adapter.model, "forward", side_effect=scripted):
                reference = self.baseline.generate_ids((2,), config)
                result = RetrievalEngine(self.adapter, index).generate_ids((2,), config)
                self.assertEqual(result.generated_token_ids, reference.generated_token_ids)
                self.assertEqual(result.rounds[0].accepted, mismatch)
                self.assertEqual(result.rounds[0].committed, mismatch + 1)

    def test_frequency_ties_and_provenance(self):
        index = self.index(doc("a", "aab"), doc("b", "aac"), doc("c", "aaba"))
        match = index.retrieve((2, 2), 1)
        self.assertEqual([candidate.frequency for candidate in match.candidates], [2, 1])
        self.assertEqual(match.candidates[0].sources, (("a", 2), ("c", 2)))
        tied = self.index(doc("a", "aab"), doc("b", "aac")).retrieve((2, 2), 1)
        self.assertEqual([candidate.tokens for candidate in tied.candidates], [(1,), (3,)])

    def test_branch_local_attention_and_exception_cleanup(self):
        original = self.adapter.model.forward
        index = self.index(doc("a", "aabbb"), doc("b", "aaabab"))
        config = GenerationConfig(max_new_tokens=4, eos_token_ids=(), cache_mode="cached")
        engine = RetrievalEngine(self.adapter, index, strategy="tree-reference")
        blocks = []
        def observe(**kwargs):
            ids = kwargs["input_ids"][0].tolist()
            positions = kwargs["position_ids"][0].tolist()
            self.assertEqual(kwargs["attention_mask"].tolist(), [[1] * (positions[-1] + 1)])
            blocks.append((positions[0], ids))
            return original(**kwargs)

        with patch.object(self.adapter.model, "forward", side_effect=observe):
            result = engine.generate_ids((2, 2), config)
        self.assertIn((2, [3, 3, 3]), blocks)
        self.assertIn((2, [2, 3, 2, 3]), blocks)
        def fail(**kwargs):
            if kwargs["position_ids"][0, 0] > 0:
                raise RuntimeError("injected branch failure")
            return original(**kwargs)

        with patch.object(self.adapter.model, "forward", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "injected"):
                engine.generate_ids((2, 2), config)
        self.assertEqual(engine.generate_ids((2, 2), config).generated_token_ids, result.generated_token_ids)

    def test_cli_index_and_retrieval_only_load(self):
        import contextlib
        import io
        import json
        from specforge.__main__ import main

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.adapter.tokenizer.save_pretrained(root)
            self.adapter.model.config.save_pretrained(root)
            source, index_path = root / "corpus.json", root / "test.sfi"
            source.write_text(json.dumps({"kind": "synthetic", "documents": [vars(doc("a", "aaaaa"))]}),
                              encoding="utf-8")
            for args in (
                ["index", "build", "--model", str(root), "--revision", "a" * 40,
                 "--input", str(source), "--output", str(index_path)],
                ["index", "inspect", "--path", str(index_path)],
            ):
                with patch("sys.argv", ["specforge", *args]), contextlib.redirect_stdout(io.StringIO()) as output:
                    with patch("specforge.model.load_model", side_effect=AssertionError("weights loaded")):
                        self.assertEqual(main(), 0)
                    self.assertEqual(json.loads(output.getvalue())["token_count"], 5)
            args = ["generate", "--prompt", "a", "--model", str(root), "--revision", "a" * 40,
                    "--cache-mode", "retrieval", "--index-path", str(index_path), "--max-new-tokens", "2"]
            with patch("sys.argv", ["specforge", *args]), contextlib.redirect_stdout(io.StringIO()):
                with patch("specforge.model.load_model", return_value=self.adapter) as loader:
                    self.assertEqual(main(), 0)
                    loader.assert_called_once()

    def test_benchmark_measurement_schema(self):
        from benchmarks.phase5_retrieval import measure, summarize

        config = GenerationConfig(max_new_tokens=2, eos_token_ids=(), profile=True)
        engine = RetrievalEngine(self.adapter, self.index(doc("a", "aaaaa")))
        _, row = measure(engine, (2,), config, self.adapter.device)
        self.assertEqual(row["tokens"], 2)
        self.assertIn("process_rss_bytes", row["memory"])
        row.update(arm="B2-4", parity=True, paired_speedup=1.)
        summary = summarize([row])["B2-4"]
        self.assertEqual(summary["parity"], 1)
        self.assertGreaterEqual(summary["median_lookup_ms"], 0)
