"""Offline cache lifecycle and matched reference tests."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from test_autoregression import tiny_adapter
from specforge.generation import AutoregressiveEngine, GenerationConfig
from specforge.kv_cache import CachePosition, RequestCache, kv_bytes


class CachedGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = tiny_adapter()
        cls.engine = AutoregressiveEngine(cls.adapter)

    def trace(self, model, tokens):
        original = model.forward
        choices = iter(tokens)
        calls = []

        def forward(**kwargs):
            cache = kwargs["past_key_values"]
            calls.append((kwargs["input_ids"].tolist()[0], kwargs["position_ids"].tolist()[0],
                          kwargs["attention_mask"].tolist()[0], cache.get_seq_length(), cache))
            self.assertTrue(kwargs["use_cache"])
            self.assertTrue(torch.is_inference_mode_enabled())
            output = original(**kwargs)
            output.logits.fill_(-10)
            output.logits[0, -1, next(choices)] = 10
            return output

        return calls, patch.object(model, "forward", side_effect=forward)

    def test_prefill_incremental_and_pending(self):
        calls, scripted = self.trace(self.adapter.model, [3, 4, 0])
        cfg = GenerationConfig(cache_mode="cached", max_new_tokens=8, profile=True)
        with scripted:
            events = list(self.engine.stream("aba", cfg))
        self.assertEqual([call[:4] for call in calls], [
            ([2, 3, 2], [0, 1, 2], [1, 1, 1], 0),
            ([3], [3], [1, 1, 1, 1], 3),
            ([4], [4], [1, 1, 1, 1, 1], 4),
        ])
        self.assertTrue(all(call[4] is calls[0][4] for call in calls))
        self.assertEqual([event.cache_position for event in events[:-1]], [
            CachePosition(4, 3), CachePosition(5, 4), CachePosition(6, 5),
        ])
        result = events[-1].final
        self.assertEqual(result.generated_token_ids, (3, 4, 0))
        self.assertEqual(result.termination, "eos")
        self.assertEqual(result.final_cache_position.pending, 1)
        self.assertEqual(result.final_cache_position.next_position, 5)
        self.assertEqual([step.cache_resident for step in result.forwards], [3, 4, 5])
        self.assertIsNotNone(result.prefill_seconds)
        self.assertIsNotNone(result.decode_seconds)
        self.assertEqual(result.cache_payload_bytes, kv_bytes(self.adapter.model, 5))

    def test_context_and_zero_budget(self):
        cases = [(1, 1, [0], "eos"), (14, 2, [3, 3], "max_new_tokens"),
                 (15, 8, [3], "context_window"), (16, 1, [], "context_window"),
                 (1, 0, [], "max_new_tokens")]
        for length, budget, outputs, reason in cases:
            with self.subTest(length=length, budget=budget):
                calls, scripted = self.trace(self.adapter.model, outputs)
                with scripted:
                    result = self.engine.generate_ids([2] * length, GenerationConfig(
                        cache_mode="cached", max_new_tokens=budget,
                    ))
                self.assertEqual(result.termination, reason)
                self.assertEqual(len(calls), len(outputs))
                if outputs:
                    self.assertEqual(result.final_cache_position, CachePosition(length + len(outputs),
                                                                               length + len(outputs) - 1))
                else:
                    self.assertIsNone(result.final_cache_position)
                    self.assertIsNone(result.prefill_seconds)
        with self.assertRaisesRegex(ValueError, "context"):
            self.engine.generate_ids([2] * 17, GenerationConfig(cache_mode="cached"))
        with self.assertRaisesRegex(ValueError, "at least one"):
            self.engine.generate_ids([], GenerationConfig(cache_mode="cached"))

    def test_requests_use_independent_caches_even_when_interleaved(self):
        objects = []

        def hook(_module, _args, kwargs):
            objects.append(kwargs["past_key_values"])

        cfg = GenerationConfig(cache_mode="cached", max_new_tokens=2, eos_token_ids=())
        with self.adapter.model.register_forward_pre_hook(hook, with_kwargs=True):
            a, b = self.engine.stream("ab", cfg), self.engine.stream("a", cfg)
            next(a)
            next(b)
            next(a)
            next(b)
            self.assertEqual(next(a).final.final_cache_position, CachePosition(4, 3))
            self.assertEqual(next(b).final.final_cache_position, CachePosition(3, 2))
            self.engine.generate("a", cfg)
        self.assertIs(objects[0], objects[2])
        self.assertIs(objects[1], objects[3])
        self.assertIsNot(objects[0], objects[1])
        self.assertIsNot(objects[0], objects[4])
        self.assertIsNot(objects[1], objects[4])

    def test_close_releases_on_error_or_cancel(self):
        closed = []
        original = RequestCache.close

        def close(cache):
            original(cache)
            closed.append(cache)

        with patch.object(RequestCache, "close", close):
            with patch.object(self.adapter.model, "forward", side_effect=RuntimeError("test forward error")):
                with self.assertRaisesRegex(RuntimeError, "test forward error"):
                    self.engine.generate("a", GenerationConfig(cache_mode="cached"))
            events = self.engine.stream("a", GenerationConfig(cache_mode="cached", eos_token_ids=()))
            next(events)
            events.close()
        self.assertEqual(len(closed), 2)
        self.assertTrue(all(cache.storage is None for cache in closed))

    def test_rejects_inconsistent_layer_state(self):
        with patch("specforge.kv_cache.DynamicCache.get_seq_length", return_value=0):
            with self.assertRaisesRegex(RuntimeError, "layer length"):
                self.engine.generate("a", GenerationConfig(cache_mode="cached", max_new_tokens=1))

    def test_exact_cached_uncached_and_transformers_parity(self):
        for prompt in ("a", "aba", "abababababa"):
            with self.subTest(prompt=prompt):
                cfg = GenerationConfig(max_new_tokens=5, cache_mode="cached")
                cached = self.engine.generate(prompt, cfg)
                uncached = self.engine.generate(prompt, GenerationConfig(max_new_tokens=5))
                tensor = torch.tensor([cached.input_token_ids])
                with torch.inference_mode():
                    reference = self.adapter.model.generate(
                        tensor, attention_mask=torch.ones_like(tensor), use_cache=True, do_sample=False,
                        max_new_tokens=5, eos_token_id=0, pad_token_id=0,
                    )
                self.assertEqual(cached.generated_token_ids, uncached.generated_token_ids)
                self.assertEqual(cached.generated_token_ids, tuple(reference[0, tensor.shape[1]:].tolist()))
                self.assertEqual(cached.termination, uncached.termination)
                self.assertEqual(cached.forward_pass_count, uncached.forward_pass_count)

    def test_multibyte_cached_stream_and_seed_repeatability(self):
        cfg = GenerationConfig(cache_mode="cached", max_new_tokens=3)
        _, scripted = self.trace(self.adapter.model, [4, 5, 0])
        with scripted:
            events = list(self.engine.stream("a", cfg))
        self.assertEqual(events[0].text_delta, "")
        self.assertEqual("".join(event.text_delta for event in events), "é")
        self.assertEqual(events[-1].final.generated_token_ids, (4, 5, 0))
        cfg = GenerationConfig(cache_mode="cached", do_sample=True, top_k=3, seed=14)
        a = self.engine.generate("ab", cfg)
        b = self.engine.generate("ab", cfg)
        self.assertEqual(a.generated_token_ids, b.generated_token_ids)

    def test_kv_estimate_and_low_memory_gate(self):
        self.assertEqual(kv_bytes(self.adapter.model, 4), 2 * 1 * 2 * 8 * 4 * 4)
        with patch("specforge.kv_cache.psutil.virtual_memory") as memory:
            memory.return_value.available = 0
            with self.assertRaisesRegex(RuntimeError, "insufficient cpu memory"):
                self.engine.generate("a", GenerationConfig(cache_mode="cached", max_new_tokens=1))

    def test_cache_mode_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            self.adapter.model.save_pretrained(path)
            self.adapter.tokenizer.save_pretrained(path)
            for mode in ("cached", "uncached"):
                output = StringIO()
                argv = ["specforge", "generate", "--model", str(path), "--device", "cpu", "--offline",
                        "--prompt", "a", "--max-new-tokens", "2", "--cache-mode", mode]
                with patch.object(sys, "argv", argv), redirect_stdout(output), self.assertRaises(SystemExit) as exit_code:
                    runpy.run_module("specforge", run_name="__main__")
                self.assertEqual(exit_code.exception.code, 0)
                expected = self.engine.generate("a", GenerationConfig(cache_mode=mode, max_new_tokens=2))
                self.assertEqual(output.getvalue(), expected.text + "\n")
