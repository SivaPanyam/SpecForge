"""Offline batch-one integration with actual and scripted Transformers forwards."""

from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tokenizers import Tokenizer, decoders, models, pre_tokenizers
import torch
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from specforge.generation import AutoregressiveEngine, GenerationConfig
from specforge.model import ModelAdapter, ModelConfig, ModelLoadError, load_model


def tiny_adapter(context_window=16):
    vocabulary = {"<eos>": 0, "<unk>": 1, "a": 2, "b": 3, "Ã": 4, "©": 5, "<stop>": 6}
    backend = Tokenizer(models.BPE(vocabulary, [], unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token="<eos>", unk_token="<unk>",
        additional_special_tokens=["<stop>"], model_max_length=context_window,
    )
    with torch.random.fork_rng():
        torch.manual_seed(7)
        model = GPT2LMHeadModel(GPT2Config(
            vocab_size=len(vocabulary), n_positions=context_window, n_embd=16, n_layer=1, n_head=2,
            eos_token_id=0, bos_token_id=None, pad_token_id=0,
        ))
    return ModelAdapter(model, tokenizer, "tiny-offline")


class AutoregressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = tiny_adapter()
        cls.engine = AutoregressiveEngine(cls.adapter)

    def scripted(self, tokens, calls):
        choices = iter(tokens)
        def forward(*, input_ids, attention_mask, use_cache):
            calls.append(input_ids.tolist()[0])
            self.assertFalse(use_cache)
            self.assertFalse(torch.is_grad_enabled())
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(input_ids.device, self.adapter.device)
            self.assertEqual(attention_mask.tolist(), [[1] * input_ids.shape[1]])
            logits = torch.zeros(1, input_ids.shape[1], self.adapter.metadata.vocabulary_size)
            logits[0, -1, next(choices)] = 10
            return SimpleNamespace(logits=logits)
        return patch.object(self.adapter.model, "forward", side_effect=forward)

    def test_full_sequence_cache_and_eos(self):
        calls = []
        with self.scripted([3, 6], calls):
            result = self.engine.generate("a", GenerationConfig(eos_token_ids=(0, 6)))
        self.assertEqual(calls, [[2], [2, 3]])
        self.assertEqual(result.generated_token_ids, (3, 6))
        self.assertEqual(result.termination, "eos")
        self.assertEqual(result.input_token_count, 1)
        self.assertEqual(result.generated_token_count, 2)

    def test_maximum_zero_and_context(self):
        with self.scripted([3, 3], []):
            self.assertEqual(self.engine.generate("a", GenerationConfig(max_new_tokens=2)).termination, "max_new_tokens")
        with self.scripted([], []):
            self.assertEqual(self.engine.generate("a", GenerationConfig(max_new_tokens=0)).generated_token_ids, ())
            self.assertEqual(self.engine.generate("a" * 16).termination, "context_window")
        with self.scripted([3], []) as forward:
            self.assertEqual(self.engine.generate("a" * 15).termination, "context_window")
            self.assertEqual(forward.call_count, 1)

    def test_invalid_prompt_and_generation_settings(self):
        for prompt in ("", "  ", "a" * 17):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                self.engine.generate(prompt)
        for options in ({"top_k": 8}, {"eos_token_ids": (7,)}, {"max_new_tokens": -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.engine.generate("a", GenerationConfig(**options))

    def test_greedy_matches_hugging_face(self):
        result = self.engine.generate("aba", GenerationConfig(max_new_tokens=5))
        ids = torch.tensor([result.input_token_ids])
        with torch.inference_mode():
            reference = self.adapter.model.generate(
                ids, attention_mask=torch.ones_like(ids), do_sample=False, use_cache=False,
                max_new_tokens=5, eos_token_id=0, pad_token_id=0,
            )
        self.assertEqual(result.generated_token_ids, tuple(reference[0, ids.shape[1]:].tolist()))

    def test_multibyte_streaming_and_terminal_order(self):
        with self.scripted([4, 5, 0], []):
            events = []
            for event in self.engine.stream("a"):
                self.assertFalse(torch.is_inference_mode_enabled())
                events.append(event)
        with self.scripted([4, 5, 0], []):
            collected = self.engine.generate("a")
        self.assertEqual([event.position for event in events[:-1]], [0, 1, 2])
        self.assertEqual(tuple(event.token_id for event in events[:-1]), collected.generated_token_ids)
        self.assertEqual(events[0].text_delta, "")
        self.assertEqual("".join(event.text_delta for event in events), "é")
        self.assertEqual(events[-1].final.text, collected.text)
        self.assertEqual(events[-1].final.termination, "eos")
        self.assertTrue(all(event.final is None for event in events[:-1]))

    def test_incomplete_final_byte_is_flushed(self):
        with self.scripted([4], []):
            events = list(self.engine.stream("a", GenerationConfig(max_new_tokens=1)))
        self.assertEqual(events[0].text_delta, "")
        self.assertEqual(events[-1].text_delta, self.adapter.decode([4]))

    def test_seeded_stream_and_collected_match(self):
        cfg = GenerationConfig(max_new_tokens=5, do_sample=True, seed=23, top_k=4, eos_token_ids=())
        result = self.engine.generate("a", cfg)
        events = list(self.engine.stream("a", cfg))
        self.assertEqual(events[-1].final.generated_token_ids, result.generated_token_ids)
        self.assertEqual("".join(event.text_delta for event in events), result.text)

    def test_local_loading_and_cli(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.adapter.model.save_pretrained(path)
            self.adapter.tokenizer.save_pretrained(path)
            with patch("torch.cuda.is_available", return_value=False):
                adapter = load_model(ModelConfig(str(path), device="auto", offline=True))
                with self.assertRaisesRegex(ModelLoadError, "CUDA device unavailable"):
                    load_model(ModelConfig(str(path), device="cuda", offline=True))
            self.assertFalse(adapter.model.training)
            self.assertEqual(adapter.metadata.device, "cpu")
            self.assertEqual(adapter.vocabulary()["a"], 2)
            output = StringIO()
            argv = ["specforge", "generate", "--offline", "--model", str(path), "--device", "cpu",
                    "--prompt", "a", "--max-new-tokens", "1", "--stream"]
            with patch.object(sys, "argv", argv), redirect_stdout(output), self.assertRaises(SystemExit) as exit_code:
                runpy.run_module("specforge", run_name="__main__")
            self.assertEqual(exit_code.exception.code, 0)
            expected = AutoregressiveEngine(adapter).generate("a", GenerationConfig(max_new_tokens=1))
            self.assertEqual(output.getvalue(), expected.text + "\n")

    def test_remote_requires_revision(self):
        with self.assertRaisesRegex(ModelLoadError, "revision"):
            load_model(ModelConfig("example/model", offline=True))
