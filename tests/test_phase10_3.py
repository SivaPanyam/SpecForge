"""Offline coverage for the Phase 10.3 admission and portability gate."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from benchmarks.long_context.config import model_profile, prompt_source
from benchmarks.long_context.memory import geometry, payload
from benchmarks.phase10_3 import (CANDIDATE, checkpoint_state, paired, plan, representation_id)
from specforge.model import ModelAdapter
from test_autoregression import tiny_adapter


class CheckpointTests(unittest.TestCase):
    def test_gated_missing_or_invalid_snapshot(self):
        pin = dict(revision="a"*40, files={"model.safetensors":dict(size=3,sha256=sha256(b"abc").hexdigest())})
        with TemporaryDirectory() as temp:
            root = Path(temp)
            self.assertEqual(checkpoint_state(root,pin,False)["status"],"blocked_checkpoint_access")
            self.assertEqual(checkpoint_state(root,pin,True)["missing"],["model.safetensors"])
            (root/"model.safetensors").write_bytes(b"bad")
            self.assertEqual(checkpoint_state(root,pin,True)["status"],"checkpoint_identity_rejected")
            (root/"model.safetensors").write_bytes(b"abc")
            self.assertTrue(checkpoint_state(root,pin,True)["complete"])
            with self.assertRaises(ValueError):
                checkpoint_state(root,dict(pin,revision="main"),True)

    def test_analytical_gqa_and_conditional_matrix(self):
        pin = json.loads(CANDIDATE.read_bytes())
        config = SimpleNamespace(**pin["config"])
        self.assertEqual(payload(geometry(config),1),32768)
        rows = plan(config,{"free_vram_bytes":800<<20,"available_ram_bytes":2<<30},"cuda",2,16)
        self.assertEqual(rows[0]["status"],"feasible_estimate")
        self.assertEqual(rows[-1]["status"],"insufficient_memory")
        config.max_position_embeddings = 512
        self.assertEqual(plan(config,{},"cuda",2,16)[1]["status"],"unsupported_context")

    def test_backend_and_representation_identity(self):
        params = dict(backend="sdpa",placement=["cuda:0"],weight_dtype="float16",kv_dtype="float16")
        one = representation_id("fixture","a"*40,**params)
        self.assertNotEqual(one,representation_id("fixture","a"*40,**(params|{"placement":["cpu"]})))
        self.assertNotEqual(one,representation_id("fixture","a"*40,**params,quantization="int4"))


class PortableAdapterTests(unittest.TestCase):
    def test_real_tiny_gqa_shape_and_three_paths(self):
        base = tiny_adapter(context_window=32)
        base.metadata = replace(base.metadata, revision="a"*40)
        config = LlamaConfig(vocab_size=7,hidden_size=16,intermediate_size=32,num_hidden_layers=2,
                             num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=32)
        with torch.random.fork_rng():
            torch.manual_seed(2)
            other = ModelAdapter(LlamaForCausalLM(config),base.tokenizer,"tiny-gqa","b"*40)
        self.assertNotEqual(model_profile(base,"base")["layers"],model_profile(other,"gqa")["layers"])
        raw = b"abab"
        with TemporaryDirectory() as temp:
            file = Path(temp)/"source.txt"
            file.write_bytes(raw)
            results = [prompt_source(a,file,sha256(raw).hexdigest(),"natural","fixture","Apache-2.0")
                       for a in (base,other)]
        self.assertEqual(results[0][1]["sha256"],results[1][1]["sha256"])
        self.assertNotEqual(results[0][1]["tokenizer"],results[1][1]["tokenizer"])
        result = paired(other,results[1][0],4)
        self.assertEqual(result["status"],"evaluated")
        self.assertTrue(result["mixed_width"])
        canon = result["methods"]["canonical_adaptive"]
        self.assertTrue(canon["parity"]["exact"])
        self.assertEqual(canon["trace"][0]["position_ids"],[0,3])
        self.assertEqual(canon["cache_storage"]["layers"][0][0]["shape"],[1,2,7,4])
        self.assertEqual(canon["logical_cache_bytes"],payload(geometry(config),7,itemsize=4))

    def test_qwen2_three_paths_preserve_position_and_storage(self):
        base = tiny_adapter(context_window=32)
        config = Qwen2Config(vocab_size=7, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=2, num_attention_heads=4,
                             num_key_value_heads=2, max_position_embeddings=32)
        with torch.random.fork_rng():
            torch.manual_seed(2)
            target = ModelAdapter(Qwen2ForCausalLM(config), base.tokenizer, "tiny-qwen2", "b"*40)
        result = paired(target, (2, 3, 2, 3), 8)
        self.assertEqual(result["status"], "evaluated")
        canonical = result["methods"]["canonical_adaptive"]
        self.assertTrue(canonical["parity"]["exact"])
        self.assertEqual(canonical["cache_storage"]["layers"][0][0]["shape"], [1, 2, 11, 4])
        self.assertEqual(canonical["logical_cache_bytes"], payload(geometry(config), 11, itemsize=4))

    def test_no_headroom_does_not_enter_inference(self):
        target = tiny_adapter()
        with patch("benchmarks.phase10_3.memory",return_value={"available_ram_bytes":0}):
            answer = paired(target,(2,3,2),4)
        self.assertEqual(answer["status"],"admission_rejected")
        self.assertEqual(answer["methods"],{})
