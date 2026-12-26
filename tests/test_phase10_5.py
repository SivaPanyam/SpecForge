import unittest

import torch

from benchmarks.phase10_5 import common_commit, compare, diagnose, greedy, propose, select_cells, validate


class BatchedParityTest(unittest.TestCase):
    def test_cell_write_is_exclusive_and_restartable(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from benchmarks.phase10_5 import persist

        with TemporaryDirectory() as directory:
            path = Path(directory)/"cell.json"
            path.with_suffix(".partial").write_text("interrupted")
            persist(path,{"result":1})
            with self.assertRaises(FileExistsError):
                persist(path,{"result":2})
            self.assertEqual(path.read_bytes(),b'{"result":1}\n')
            self.assertEqual(path.with_suffix(".partial").read_text(),"interrupted")

    def test_synchronized_heterogeneous_acceptance(self):
        result = common_commit(torch.tensor([[3,4,8],[9,5,7],[9,6,2]]),
                               torch.tensor([[3,4],[9,5],[9,5]]))
        self.assertEqual(result,(2,[2,2,1]))

    def test_immediate_rejection_and_full_acceptance(self):
        prediction = torch.tensor([[3,4,8],[9,5,7]])
        self.assertEqual(common_commit(prediction,torch.tensor([[2,4],[9,5]])),(1,[0,2]))
        self.assertEqual(common_commit(prediction,torch.tensor([[3,4],[9,5]])),(3,[2,2]))

    def test_explicit_fixed_batch_restrictions(self):
        for active,eos in ((None,0),([True,False],None),([False,False],0)):
            with self.assertRaises(ValueError):
                validate([[1,2],[3,4]],2,4,eos,active)
        self.assertEqual(validate([[1,2]],2,4,None,None),2)
        with self.assertRaises(ValueError):
            validate([[1,2]],3,4,None,None)

    def test_ties_and_nonfinite_scores(self):
        self.assertEqual(greedy(torch.tensor([[1.,1.],[1.,1.0001]])).tolist(),[0,1])
        with self.assertRaises(ValueError):
            greedy(torch.tensor([[float("nan"),0.]]))

    def test_advisory_history(self):
        self.assertEqual(propose([1,2,3,7,8,1,2,3],2),[7,8])
        self.assertEqual(propose([1,2,3,4],2),[3,4])

    def test_row_alignment_stops_after_mismatch(self):
        scores = torch.zeros(2,3)
        kv = torch.zeros(4,2,1,8)
        ref = dict(tokens=[[0,0],[0,0]],traces=[(scores,kv,1)]*2)
        candidate = dict(tokens=[[1,1],[0,0]],traces=[(scores,kv,5)]*2)
        parity = compare(ref,candidate)
        self.assertEqual([row["first_mismatch"] for row in parity],[0,None])
        self.assertEqual([row["aligned"] for row in diagnose(ref,candidate,parity)],[2,1])

    def test_unique_frozen_cells(self):
        cells = list(select_cells())
        self.assertEqual(len(cells),len(set(cells)))
        self.assertEqual(sum(cell[0]=="primary" for cell in cells),36)
class BatchedExecutionTest(unittest.TestCase):
    def test_cache_geometry_rollback_and_cleanup(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from benchmarks import phase10_5 as engine

        config = SimpleNamespace(max_position_embeddings=32,num_attention_heads=1,
                                 head_dim=8,num_hidden_layers=1)
        calls = []
        class Model:
            dtype = torch.float32
            config = SimpleNamespace(get_text_config=lambda:config)

            def __call__(self, input_ids, position_ids, attention_mask, past_key_values, **_):
                start = past_key_values.get_seq_length()
                width = input_ids.shape[1]
                self_test.assertEqual(position_ids.tolist(),[list(range(start,start+width))])
                self_test.assertEqual(attention_mask.tolist(),[[1]*(start+width)]*len(input_ids))
                calls.append(input_ids.tolist())
                kv = input_ids[:,None,:,None].float().repeat(1,1,1,8)
                past_key_values.update(kv,kv.clone(),0)
                predicted = (input_ids+1)%10
                return SimpleNamespace(logits=torch.nn.functional.one_hot(predicted,10).float(),
                                       past_key_values=past_key_values)

        self_test = self
        target = SimpleNamespace(device=torch.device("cpu"),model=Model())
        with (patch.object(torch.cuda,"synchronize"), patch.object(torch.cuda,"empty_cache"),
              patch.object(torch.cuda,"reset_peak_memory_stats"),patch.object(engine,"memory",return_value={}),
              patch.object(engine,"gate",return_value={"status":"feasible_estimate"})):
            weights = {"cpu":{"logical":400,"storage":400}}
            prompts = [[1,2,3,4],[6,7,8,9]]
            ref = engine.decode(target,prompts,6,"cached",weights)
            candidate = engine.decode(target,prompts,6,"mixed",weights)
            canonical = engine.decode(target,prompts,6,"canonical",weights)
            self.assertEqual(ref["tokens"],[[5,6,7,8,9,0],[0,1,2,3,4,5]])
            self.assertEqual(ref["tokens"],candidate["tokens"])
            self.assertEqual(ref["tokens"],canonical["tokens"])
            self.assertEqual(ref["widths"],canonical["widths"])
            self.assertIn(5,candidate["widths"][1:])
            self.assertEqual(candidate["boundaries"][-1]["cursor"],9)
            self.assertEqual(candidate["pending"],1)
            self.assertGreater(candidate["provisional_payload_max"],0)
            self.assertEqual(candidate["proposed"],[sum(parts) for parts in zip(
                candidate["accepted"],candidate["rejected"],candidate["withheld"])])
            self.assertEqual(calls[0],prompts)
            with self.assertRaises(InterruptedError):
                engine.decode(target,prompts,6,"cached",weights,cancelled=lambda: True)
