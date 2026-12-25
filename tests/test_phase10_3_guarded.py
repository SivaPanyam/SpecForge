"""Executable counterexamples for guarded greedy state equivalence."""

from dataclasses import dataclass
import unittest

import torch

from benchmarks.phase10_3_guarded import rowwise
from specforge.kv_cache import RequestCache
from test_autoregression import tiny_adapter


@dataclass(frozen=True)
class State:
    residue: int = 0
    cursor: int = 0

    def greedy(self):
        return int(self.cursor > 0 and self.residue > 0)

    def advance(self, token, *, mixed=False):
        return State(self.residue + token + int(mixed), self.cursor + 1)


def replay(boundary, proposals, budget, eos=None):
    state, output = boundary, []
    for proposed in proposals[:budget]:
        required = state.greedy()
        output.append(required)
        state = state.advance(required)
        if required == eos or required != proposed:
            break
    return state, output


class GuardedNumericalStateTests(unittest.TestCase):
    def test_equal_first_token_can_hide_delayed_divergence(self):
        initial = State()
        tokens = initial.greedy()
        canonical = initial.advance(tokens)
        wide = initial.advance(tokens, mixed=True)
        self.assertEqual(canonical.cursor, wide.cursor)
        self.assertNotEqual(canonical.greedy(), wide.greedy())
        self.assertNotEqual(canonical.advance(0).greedy(), wide.advance(0).greedy())

    def test_replay_validates_each_token_before_commit(self):
        boundary = State()
        restored, tokens = replay(boundary, [0, 1, 1], 3)
        self.assertEqual(tokens, [0, 0])
        self.assertEqual(restored, State(0, 2))
        invalid = boundary.advance(1)
        self.assertNotEqual(replay(invalid, [0], 1), replay(boundary, [0], 1))
        self.assertEqual(replay(boundary, [0, 0], 1)[1], [0])
        self.assertEqual(replay(boundary, [0, 0], 2, eos=0)[1], [0])
        self.assertEqual(replay(boundary, [0, 0], 2)[1], [0, 0])
        self.assertEqual(boundary, State())

    @torch.inference_mode()
    def test_interruption_does_not_mutate_independent_reference_cache(self):
        target = tiny_adapter(context_window=8)
        ids = torch.tensor([[2, 3]])
        with (RequestCache(target.model, 8, 2) as reference,
              RequestCache(target.model, 8, 2) as speculative):
            for cache in (reference, speculative):
                cache.forward(ids, torch.ones_like(ids))
                cache.commit_token()
            before = reference.storage.layers[0].keys.clone()
            self.assertNotEqual(reference.storage.layers[0].keys.data_ptr(),
                                speculative.storage.layers[0].keys.data_ptr())
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                with speculative.transaction() as block:
                    block.append([2, 3])
                    raise RuntimeError("cancelled")
            torch.testing.assert_close(reference.storage.layers[0].keys, before, atol=0, rtol=0)
            self.assertEqual(speculative.position, reference.position)
            self.assertEqual(speculative.storage.get_seq_length(), 2)
        self.assertIsNone(reference.storage)
        self.assertIsNone(speculative.storage)

    def test_projection_control_executes_each_row_at_width_one(self):
        widths = []
        def linear(values):
            widths.append(values.shape[1])
            return values + 1
        values = torch.arange(15).reshape(1, 5, 3)
        torch.testing.assert_close(rowwise(linear, values), values + 1)
        self.assertEqual(widths, [1] * 5)


if __name__ == "__main__":
    unittest.main()
