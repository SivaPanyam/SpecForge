"""Replay a frozen divergent pair with the archived adaptive schedule."""
import argparse
from contextlib import closing
import json
from pathlib import Path
from unittest.mock import patch

import torch

from benchmarks.phase2_profile import ROOT
from benchmarks.phase3_draft import PINS, load_stage, verify_checkpoint
from benchmarks.phase7_design import digest, write_new
from specforge.adaptive import AdaptiveEngine
from specforge.controller import CACHED, Calibration, ControllerState, PolicyConfig
from specforge.generation import AutoregressiveEngine, GenerationConfig
from specforge.kv_cache import RequestCache, CacheTransaction
from specforge.retrieval import RetrievalEngine
from specforge.retrieval_index import SuffixIndex


class ArchivedBlockAdaptiveEngine(AdaptiveEngine):
    """Historical target scheduling for diagnostics only."""

    def _canonical_target(self, config):
        return False


def replay(directory, block_id, arm, output, *, assert_parity=False):
    manifest_bytes = (directory / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    block = json.loads((directory / "raw" / f"{block_id}.json").read_bytes())
    if block["manifest"] != digest(manifest_bytes):
        raise ValueError("diagnostic block does not belong to the manifest")
    case = block["case"]
    reference, suspect = block["rows"]["B0"], block["rows"][arm]
    mismatch = suspect["first_mismatch"]
    if mismatch is None or arm not in ("B10", "B11"):
        raise ValueError("diagnostic requires a divergent adaptive pair")
    ids = json.loads((directory / "prompts.json").read_bytes())[case["id"]]
    condition = case["condition"]
    index_file = directory / manifest["indexes"][condition]["file"]
    if digest(index_file.read_bytes()) != manifest["indexes"][condition]["hash"]:
        raise ValueError("diagnostic index checksum differs from manifest")
    index = SuffixIndex.load(index_file)
    snapshot = Calibration.load(directory / f"calibration-{condition}.json")
    target_path = ROOT / "models/tokenizers/SmolLM2-360M"
    verify_checkpoint(target_path, "target")
    torch.set_num_threads(manifest["environment"]["cpu_threads"])
    target, _ = load_stage(target_path, manifest["target"], torch.device("cuda"), "float16",
                           256 << 20, PINS["target"][0])
    config = GenerationConfig(cache_mode="cached", max_new_tokens=case["budget"], eos_token_ids=(), profile=True)
    # The observed divergent requests used only cached and retrieval arms. Replay uses those same forwards.
    schedule = {row["context"]: tuple(row["arm"]) for row in suspect["predictions"]}
    if any(arm[0] == "neural" for arm in schedule.values()):
        raise ValueError("this replay supports cached and retrieval schedules")
    predictor_position = len(ids) + mismatch - 1
    pick_ids = [reference["output"][mismatch], suspect["output"][mismatch]]
    original = target.model.forward
    expected = ids + reference["output"][:mismatch]
    baseline_rows = {}
    baseline_layers = []
    score_method = RequestCache._score
    commit_method = CacheTransaction.commit
    choose = ControllerState.choose

    def forced(self, context, *args, **options):
        options["training_arm"] = schedule.get(context, CACHED)
        return choose(self, context, *args, **options)

    def probe(engine, *, baseline=False, full=False):
        observed, forwards, transactions = [], [], []
        aligned = {}
        layers = []

        def inspect_score(cache, input_ids, attention_mask, start):
            positions = list(range(start, start + input_ids.shape[1]))
            tokens = input_ids[0].tolist()
            matches = [i for i, position in enumerate(positions)
                       if len(ids) - 1 <= position <= predictor_position
                       and tokens[:i + 1] == expected[start:position + 1]]
            before_lengths = [cache.storage.get_seq_length(layer) for layer in range(cache.layer_count)]
            result = score_method(cache, input_ids, attention_mask, start)
            end = positions[-1] + 1
            assert attention_mask.shape == (1, end) and bool(attention_mask.all().item())
            assert all(length == start for length in before_lengths)
            assert all(k.shape[-2] == v.shape[-2] == end for k, v, _ in cache.storage)
            for i in matches:
                position = positions[i]
                scores = result[i].float()
                pairs = scores[pick_ids].tolist()
                values, top_ids = scores.topk(3)
                full = scores.cpu()
                aligned[position] = full
                forwards.append(dict(
                    committed=cache.position.committed, resident=cache.position.resident,
                    pending=cache.position.pending, provisional_start=start, position=position,
                    positions=positions, ids=tokens if start >= len(ids) - 1 else tokens[-1:],
                    width=len(positions), attention_shape=list(attention_mask.shape),
                    attention_all_ones=True, layer_length_before=before_lengths,
                    logits=values.tolist(), top_ids=top_ids.tolist(), margin=float(values[0] - values[1]),
                    compared_logits=pairs, shape=list(result.shape), greedy=int(scores.argmax()),
                ))
                if position == predictor_position:
                    layers[:] = [(k[..., :position + 1, :].cpu(), v[..., :position + 1, :].cpu())
                                 for k, v, _ in cache.storage]
            return result

        def inspect_commit(transaction, committed, resident):
            before = transaction.mark
            commit_method(transaction, committed, resident)
            storage = transaction.cache.storage
            assert all(k.shape[-2] == v.shape[-2] == resident for k, v, _ in storage)
            transactions.append(dict(start=before.resident, start_committed=before.committed,
                                     forwarded=transaction.resident, committed=committed, resident=resident,
                                     pending=committed - resident, strategy=schedule.get(before.committed, CACHED)))

        with (patch.object(RequestCache, "_score", inspect_score),
              patch.object(CacheTransaction, "commit", inspect_commit),
              closing(engine.stream_ids(ids, config)) as stream):
            for event in stream:
                if event.token_id is not None:
                    observed.append(event.token_id)
                if not full and len(observed) > mismatch:
                    break
        if baseline:
            baseline_rows.update(aligned)
            baseline_layers.extend(layers)
        differences = {position: float((row - baseline_rows[position]).abs().max())
                       for position, row in aligned.items() if position in baseline_rows}
        errors = []
        by_position = None
        for (key, value), (base_key, base_value) in zip(layers, baseline_layers):
            layer = {}
            for field, a, b in (("key", key, base_key), ("value", value, base_value)):
                delta = (a.float() - b.float()).abs()
                scale = b.float().abs().mean().item()
                layer[field] = dict(max=delta.max().item(), mean=delta.mean().item(),
                                    relative_l1=delta.mean().item() / scale if scale else None)
                per_pos = delta.amax(dim=(0, 1, 3))
                by_position = per_pos if by_position is None else torch.maximum(by_position, per_pos)
            errors.append(layer)
        return dict(prefix_matches_cached=observed[:mismatch] == reference["output"][:mismatch],
                    committed_ids=observed, emitted=observed[mismatch] if len(observed) > mismatch else None,
                    earliest_aligned_logit_difference=min((i for i,d in differences.items() if d), default=None),
                    aligned_max_abs_logit_error=differences,
                    examined_logits=[item for item in forwards if item["position"] == predictor_position],
                    trace=forwards, transactions=transactions, per_layer_cache_error=errors,
                    max_cache_error_by_position=by_position.tolist() if by_position is not None else None)

    cached = probe(AutoregressiveEngine(target), baseline=True)
    fixed = probe(RetrievalEngine(target, index, draft_length=4))
    plain = probe(AdaptiveEngine(target, policy=PolicyConfig()))
    with patch.object(ControllerState, "choose", forced):
        suspect_replay = probe(ArchivedBlockAdaptiveEngine(target, index=index, calibration=snapshot))
        repaired_replay = probe(AdaptiveEngine(target, index=index, calibration=snapshot), full=assert_parity)
    with torch.inference_mode():
        full = torch.tensor([expected], device=target.device)
        uncached = original(input_ids=full, attention_mask=torch.ones_like(full), use_cache=False).logits[0, -1]
        fresh = dict(compared_logits=uncached[pick_ids].float().tolist(), greedy=int(uncached.argmax()))
        # Compare the first position in width-one and width-two updates from fresh identical caches.
        first_block = next(item for item in suspect_replay["trace"] if item["width"] > 1
                           and item["provisional_start"] >= len(ids))
        boundary = first_block["provisional_start"]
        history = expected[:boundary]
        repeated = expected[boundary:boundary + 2]
        backends = {}
        from torch.nn.attention import SDPBackend, sdpa_kernel
        for name, backend in (("default", None), ("math", SDPBackend.MATH)):
            from contextlib import nullcontext
            results = []
            with nullcontext() if backend is None else sdpa_kernel(backend):
                alternate = [repeated[0], (repeated[1] + 1) % target.metadata.vocabulary_size]
                for block_ids in (repeated[:1], repeated, alternate):
                    with RequestCache(target.model, target.metadata.context_window, boundary) as cache:
                        prompt = torch.tensor([history], device=target.device)
                        cache.forward(prompt, torch.ones_like(prompt))
                        with cache.transaction() as txn:
                            results.append(txn.append(block_ids)[0].float().cpu())
            backends[name] = dict(max_abs_first_row_difference=float((results[0] - results[1]).abs().max()),
                                  equal=torch.equal(results[0], results[1]), position=boundary,
                                  same_width_future_token_max_abs=float((results[1] - results[2]).abs().max()))
    reproduced = suspect_replay["prefix_matches_cached"] and suspect_replay["emitted"] == pick_ids[1]
    full_parity = repaired_replay["committed_ids"] == reference["output"] if assert_parity else None
    write_new(output, dict(
        dtype=str(target.model.dtype), attention_backend=target.model.config._attn_implementation,
        uncached_reference=fresh, controlled_width_probe=backends,
        manifest=digest(manifest_bytes), block=block_id, arm=arm, mismatch=mismatch,
        predictor_position=predictor_position, compared_ids=pick_ids, cached=cached, fixed_linear=fixed,
        cached_adaptive=plain, scheduled_adaptive=suspect_replay, repaired_adaptive=repaired_replay,
        reproduced=reproduced, repaired_full_parity=full_parity,
    ))
    return not (reproduced and full_parity) if assert_parity else False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--block", required=True)
    parser.add_argument("--arm", default="B10", choices=("B10", "B11"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--assert-parity", action="store_true",
                        help="Require archived behavior to diverge and repaired behavior to match all output IDs")
    args = parser.parse_args()
    raise SystemExit(replay(args.directory, args.block, args.arm, args.output, assert_parity=args.assert_parity))
