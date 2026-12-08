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
from specforge.retrieval import RetrievalEngine
from specforge.retrieval_index import SuffixIndex


def replay(directory, block_id, arm, output):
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
    choose = ControllerState.choose

    def forced(self, context, *args, **options):
        options["training_arm"] = schedule.get(context, CACHED)
        return choose(self, context, *args, **options)

    def probe(engine):
        observed = []
        forwarded = []
        def inspect(**kwargs):
            result = original(**kwargs)
            positions = kwargs["position_ids"][0].tolist()
            if predictor_position in positions:
                i = positions.index(predictor_position)
                logits = result.logits[0, i].float()
                values, tokens = logits.topk(3)
                forwarded.append(dict(width=len(positions), input_id=int(kwargs["input_ids"][0, i]),
                                      observed_ids=tokens.tolist(), logits=values.tolist(),
                                      compared_logits=logits[pick_ids].tolist()))
            return result

        with patch.object(target.model, "forward", side_effect=inspect), closing(engine.stream_ids(ids, config)) as stream:
            for event in stream:
                if event.token_id is not None:
                    observed.append(event.token_id)
                if len(observed) > mismatch:
                    break
        return dict(prefix_matches_cached=observed[:mismatch] == reference["output"][:mismatch],
                    emitted=observed[-1] if observed else None, examined_logits=forwarded)

    cached = probe(AutoregressiveEngine(target))
    fixed = probe(RetrievalEngine(target, index, draft_length=4))
    plain = probe(AdaptiveEngine(target, policy=PolicyConfig()))
    with patch.object(ControllerState, "choose", forced):
        suspect_replay = probe(AdaptiveEngine(target, index=index, calibration=snapshot))
    write_new(output, dict(
        manifest=digest(manifest_bytes), block=block_id, arm=arm, mismatch=mismatch,
        predictor_position=predictor_position, compared_ids=pick_ids, cached=cached, fixed_linear=fixed,
        cached_adaptive=plain, scheduled_adaptive=suspect_replay,
        reproduced=suspect_replay["prefix_matches_cached"] and suspect_replay["emitted"] == pick_ids[1],
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--block", required=True)
    parser.add_argument("--arm", default="B10", choices=("B10", "B11"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    replay(args.directory, args.block, args.arm, args.output)
