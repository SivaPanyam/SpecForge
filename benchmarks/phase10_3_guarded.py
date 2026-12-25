"""Opt-in Phase 10.3.2 guarded verification study."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import transformers
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmarks.long_context.config import digest, write_new
from benchmarks.long_context.diagnostics import parity
from benchmarks.long_context.memory import feasibility
from benchmarks.long_context.runner import TailSchedule, methods, timed
from benchmarks.phase10_3 import RESERVE, checkpoint_state, projection
from benchmarks.phase10_3_divergence import INPUTS, PIN, difference, replay, secure_gate, sources, width_case
from benchmarks.phase3_draft import load_stage, memory
from specforge.generation import GenerationConfig
from specforge.retrieval_index import identity

PROTOCOL = Path("experiments/phase10/guarded-verification-v1/manifest.json")


def rowwise(linear, values):
    return torch.cat([linear(values[:, i:i+1, :]) for i in range(values.shape[1])], dim=1)


def projection_control(target, tokens, continuation):
    gate = secure_gate(target, len(tokens))
    if gate["status"] != "feasible_estimate":
        return dict(status="admission_rejected", gate=gate)
    with sdpa_kernel(SDPBackend.MATH):
        reference = width_case(target, tokens, continuation, 1)
        ordinary = width_case(target, tokens, continuation, 5)
        with ExitStack() as patches:
            for layer in target.model.model.layers:
                for name in ("q_proj", "k_proj", "v_proj"):
                    module = getattr(layer.self_attn, name)
                    original = module.forward
                    patches.enter_context(patch.object(module, "forward",
                        lambda values, original=original: rowwise(original, values) if values.shape[1] == 5
                        else original(values)))
            guarded = width_case(target, tokens, continuation, 5)
    result = {}
    for label, attempt in (("ordinary", ordinary), ("rowwise_qkv", guarded)):
        ops = {name: difference(value, attempt["rows"][name][0])
               for name, (value, _) in reference["rows"].items() if name in attempt["rows"]}
        result[label] = dict(first_difference=next((name for name, row in ops.items() if row["differing"]), None),
                             qkv_differing=sum(row["differing"] for name, row in ops.items()
                                               if name.endswith(("q_proj:0", "k_proj:0", "v_proj:0"))),
                             first_logit=difference(reference["logits"], attempt["logits"]),
                             retained_kv=difference(reference["post_crop"], attempt["post_crop"]),
                             next_logit=difference(reference["subsequent"], attempt["subsequent"]))
    return dict(status="measured", gate=gate, conditions=result)


def timing_pair(target, tokens, budget, order):
    config = GenerationConfig(cache_mode="cached", max_new_tokens=budget, eos_token_ids=(), profile=True, seed=1001)
    runs = methods(target, config, tokens, RESERVE, 4, TailSchedule())
    rows = {}
    for name in order:
        gate = secure_gate(target, len(tokens), budget)
        if gate["status"] != "feasible_estimate":
            rows[name] = dict(status="rejected", gate=gate)
            continue
        sample = timed(runs[name], target.device)
        rows[name] = dict(status="measured", gate=gate, **sample)
    if "output" in rows["cached"]:
        for row in rows.values():
            if "output" in row:
                row["parity"] = parity(rows["cached"]["output"], row["output"], len(tokens))
    return rows


def study(checkpoint, output):
    pin = json.loads(PIN.read_bytes())
    frozen = json.loads(INPUTS.read_bytes())
    plan = json.loads(PROTOCOL.read_bytes())
    device = torch.device("cuda")
    verified = checkpoint_state(checkpoint, pin, True)
    before = memory(device)
    weight = pin["files"]["model.safetensors"]["size"]
    config = SimpleNamespace(**pin["config"])
    gate = feasibility(config.max_position_embeddings, 1, 1,
                       {"host": (before["available_ram_bytes"], 2 * weight),
                        "device": (before["free_vram_bytes"], weight)}, RESERVE)
    report = dict(checkpoint=verified, admission=gate, before=before, torch=str(torch.__version__),
                  transformers=transformers.__version__, gpu=torch.cuda.get_device_name(),
                  cuda=torch.version.cuda, plan=digest(plan),
                  projected=[dict(length=n, **projection(config, n, 32, 2)) for n in (256, 512, 1024, 2048)])
    write_new(output / "admission.json", report)
    if not verified["complete"] or gate != "feasible_estimate":
        return
    target, loading = load_stage(checkpoint, pin["revision"], device, "float16", RESERVE, weight)
    fingerprint = identity(target)
    if fingerprint != frozen["tokenizer"] or target.model.config._attn_implementation != "sdpa":
        raise ValueError("runtime differs from frozen tokenizer or backend")
    write_new(output / "load.json", dict(loading=loading, tokenizer=fingerprint))
    fixture = {}
    for name, data, _, _ in sources():
        pin_source = next(row for row in frozen["sources"] if row["source"] == name)
        ids = target.tokenizer.encode(data.decode(), add_special_tokens=False, verbose=False)
        if sha256(data).hexdigest() != pin_source["source_sha256"]:
            raise ValueError("source digest differs")
        for length in (256, 512, 1024):
            if digest(ids[:length]) != pin_source["prefixes"][str(length)]:
                raise ValueError("tokenized prefix differs")
        fixture[name] = ids
    for length in plan["reproduction"]["lengths"]:
        torch.cuda.empty_cache()
        tokens = fixture["low_overlap"][:length]
        result, outputs = replay(target, tokens, length)
        write_new(output / f"replay-{length}.json", result)
        if length == 256 and result["status"] == "measured":
            write_new(output / "projection.json", projection_control(target, tokens, outputs["cached"]))
    order = plan["methods"]
    warmup = timing_pair(target, fixture["low_overlap"][:256], 16, order)
    write_new(output / "warmup.json", warmup)
    for repeat in range(plan["timing"]["repetitions"]):
        for index, name in enumerate(plan["timing"]["sources"]):
            shift = (repeat + index) % len(order)
            ordered = order[shift:] + order[:shift]
            rows = timing_pair(target, fixture[name][:256], 32, ordered)
            write_new(output / f"timing-{repeat}-{name}.json", dict(order=ordered, arms=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    study(args.checkpoint, args.output)
