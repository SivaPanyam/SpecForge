"""Resident-model long-generation closure study with immutable cell results."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
from types import SimpleNamespace

import torch
import transformers

from benchmarks.long_context.config import digest, write_new
from benchmarks.long_context.diagnostics import aligned, parity, trace
from benchmarks.long_context.memory import feasibility
from benchmarks.long_context.runner import TailSchedule, methods, timed
from benchmarks.phase10_3 import RESERVE, checkpoint_state, projection
from benchmarks.phase10_3_divergence import INPUTS, PIN, aligned_margins, secure_gate, sources
from benchmarks.phase3_draft import load_stage, memory
from specforge.generation import GenerationConfig
from specforge.retrieval_index import identity

PLAN = Path("experiments/phase10/final-consolidation-v1/manifest.json")


def cells(plan):
    for length in plan["lengths"]:
        for repeat in range(plan["repetitions"]):
            for index, name in enumerate(plan["sources"]):
                arms = plan["methods"]
                shift = (repeat + index) % len(arms)
                yield length, repeat, name, arms[shift:] + arms[:shift]


def run_cell(target, tokens, budget, order, diagnostic=False):
    config = GenerationConfig(cache_mode="cached", max_new_tokens=budget, eos_token_ids=(), profile=True, seed=1001)
    runs = methods(target, config, tokens, RESERVE, 4, TailSchedule())
    records, reference = {}, None
    for method in order:
        torch.cuda.synchronize(target.device)
        torch.cuda.empty_cache()
        gate = secure_gate(target, len(tokens), budget)
        records[method] = row = dict(status="admission_rejected", gate=gate)
        if gate["status"] != "feasible_estimate":
            continue
        try:
            if diagnostic:
                output, samples = trace(runs[method], len(tokens), budget, 8, full_logits=True)
                if method == "cached":
                    reference = samples
                row.update(output=output, widths=[step["width"] for step in samples["forwards"]],
                           backing=samples["cache"], crops=samples["rollback"],
                           forward_ranges=[dict(start=step["start"], stop=step["stop"], width=step["width"],
                                                cursor=step["cursor"]) for step in samples["forwards"]])
                if reference is not None:
                    metrics = aligned(reference, samples)
                    row.update(first_kv=metrics["first_sampled_kv_difference"],
                               first_logits=metrics["first_full_logit_difference"],
                               excluded=metrics["history_mismatches_excluded"],
                               max_sampled_kv=max((entry[kind]["max_abs"] for point in metrics["rows"]
                                                   for entry in point["per_layer"] for kind in ("key", "value")),
                                                  default=0), margins=aligned_margins(reference, samples))
            else:
                sample = timed(runs[method], target.device)
                row.update(sample, widths=[step["input_positions"] for step in sample["forwards"]])
            row["status"] = "measured"
        except (RuntimeError, ValueError) as error:
            row.update(status="failed", error=str(error))
    if "output" in records["cached"]:
        for row in records.values():
            if "output" in row:
                row["parity"] = parity(records["cached"]["output"], row["output"], len(tokens))
    return records


def record(output, key, function):
    path = output / f"{key}.json"
    if path.exists():
        return
    marker = path.with_suffix(".started")
    if marker.exists():
        index = 1
        while marker.with_suffix(f".interrupted-{index}").exists():
            index += 1
        marker.rename(marker.with_suffix(f".interrupted-{index}"))
        partial = path.with_suffix(".partial")
        if partial.exists():
            partial.rename(partial.with_suffix(f".partial-{index}"))
    with marker.open("x", encoding="utf-8") as stream:
        stream.write(key)
    write_new(path, function())


def study(checkpoint, output):
    plan, pin, frozen = (json.loads(path.read_bytes()) for path in (PLAN, PIN, INPUTS))
    verified = checkpoint_state(checkpoint, pin, True)
    device = torch.device("cuda")
    before = memory(device)
    weight = pin["files"]["model.safetensors"]["size"]
    config = SimpleNamespace(**pin["config"])
    domains = {"host": (before["available_ram_bytes"], 2*weight), "device": (before["free_vram_bytes"], weight)}
    gate = feasibility(config.max_position_embeddings, 1, 1, domains, RESERVE)
    boundary = projection(config, plan["boundary"], plan["budget"], 2)
    metadata = dict(checkpoint=verified, before=before, gate=gate, plan=digest(plan),
                    boundary=boundary, torch=str(torch.__version__), transformers=transformers.__version__,
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), domains=domains)
    original = output / "admission.json"
    if original.exists():
        previous = json.loads(original.read_bytes())
        if any(previous[key] != metadata[key] for key in ("plan", "torch", "transformers", "cuda", "gpu")):
            raise ValueError("output directory belongs to another protocol or runtime")
        attempt = 1
        while (output / f"admission-resume-{attempt}.json").exists():
            attempt += 1
        record(output, f"admission-resume-{attempt}", lambda: metadata)
    else:
        record(output, "admission", lambda: metadata)
    print(f"Load admission: {gate}. Host bytes: {before['available_ram_bytes']}.", flush=True)
    if not verified["complete"] or gate != "feasible_estimate":
        return
    target, loading = load_stage(checkpoint, pin["revision"], device, "float16", RESERVE, weight)
    if identity(target) != frozen["tokenizer"] or target.model.config._attn_implementation != "sdpa":
        raise ValueError("runtime differs from the frozen condition")
    fixtures = {}
    for name, data, _, _ in sources():
        expected = next(row for row in frozen["sources"] if row["source"] == name)
        tokens = target.tokenizer.encode(data.decode(), add_special_tokens=False, verbose=False)
        if (sha256(data).hexdigest() != expected["source_sha256"] or any(
                digest(tokens[:n]) != expected["prefixes"][str(n)] for n in plan["lengths"])):
            raise ValueError("frozen input differs")
        fixtures[name] = tokens
    rng = random.Random(2026333)
    data = "\n".join(f"{rng.getrandbits(192):048x}" for _ in range(128)).encode()
    independent = target.tokenizer.encode(data.decode(), add_special_tokens=False)[:256]
    record(output, "load", lambda: dict(loading=loading, tokenizer=identity(target),
           independent=dict(source_sha256=sha256(data).hexdigest(), prefix=digest(independent))))
    record(output, "warmup", lambda: {name: row["status"] for name, row in run_cell(
        target, fixtures["natural"][:256], 16, plan["methods"]).items()})
    budget = plan["budget"]
    for length, repetition, name, order in cells(plan):
        record(output, f"timing-{length}-{repetition}-{name}", lambda: dict(order=order, arms=run_cell(
            target, fixtures[name][:length], budget, order)))
    for length in plan["lengths"]:
        for name in plan["sources"]:
            record(output, f"diagnostics-{length}-{name}", lambda: run_cell(
                target, fixtures[name][:length], budget, plan["methods"], diagnostic=True))
    record(output, "independent-256", lambda: run_cell(target, independent, budget, plan["methods"], diagnostic=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    study(args.checkpoint, args.output)
