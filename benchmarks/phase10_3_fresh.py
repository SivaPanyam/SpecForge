"""Run one isolated arm of the frozen Qwen CUDA boundary probe."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from benchmarks.long_context.config import digest, write_new
from benchmarks.long_context.diagnostics import trace
from benchmarks.long_context.memory import feasibility
from benchmarks.long_context.runner import TailSchedule, methods, timed
from benchmarks.phase10_3 import RESERVE, checkpoint_state, memory_check, sources
from benchmarks.phase3_draft import load_stage, memory
from specforge.generation import GenerationConfig
from specforge.retrieval_index import identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--method", required=True, choices=("cached", "canonical_adaptive", "experimental_mixed_width"))
    parser.add_argument("--pass", dest="pass_name", required=True, choices=("timing", "diagnostics"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plan = json.loads(args.protocol.read_bytes())
    pin = json.loads(args.candidate.read_bytes())
    length, budget = plan["input"], plan["budget"]
    source = plan["source"]

    device = torch.device(plan["device"])
    weight = pin["files"]["model.safetensors"]["size"]
    checkpoint = checkpoint_state(args.checkpoint, pin, True)
    before = memory(device)
    domains = {"host": (before["available_ram_bytes"], 2 * weight),
               "device": (before["free_vram_bytes"], weight)}
    load_status = feasibility(pin["config"]["max_position_embeddings"], 1, 1, domains, RESERVE)
    report = dict(checkpoint=checkpoint, load_admission=load_status, before=before,
                  method=args.method, pass_name=args.pass_name)
    if not checkpoint["complete"] or load_status != "feasible_estimate":
        write_new(args.output, dict(report, status="load_rejected"))
        return

    target, loading = load_stage(args.checkpoint, pin["revision"], device, plan["dtype"], RESERVE, weight)
    config = target.model.config.get_text_config()
    if (config.model_type != pin["config"]["model_type"]
            or config.max_position_embeddings != pin["config"]["max_position_embeddings"]):
        raise ValueError("unexpected model configuration")
    gate = memory_check(config, length, budget, target.model.dtype.itemsize, memory(device), "free_vram_bytes")
    report.update(loading=loading, gate=gate)
    if gate["status"] != "feasible_estimate":
        write_new(args.output, dict(report, status="admission_rejected"))
        return
    name, data, _, _ = next(sources())
    tokens = target.tokenizer.encode(data.decode(), add_special_tokens=False, verbose=False)[:length]
    if (pin["revision"] != plan["revision"] or name != source["source"]
            or sha256(data).hexdigest() != source["source_sha256"]
            or digest(tokens) != source["prefixes"][str(length)]
            or identity(target) != plan["tokenizer"] or target.model.config._attn_implementation != "sdpa"
            or target.model.dtype != torch.float16 or str(target.device) != "cuda:0"):
        raise ValueError("fresh process differs from frozen protocol")
    cfg = GenerationConfig(cache_mode="cached", max_new_tokens=budget, eos_token_ids=(), profile=True, seed=1001)
    run = methods(target, cfg, tokens, RESERVE, 4, TailSchedule())[args.method]
    if args.pass_name == "timing":
        report["result"] = timed(run, device)
    else:
        output, sample = trace(run, length, budget, 8, full_logits=True)
        torch.save(sample, args.output.with_suffix(".pt"))
        report["result"] = dict(output=output, cache=sample["cache"], forwards=sample["forwards"],
                                memory_after=memory(device))
    write_new(args.output, dict(report, status="measured"))


if __name__ == "__main__":
    main()
