"""Local-only checkpoint and scheduling feasibility for Phase 10.3."""
import argparse
from hashlib import sha1, sha256
import json
from pathlib import Path
import re
from types import SimpleNamespace

import torch

from benchmarks.long_context.config import METHODS, Ledger, digest, hash_file, model_profile, write_new
from benchmarks.long_context.diagnostics import aligned, parity, trace
from benchmarks.long_context.memory import feasibility, geometry, payload
from benchmarks.long_context.phase10_2 import sources
from benchmarks.long_context.runner import ROOT, TailSchedule, methods, timed
from benchmarks.phase3_draft import load_stage, memory
from specforge.generation import GenerationConfig
from specforge.retrieval_index import identity

RESERVE = 256 << 20
LENGTHS = (256, 512, 1024, 2048, 4096)
CANDIDATE = ROOT / "experiments/phase10/cross-model/candidate.json"


def checkpoint_state(directory, pin, authorized):
    if not re.fullmatch(r"[0-9a-f]{40}", pin["revision"]):
        raise ValueError("checkpoint must use a complete commit SHA")
    if directory is None or not authorized:
        return dict(status="blocked_checkpoint_access", complete=False)
    missing = [name for name in pin["files"] if not (directory / name).is_file()]
    if missing:
        return dict(status="blocked_checkpoint_access", complete=False, missing=missing)
    measured = {}
    for name, expected in pin["files"].items():
        path = directory / name
        if path.stat().st_size != expected["size"]:
            return dict(status="checkpoint_identity_rejected", complete=False, file=name)
        if "sha256" in expected:
            checksum = hash_file(path)
            valid = checksum == expected["sha256"]
        else:
            data = path.read_bytes()
            blob = sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
            checksum = sha256(data).hexdigest()
            valid = blob == expected["blob"]
        if not valid:
            return dict(status="checkpoint_identity_rejected", complete=False, file=name)
        measured[name] = checksum
    return dict(status="checkpoint_available", complete=True, sha256=measured)


def projection(config, length, budget, itemsize):
    kv = payload(geometry(config), length + budget, itemsize=itemsize)
    logits = length * config.vocab_size * itemsize
    # Phase 10.2 showed that one dense score buffer underestimated peak workspace.
    workspace = 3 * config.num_attention_heads * length**2 * 4
    return dict(kv=kv, cache_copies=2*kv, logits=logits, workspace=workspace,
                incremental=2*kv+logits+workspace, reserve=RESERVE)


def plan(config, snapshot, domain, itemsize, budget):
    key = "free_vram_bytes" if domain == "cuda" else "available_ram_bytes"
    return [dict(input=n, budget=budget, **memory_check(config, n, budget, itemsize, snapshot, key))
            for n in LENGTHS]


def memory_check(config, length, budget, itemsize, snapshot, key):
    estimate = projection(config, length, budget, itemsize)
    domains = {key: (snapshot.get(key), estimate["incremental"])}
    if key == "free_vram_bytes":
        domains["host"] = (snapshot.get("available_ram_bytes"), 0)
    return dict(status=feasibility(config.max_position_embeddings, length, budget, domains, RESERVE),
                estimate=estimate, observed=domains)


def representation_id(model, checkpoint, *, backend, placement, weight_dtype, kv_dtype, quantization=None):
    return digest(dict(model=model, checkpoint=checkpoint, backend=backend, placement=placement,
                       weight_dtype=weight_dtype, kv_dtype=kv_dtype, quantization=quantization))


def paired(target, tokens, budget):
    device = target.device
    config = target.model.config.get_text_config()
    key = "free_vram_bytes" if device.type == "cuda" else "available_ram_bytes"
    cfg = GenerationConfig(cache_mode="cached", max_new_tokens=budget, eos_token_ids=(),
                           profile=True, seed=1001)
    runs = methods(target, cfg, tokens, RESERVE, 4, TailSchedule())
    results, samples, admission = {}, {}, []
    for pass_name in ("timing", "diagnostics"):
        for name in METHODS:
            gate = memory_check(config, len(tokens), budget, target.model.dtype.itemsize, memory(device), key)
            admission.append(dict(pass_name=pass_name, method=name, **gate))
            if gate["status"] != "feasible_estimate":
                return dict(status="admission_rejected", admission=admission, methods=results)
            try:
                if pass_name == "timing":
                    results[name] = timed(runs[name], device)
                else:
                    output, details = trace(runs[name], len(tokens), budget, 8, full_logits=True)
                    samples[name] = details
                    results[name]["diagnostics"] = aligned(samples["cached"], details)
                    results[name]["trace"] = details["forwards"]
                    results[name]["cache_storage"] = details["cache"]
                    results[name]["replay_parity"] = parity(results[name]["output"], output, len(tokens))
            except (ValueError, RuntimeError, OSError) as error:
                return dict(status="arm_failed", admission=admission, methods=results, error=str(error))
    for row in results.values():
        row["parity"] = parity(results["cached"]["output"], row["output"], len(tokens))
    wide = any(step["input_positions"] > 1 for step in results["experimental_mixed_width"]["forwards"][1:])
    replay_ok = all(row["replay_parity"]["exact"] for row in results.values())
    return dict(status="evaluated" if wide and replay_ok else "invalid_pair",
                mixed_width=wide, admission=admission, methods=results)


def execute(args):
    pin = json.loads(args.candidate.read_bytes())
    snapshot = checkpoint_state(args.checkpoint, pin, args.authorized_local)
    device = torch.device(args.device)
    before = memory(device)
    config = SimpleNamespace(**pin["config"])
    weight = pin["files"]["model.safetensors"]["size"]
    # Separate host staging estimate and device residency. Neither is a measured loading peak.
    loads = {"host": (before["available_ram_bytes"], 2*weight)}
    if device.type == "cuda":
        loads["device"] = (before["free_vram_bytes"], weight)
    report = dict(checkpoint=snapshot, hardware=before, device=args.device,
                  weight_file_bytes=weight, load_domains=loads,
                  load_estimate=feasibility(config.max_position_embeddings, 1, 1, loads, RESERVE),
                  kv_bytes_per_position=payload(geometry(config), 1),
                  analytical_matrix=[dict(input=n, budget=args.budget, **projection(config,n,args.budget,2))
                                     for n in LENGTHS])
    if snapshot["complete"] and report["load_estimate"] == "feasible_estimate":
        try:
            target, loading = load_stage(args.checkpoint, pin["revision"], device, args.dtype, RESERVE, weight)
            actual = target.model.config.get_text_config()
            profile = model_profile(target, pin["identifier"])
            if (geometry(actual) != geometry(config) or actual.vocab_size != config.vocab_size
                    or actual.max_position_embeddings != config.max_position_embeddings
                    or profile["backend"] != "sdpa" or profile["offloading"] or profile["quantization"]
                    or profile["weight_dtype"] != "torch."+args.dtype):
                raise ValueError("runtime profile differs from pinned dense SDPA configuration")
            fingerprint = identity(target)
            report.update(model_loaded=True, load=loading, model=profile, tokenizer=fingerprint,
                          matrix=plan(actual, memory(device), device.type, target.model.dtype.itemsize, args.budget))
            if args.smoke or args.paired:
                fixtures = []
                for name, data, label, license_name in sources():
                    ids = target.tokenizer.encode(data.decode(), add_special_tokens=False, verbose=False)
                    fixtures.append((name, ids, label, license_name, sha256(data).hexdigest()))
                if args.smoke:
                    ids = fixtures[0][1][:256]
                    cfg = GenerationConfig(cache_mode="cached", max_new_tokens=16,
                                           eos_token_ids=(), profile=True, seed=1001)
                    gate = memory_check(actual, 256, 16, target.model.dtype.itemsize, memory(device),
                                        "free_vram_bytes" if device.type == "cuda" else "available_ram_bytes")
                    report["cache_smoke"] = dict(admission=gate)
                    if gate["status"] == "feasible_estimate":
                        run = methods(target, cfg, ids, RESERVE, 4, TailSchedule())["cached"]
                        row = timed(run, device)
                        report["cache_smoke"]["result"] = row
                        if memory_check(actual, 256, 16, target.model.dtype.itemsize, memory(device),
                                        "free_vram_bytes" if device.type == "cuda" else "available_ram_bytes")["status"] == "feasible_estimate":
                            _, sample = trace(run, 256, 16, 8)
                            report["cache_smoke"]["storage"] = sample["cache"]
                if args.paired:
                    selection = [dict(source=n, label=l, license=lic, sha256=h,
                                      prefixes={str(k):digest(ids[:k]) for k in LENGTHS if len(ids) >= k})
                                 for n,ids,l,lic,h in fixtures]
                    ledger = Ledger(args.output.parent, dict(phase="10.3", model=profile, tokenizer=fingerprint,
                                    checkpoint=snapshot, representation=representation_id(pin["identifier"], pin["revision"],
                                        backend=profile["backend"], placement=profile["placement"],
                                        weight_dtype=profile["weight_dtype"], kv_dtype=profile["expected_kv_dtype"]),
                                    sources=selection, lengths=list(LENGTHS),
                                    candidate_sha256=hash_file(args.candidate),
                                    budget=args.budget, repetitions=1, schedule=list(METHODS),
                                    reserve=RESERVE, seed=1001, diagnostics={"rows":args.budget,"channels":8},
                                    runtime={"torch":str(torch.__version__),"device":str(device)}))
                    for length in LENGTHS:
                        for index, (name, ids, *_) in enumerate(fixtures):
                            file = ledger.begin(f"{length}-{args.budget}-{index}")
                            if file:
                                result = (paired(target, ids[:length], args.budget)
                                          if len(ids) >= length and length+args.budget <= profile["effective_limit"]
                                          else dict(status="unsupported_context_or_source"))
                                write_new(file, dict(experiment_id=ledger.id, source=name, input=length,
                                                     budget=args.budget, **result))
                    report["paired_experiment"] = ledger.id
        except (ValueError, RuntimeError, OSError) as error:
            report["execution_error"] = str(error)
    return report


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=CANDIDATE)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--authorized-local", action="store_true")
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("bfloat16","float16"), default="float16")
    parser.add_argument("--budget", type=int, choices=(16,32,128), default=16)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--smoke", action="store_true")
    scope.add_argument("--paired", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_new(args.output, execute(args))


if __name__ == "__main__":
    cli()
