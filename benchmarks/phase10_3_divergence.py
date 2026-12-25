"""Bounded Phase 10.3.1 comparisons on the pinned local Qwen snapshot."""

import argparse
from contextlib import ExitStack, nullcontext
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmarks.long_context.config import METHODS, digest, write_new
from benchmarks.long_context.diagnostics import parity, trace
from benchmarks.long_context.memory import feasibility
from benchmarks.long_context.phase10_2 import sources
from benchmarks.long_context.runner import TailSchedule, methods
from benchmarks.phase10_3 import RESERVE, checkpoint_state, memory_check
from benchmarks.phase3_draft import PINS, load_stage, memory, verify_checkpoint
from specforge.generation import GenerationConfig
from specforge.kv_cache import RequestCache
from specforge.retrieval_index import identity

ROOT = Path("experiments/phase10")
PIN = ROOT / "qwen25-v1/checkpoint.json"
INPUTS = ROOT / "qwen25-v1/inputs.json"
PROTOCOL = ROOT / "numerical-divergence-v1/manifest.json"


def difference(reference, candidate):
    if reference.shape != candidate.shape:
        raise ValueError("comparison requires the same aligned shape")
    a, b = reference.double(), candidate.double()
    delta = torch.where(a == b, 0.0, (a - b).abs())
    scale = a.abs().max().item()
    error = delta.max().item()
    return dict(max_abs=error, relative_linf=error / scale if 0 < scale < float("inf") else None,
                differing=int((a != b).sum()), elements=a.numel())


def earliest_difference(operations):
    return next((row["operation"] for row in operations if row["differing"]), None)


def leaders(logits):
    values, indices = logits.double().topk(2)
    return dict(top=values.tolist(), top_ids=indices.tolist(), selected=int(logits.argmax()),
                margin=float(values[0] - values[1]))


def margin_row(reference, candidate):
    if not (torch.isfinite(reference).all() and torch.isfinite(candidate).all()):
        raise ValueError("logit stability requires finite scores")
    base, other = leaders(reference), leaders(candidate)
    error = difference(reference, candidate)
    stable = base["margin"] > 2 * error["max_abs"]
    changed = base["selected"] != other["selected"]
    if stable and changed:
        raise ValueError("strict stability bound contradicted by aligned logits")
    base_ranks = {token: 1 + int((candidate > candidate[token]).sum()) for token in base["top_ids"]}
    return dict(reference=base, candidate=other, error=error, strict_bound=stable,
                changed=changed, cached_top_ids_competition_ranks_in_candidate=base_ranks)


def aligned_margins(reference, candidate):
    return [dict(position=p, **margin_row(reference["scores"][p], candidate["scores"][p]))
            for p, row in reference["rows"].items()
            if p in candidate["rows"] and row["history"] == candidate["rows"][p]["history"]]


def observed_replay(target, tokens, outputs):
    cfg = GenerationConfig(cache_mode="cached", max_new_tokens=16, eos_token_ids=(), profile=True, seed=1001)
    runs = methods(target, cfg, tokens, RESERVE, 4, TailSchedule())
    original = RequestCache._score
    capture = {}
    widths = {}
    aligned_ids = {}
    comparisons = {}
    excluded = {}
    expected_token = outputs["cached"][0]
    if outputs["experimental_mixed_width"][0] != expected_token:
        return dict(status="no_shared_first_generated_token")
    for method in ("cached", "experimental_mixed_width"):
        gate = secure_gate(target, len(tokens))
        if gate["status"] != "feasible_estimate":
            return dict(status="admission_rejected", gate=gate)
        rows = {}
        excluded[method] = 0

        def score(cache, ids, mask, start):
            if start != len(tokens) or rows:
                return original(cache, ids, mask, start)
            if int(ids[0, 0]) != expected_token:
                excluded[method] += 1
                return original(cache, ids, mask, start)
            widths[method] = ids.shape[1]
            aligned_ids[method] = int(ids[0, 0])
            with ExitStack() as stack:
                capture_modules(target.model, stack, rows, ids.shape[1])
                return original(cache, ids, mask, start)
        with patch.object(RequestCache, "_score", score):
            output = runs[method]().generated_token_ids
        capture[method] = rows
        comparisons[method] = tuple(output) == tuple(outputs[method])
    if (len(widths) != 2 or aligned_ids["cached"] != aligned_ids["experimental_mixed_width"]
            or not all(comparisons.values())):
        return dict(status="invalid_instrumentation", outputs_unchanged=comparisons, widths=widths)
    rows = compare_capture(capture["cached"], capture["experimental_mixed_width"])
    return dict(status="measured", position=len(tokens), outputs_unchanged=comparisons, widths=widths,
                provisional_histories_excluded=excluded,
                earliest=earliest_difference(rows),
                operations=rows)


def secure_gate(target, length, budget=16):
    return memory_check(target.model.config.get_text_config(), length, budget, target.model.dtype.itemsize,
                        memory(target.device), "free_vram_bytes" if target.device.type == "cuda" else "available_ram_bytes")


def replay(target, tokens, capture_length, budget=16):
    cfg = GenerationConfig(cache_mode="cached", max_new_tokens=budget, eos_token_ids=(), profile=True, seed=1001)
    runs = methods(target, cfg, tokens, RESERVE, 4, TailSchedule())
    outputs, margins, summaries, gate = {}, {}, {}, {}
    reference = None
    for method in METHODS:
        gate[method] = secure_gate(target, len(tokens), budget)
        if gate[method]["status"] != "feasible_estimate":
            return dict(status="admission_rejected", gates=gate, methods=summaries), outputs
        output, observed = trace(runs[method], capture_length, budget, 8, full_logits=True)
        outputs[method] = output
        if reference is None:
            reference = observed
        margins[method] = aligned_margins(reference, observed)
        summaries[method] = dict(output=output, parity=parity(outputs["cached"], output, len(tokens)),
                                 forwards=observed["forwards"], retained=observed["cache"],
                                 crops=observed["rollback"], margins=margins[method])
    return dict(status="measured", gates=gate, methods=summaries), outputs


def sample_cache(cache, position):
    return torch.stack([tensor[0, :, position, :].cpu() for layer in cache.storage for tensor in layer[:2]])


def capture_modules(model, stack, rows, width):
    selected = {"embed_tokens", "rotary_emb", "input_layernorm", "post_attention_layernorm",
                "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                "self_attn", "mlp", "norm", "lm_head"}
    layers = model.model.layers
    def hook(name):
        def record(_module, args, output):
            values = output if isinstance(output, tuple) else (output,)
            if name.endswith(("input_layernorm", "o_proj")):
                values = (args[0], *values)
            for index, tensor in enumerate(values):
                if isinstance(tensor, torch.Tensor) and tensor.ndim == 3 and tensor.shape[1] == width:
                    rows[f"{name}:{index}"] = (tensor[:, 0, :].detach().cpu().clone(), list(tensor.shape))
        return record
    for name, module in model.named_modules():
        if name.rsplit(".", 1)[-1] in selected or module in layers:
            handle = module.register_forward_hook(hook(name))
            stack.callback(handle.remove)


def compare_capture(reference, candidate):
    return [dict(operation=name, reference_shape=shape, candidate_shape=candidate[name][1],
                 dtype=str(value.dtype), **difference(value, candidate[name][0]))
            for name, (value, shape) in reference.items() if name in candidate]


@torch.inference_mode()
def width_case(target, prefix, continuation, width, *, observe=True, profile=False):
    end = len(prefix)
    device = target.device
    rows = {}
    with RequestCache(target.model, end + len(continuation) + 1, end) as cache:
        ids = torch.tensor([prefix], device=device)
        cache.forward(ids, torch.ones_like(ids))
        before = sample_cache(cache, end - 1)
        cache.commit_token()
        with cache.transaction() as tx:
            with ExitStack() as stack:
                if observe:
                    capture_modules(target.model, stack, rows, width)
                prof = stack.enter_context(torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU])) if profile else None
                logits = tx.append(continuation[:width])[0].cpu()
            pre_crop = sample_cache(cache, end)
            tx.commit(end + 1, end + 1)
        post_crop = sample_cache(cache, end)
        cache.commit_token()
        token = torch.tensor([[continuation[1]]], device=device)
        subsequent = cache.forward(token, torch.ones((1, end + 2), dtype=torch.long, device=device)).cpu()
        operators = [x.key for x in prof.key_averages() if "attention" in x.key] if prof else []
        return dict(width=width, rows=rows, logits=logits, before=before, pre_crop=pre_crop,
                    post_crop=post_crop, subsequent=subsequent, operators=operators,
                    crop_change=difference(pre_crop, post_crop), cursor=asdict(cache.position))


def width_sweep(target, prefix, continuation, widths):
    rows = []
    base = None
    for width in widths:
        gate = secure_gate(target, len(prefix))
        if gate["status"] != "feasible_estimate":
            rows.append(dict(width=width, status="admission_rejected", gate=gate))
            if width == 1:
                break
            continue
        probed = width_case(target, prefix, continuation, width, profile=True)
        plain = width_case(target, prefix, continuation, width, observe=False)
        stable = all(torch.equal(probed[key], plain[key]) for key in ("logits", "post_crop", "subsequent"))
        if base is None:
            if width != 1 or not stable:
                rows.append(dict(width=width, status="unusable_reference", gate=gate))
                break
            base = probed
        ops = compare_capture(base["rows"], probed["rows"])
        rows.append(dict(width=width, status="measured" if stable else "instrumentation_changed",
                         gate=gate, position=len(prefix), operators=probed["operators"], operations=ops,
                         earliest=earliest_difference(ops),
                         initial_cache=difference(base["before"], probed["before"]),
                         initial_logits=margin_row(base["logits"], probed["logits"]),
                         pre_crop=difference(base["pre_crop"], probed["pre_crop"]),
                         post_crop=difference(base["post_crop"], probed["post_crop"]),
                         crop_change=probed["crop_change"], cursor=probed["cursor"],
                         subsequent_logits=margin_row(base["subsequent"], probed["subsequent"])))
    return rows


def run(args, result):
    pin = json.loads(PIN.read_bytes())
    frozen = json.loads(INPUTS.read_bytes())
    protocol = json.loads(PROTOCOL.read_bytes())
    checkpoint = checkpoint_state(args.checkpoint, pin, True)
    device = torch.device(args.device)
    before = memory(device)
    weight = pin["files"]["model.safetensors"]["size"]
    resident = weight * (2 if args.dtype == "float32" else 1)
    domains = {"host": (before["available_ram_bytes"], 2 * resident)}
    if device.type == "cuda":
        domains["device"] = (before["free_vram_bytes"], resident)
    status = feasibility(pin["config"]["max_position_embeddings"], 1, 1, domains, RESERVE)
    result.update(checkpoint=checkpoint, before=before, load_admission=status,
                  torch=str(torch.__version__), transformers=transformers.__version__,
                  runtime=dict(device=args.device, dtype=args.dtype, backend=args.backend,
                               gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                               cuda=torch.version.cuda))
    if status != "feasible_estimate" or not checkpoint["complete"]:
        return
    if args.dtype == "bfloat16" and device.type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        result["unsupported"] = "native CUDA BF16 unavailable"
        return
    target, load = load_stage(args.checkpoint, pin["revision"], device, args.dtype, RESERVE, resident)
    result["load"] = load
    if args.matrix:
        for item in protocol["resident_matrix"]:
            args.length, args.backend = item["length"], item["backend"]
            torch.cuda.empty_cache()
            cell = dict(result, length=args.length, runtime=dict(result["runtime"], backend=args.backend),
                        condition_before=memory(device))
            try:
                run_loaded(args, cell, target, frozen, item["widths"])
            except (RuntimeError, ValueError, OSError) as error:
                cell["error"] = str(error)
            write_new(args.output.with_name(f"matrix-{args.backend}-{args.length}.json"), cell)
        result["matrix_complete"] = True
    else:
        run_loaded(args, result, target, frozen, protocol["widths"])


def run_loaded(args, result, target, frozen, widths):
    name, data, _, _ = next(row for row in sources() if row[0] == "low_overlap")
    source = next(row for row in frozen["sources"] if row["source"] == name)
    ids = target.tokenizer.encode(data.decode(), add_special_tokens=False, verbose=False)
    tokens = ids[:args.length]
    if (identity(target) != frozen["tokenizer"] or sha256(data).hexdigest() != source["source_sha256"]
            or digest(tokens) != source["prefixes"][str(args.length)] or target.metadata.dtype != args.dtype):
        raise ValueError("frozen Qwen identity differs")
    result["prefix"] = digest(tokens)
    target.model.set_attn_implementation("eager" if args.backend == "eager" else "sdpa")
    variants = {"math": SDPBackend.MATH, "efficient": SDPBackend.EFFICIENT_ATTENTION,
                "flash": SDPBackend.FLASH_ATTENTION, "cudnn": SDPBackend.CUDNN_ATTENTION}
    backend = sdpa_kernel(variants[args.backend]) if args.backend in variants else nullcontext()
    with backend:
        report, outputs = replay(target, tokens, args.length)
        result["replay"] = report
        if report["status"] == "measured":
            if args.device == "cuda" and args.dtype == "float16" and args.backend == "auto":
                result["instrumented_replay"] = observed_replay(target, tokens, outputs)
            if not args.replay_only:
                result["widths"] = width_sweep(target, tokens, outputs["cached"], widths)
    result["after"] = memory(target.device)


def smol_control(args, result):
    config = json.loads((args.checkpoint / "config.json").read_bytes())
    weight = PINS[args.smol][0]
    device = torch.device(args.device)
    before = memory(device)
    resident = weight * (2 if args.dtype == "float32" else 1)
    domains = {"host": (before["available_ram_bytes"], 2 * resident)}
    if device.type == "cuda":
        domains["device"] = (before["free_vram_bytes"], resident)
    status = feasibility(config["max_position_embeddings"], args.length, 16, domains, RESERVE)
    revision = {"draft": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2",
                "target": "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"}[args.smol]
    verify_checkpoint(args.checkpoint, args.smol)
    result.update(revision=revision, sha256=PINS[args.smol][1], before=before, load_admission=status,
                  runtime=dict(device=args.device, dtype=args.dtype, backend="auto", cuda=torch.version.cuda),
                  torch=str(torch.__version__), transformers=transformers.__version__)
    if status != "feasible_estimate":
        return
    target, load = load_stage(args.checkpoint, revision, device, args.dtype, RESERVE, resident)
    result["load"] = load
    _, data, _, _ = next(row for row in sources() if row[0] == "low_overlap")
    tokens = target.tokenizer.encode(data.decode(), add_special_tokens=False, verbose=False)[:args.length]
    result.update(prefix=digest(tokens), source_sha256=sha256(data).hexdigest(), tokenizer=identity(target))
    report, outputs = replay(target, tokens, args.length)
    result["replay"] = report
    if report["status"] == "measured":
        result["widths"] = width_sweep(target, tokens, outputs["cached"], (1, 5))
    result["after"] = memory(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--smol", choices=("draft", "target"))
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--replay-only", action="store_true")
    parser.add_argument("--length", type=int, choices=(256, 512, 1024), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    parser.add_argument("--backend", choices=("auto", "math", "efficient", "flash", "cudnn", "eager"), default="auto")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.matrix and (args.device != "cuda" or args.dtype != "float16" or args.smol or args.replay_only):
        parser.error("--matrix requires the full Qwen CUDA FP16 condition")
    result = dict(length=args.length)
    try:
        (smol_control if args.smol else run)(args, result)
    except (RuntimeError, ValueError, OSError) as error:
        result["error"] = str(error)
    write_new(args.output, result)


if __name__ == "__main__":
    main()
