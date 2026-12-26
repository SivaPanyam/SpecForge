"""Isolated batched cache-dominance feasibility. Production request paths stay batch one."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from time import perf_counter

import psutil
import torch
import transformers
from transformers import DynamicCache

from benchmarks.long_context.config import digest, write_new
from benchmarks.long_context.memory import cache_inventory, feasibility, geometry, inventory, payload
from benchmarks.long_context.phase10_2 import sources
from benchmarks.phase10_3 import RESERVE, projection
from benchmarks.phase3_draft import PINS, load_stage, memory, verify_checkpoint
from specforge.retrieval_index import identity

PLAN = Path("experiments/phase10/cache-dominance-feasibility-v1/manifest.json")


def occupied_crossover(layers, weight, context, *, batch=1, itemsize=2):
    if weight <= 0 or context < 1:
        raise ValueError("positive weight and context required")
    if payload(layers, context, batch=batch, itemsize=itemsize) <= weight:
        return None
    lo, hi = 1, context
    while lo < hi:
        mid = (lo + hi) // 2
        if payload(layers, mid, batch=batch, itemsize=itemsize) > weight:
            hi = mid
        else:
            lo = mid + 1
    return lo


def ratios(weights, cache, occupied_cap):
    return {
        device: dict(weight=w["storage"], backing=k["storage"], logical=k["logical"],
                     occupied_bytes=min(k["storage"], k["logical"], occupied_cap),
                     backing_ratio=k["storage"]/w["storage"],
                     occupied_ratio=min(k["storage"], k["logical"], occupied_cap)/w["storage"])
        for device, k in cache.items()
        if (w := weights.get(device)) and w["storage"] > 0
    }


def gate(target, batch, length, budget):
    device = target.device
    config = target.model.config.get_text_config()
    before = memory(device)
    estimate = projection(config, length, budget, target.model.dtype.itemsize)
    required = batch * estimate["incremental"]
    domains = {"device": (before["free_vram_bytes"], required),
               "host": (before["available_ram_bytes"], 0)}
    return dict(status=feasibility(config.max_position_embeddings, length, budget, domains, RESERVE),
                batch=batch, incremental=required, reserve=RESERVE, before=before,
                components={k: batch*v for k,v in estimate.items() if k != "reserve"})


def positions(start, width, device):
    return torch.arange(start, start + width, device=device)[None, :]


@torch.inference_mode()
def execute(target, prompts, budget, weights, *, chunk=None, final_only=False, mixed=False, profile=False, diagnostic=False):
    batch, length = len(prompts), len(prompts[0]) if prompts else 0
    if not batch or not length or any(len(row) != length for row in prompts):
        raise ValueError("equal nonempty prompt lengths required")
    device = target.device
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    admission = gate(target, batch, length, budget + (4 if mixed else 0))
    if admission["status"] != "feasible_estimate":
        return dict(status="rejected", admission=admission)
    config = target.model.config.get_text_config()
    torch.cuda.reset_peak_memory_stats(device)
    cache = DynamicCache()
    input_ids = torch.tensor(prompts, device=device)
    forwards = []
    endpoint_free = [admission["before"]["free_vram_bytes"]]

    def forward(ids, start, keep=0):
        width = ids.shape[1]
        end = start + width
        if end > config.max_position_embeddings:
            raise ValueError("forward exceeds native context")
        output = target.model(input_ids=ids, position_ids=positions(start, width, device),
                              attention_mask=torch.ones((batch, end), device=device, dtype=torch.long),
                              past_key_values=cache, use_cache=True, logits_to_keep=keep)
        if output.past_key_values is not cache or any(
                cache.get_seq_length(i) != end for i in range(config.num_hidden_layers)):
            raise RuntimeError("invalid cache ownership or cursor")
        forwards.append(width)
        return output.logits

    def snapshot(occupied):
        observed = cache_inventory(cache)
        if any(n != occupied for n in observed["positions"]):
            raise RuntimeError("occupied cache size differs from cursor")
        cap = payload(geometry(config), occupied, batch=batch, itemsize=target.model.dtype.itemsize)
        endpoint_free.append(torch.cuda.mem_get_info(device)[0])
        return dict(positions_per_request=occupied, occupied_positions=batch*occupied,
                    cache=observed["devices"], dtype=observed["layers"][0][0]["dtype"],
                    same_domain=ratios(weights, observed["devices"], cap))

    interval = chunk or length
    profile_context = (torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU])
                       if profile else nullcontext())
    start_time = perf_counter()
    with profile_context as prof:
        for offset in range(0, length, interval):
            scores = forward(input_ids[:, offset:offset+interval], offset, int(final_only))
            last = scores[:, -1, :].clone()
            del scores
    torch.cuda.synchronize(device)
    prefill = perf_counter()-start_time
    prefill_scores = last.cpu()
    if not torch.isfinite(prefill_scores).all():
        raise RuntimeError("nonfinite prefill logits")
    trace = [prefill_scores] if diagnostic else []
    retained = None
    emitted = [last.argmax(dim=-1)]
    torch.cuda.synchronize(device)
    ttft = perf_counter()-start_time
    before_decode = snapshot(length)
    for offset in range(budget-1):
        cursor = length + offset
        width = min(5, config.max_position_embeddings-cursor) if mixed else 1
        proposal = input_ids[:, -(width-1):] if width > 1 else input_ids[:, :0]
        scores = forward(torch.cat((emitted[-1][:, None], proposal), dim=1), cursor)
        last = scores[:, 0, :].clone()
        del scores
        if width > 1:
            cache.crop(cursor+1)
        if diagnostic:
            trace.append(last.cpu())
            if offset == 0:
                layer = cache.layers[0]
                retained = tuple(t[:, :, -1, :].cpu() for t in (layer.keys, layer.values))
        emitted.append(last.argmax(dim=-1))
    torch.cuda.synchronize(device)
    elapsed = perf_counter()-start_time
    tokens = torch.stack(emitted, dim=1).tolist()
    if not all(0 <= token < config.vocab_size for row in tokens for token in row):
        raise RuntimeError("invalid generated token")
    final = snapshot(length+budget-1)
    after = memory(device)
    process = psutil.Process().memory_info()
    operators = sorted({e.key for e in prof.key_averages() if "attention" in e.key}) if prof else []
    del cache, input_ids, last, emitted
    torch.cuda.synchronize(device)
    cleanup = memory(device)
    return dict(status="measured", admission=admission, before_decode=before_decode, after_decode=final,
                committed=length+budget, pending=1, digest=digest(tokens), widths=forwards,
                prefill_seconds=prefill, ttft_seconds=ttft, seconds=elapsed,
                decode_tokens_per_second=batch*(budget-1)/(elapsed-ttft),
                measured=after, cleanup=cleanup, process_private_bytes=getattr(process,"private",None),
                minimum_endpoint_free=min(endpoint_free), operators=operators,
                prefill_scores=prefill_scores, tokens=tokens, trace=trace, retained=retained)


def study(path, output):
    plan = json.loads(PLAN.read_bytes())
    verify_checkpoint(path, "draft")
    device = torch.device("cuda")
    before = memory(device)
    weight = PINS["draft"][0]
    admission = feasibility(8192, 1, 1, {"host": (before["available_ram_bytes"], 2*weight),
                            "device": (before["free_vram_bytes"], weight)}, RESERVE)
    props = torch.cuda.get_device_properties(device)
    write_new(output/"admission.json", dict(status=admission, before=before, torch=str(torch.__version__),
              transformers=transformers.__version__, cuda=torch.version.cuda, gpu=props.name,
              capability=[props.major,props.minor], native_bf16=torch.cuda.is_bf16_supported(including_emulation=False),
              checkpoint_sha256=PINS["draft"][1], plan=digest(plan)))
    if admission != "feasible_estimate":
        return
    target, load = load_stage(path, plan["revision"], device, "float16", RESERVE, weight)
    config = target.model.config.get_text_config()
    if config._attn_implementation != "sdpa" or target.model.dtype != torch.float16:
        raise RuntimeError("unexpected SDPA or dtype")
    weights = inventory((p,) for p in target.model.parameters())["devices"]
    _, text, _, _ = next(sources())
    ids = target.tokenizer.encode(text.decode(), add_special_tokens=False, verbose=False)
    batch = plan["batch"]
    blocks = [ids[i*512:(i+1)*512] for i in range(batch)]
    if any(len(row) != 512 for row in blocks) or len({tuple(row[:32]) for row in blocks}) != batch:
        raise ValueError("distinct full prompts required")
    write_new(output/"loaded.json", dict(load=load, weights=weights, tokenizer=identity(target),
              layers=len(geometry(config)), queries=config.num_attention_heads,
              context=config.max_position_embeddings, vocab_size=config.vocab_size,
              token_ids={"bos":target.tokenizer.bos_token_id,"eos":target.tokenizer.eos_token_id,
                         "pad":target.tokenizer.pad_token_id},
              inputs={str(n):digest([row[:n] for row in blocks]) for n in plan["contexts"]},
              crossover=occupied_crossover(geometry(config), weights["cuda:0"]["storage"],
                                            config.max_position_embeddings, batch=batch)))
    for n in plan["contexts"]:
        prompts = [row[:n] for row in blocks]
        reference = execute(target, prompts, plan["budget"], weights, profile=n==32)
        if reference["status"] == "measured":
            reference.pop("trace")
            reference.pop("retained")
            reference.pop("prefill_scores")
            reference.pop("tokens")
        write_new(output/f"context-{n}.json", reference)
    for n in (128,384):
        prompts = [row[:n] for row in blocks]
        reference_path = output/f"context-{n}.json"
        reference = json.loads(reference_path.read_bytes())
        if reference["status"] != "measured":
            continue
        repeated = execute(target, prompts, 8, weights)
        if repeated["status"] != "measured" or repeated["digest"] != reference["digest"]:
            raise RuntimeError("nonrepeatable reference")
        repeated.pop("trace")
        repeated.pop("retained")
        scores, tokens = repeated.pop("prefill_scores"), repeated.pop("tokens")
        write_new(output/f"repeat-{n}.json", repeated)
        options = [("width5", dict(mixed=True))]
        if n == 384:
            options += [("last-logit", dict(final_only=True))]
            options += [(f"chunk-{k}",dict(chunk=k,final_only=True)) for k in (128,256,512,1024)]
        for label, kwargs in options:
            row = execute(target, prompts, 8, weights, **kwargs)
            if row["status"] == "measured":
                row.pop("trace")
                row.pop("retained")
                row["prefill_max_abs"] = float((scores.float()-row.pop("prefill_scores").float()).abs().max())
                candidate = row.pop("tokens")
                row["exact_requests"] = sum(x==y for x,y in zip(tokens,candidate))
                row["first_mismatch"] = [next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)
                                         for a,b in zip(tokens,candidate)]
            write_new(output/f"{label}-{n}.json", row)

    for n in (128, 384):
        prompts = [row[:n] for row in blocks]
        cached = execute(target, prompts, plan["budget"], weights, diagnostic=True)
        if cached["status"] != "measured":
            write_new(output/f"aligned-{n}.json", dict(cached=cached))
            continue
        mixed = execute(target, prompts, plan["budget"], weights, mixed=True, diagnostic=True)
        if mixed["status"] != "measured":
            write_new(output/f"aligned-{n}.json", dict(mixed=mixed))
            continue
        aligned = torch.ones(batch, dtype=torch.bool)
        errors, mismatches = [], []
        for step, (left, right) in enumerate(zip(cached["trace"], mixed["trace"])):
            diff = (left.float()-right.float()).abs().amax(dim=1)
            errors.extend(diff[aligned].tolist())
            reference = left.argmax(dim=1)
            candidate = right.argmax(dim=1)
            top = left.float().topk(2).values
            for index in torch.where(aligned & (reference != candidate))[0].tolist():
                mismatches.append(dict(row=index, output_index=step, logit_max_abs=float(diff[index]),
                                       cached_top_two_margin=float(top[index, 0]-top[index, 1])))
            aligned &= reference == candidate
        kv = [(left.float()-right.float()).abs().max().item()
              for left, right in zip(cached["retained"], mixed["retained"])]
        write_new(output/f"aligned-{n}.json", dict(
            status="measured", predictor_count=len(errors), max_logit_abs=max(errors),
            first_mismatches=mismatches, layer_zero_first_retained_kv_max_abs=kv,
            cached_digest=cached["digest"], mixed_digest=mixed["digest"],
            widths=mixed["widths"], minimum_endpoint_free=mixed["minimum_endpoint_free"]))



if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    torch.set_grad_enabled(False)
    study(a.checkpoint,a.output)
