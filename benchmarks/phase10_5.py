"""Experimental fixed-batch greedy verification with synchronized commitment."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from time import perf_counter

import torch
import transformers
from transformers import DynamicCache

from benchmarks.long_context.config import digest, write_new
from benchmarks.long_context.memory import cache_inventory, feasibility, geometry, inventory, payload
from benchmarks.phase10_4 import execute, gate, positions, ratios, sources
from benchmarks.phase3_draft import PINS, load_stage, memory, verify_checkpoint
from benchmarks.phase10_3 import RESERVE
from specforge.retrieval_index import identity

from benchmarks.phase10_5_protocol import METHODS, ROOT, select_cells

HISTORY = ROOT.parent / "cache-dominance-feasibility-v1"


def persist(path, value):
    """Publish a complete cell without replacing a concurrent writer's result."""
    with TemporaryDirectory(dir=path.parent,prefix=".phase10-5-") as directory:
        temp = Path(directory)/path.name
        write_new(temp,value)
        if os.name == "nt":
            temp.rename(path)
        else:
            os.link(temp,path)


def propose(history, width):
    for end in range(len(history)-width-1, 2, -1):
        if history[end-3:end] == history[-3:]:
            return history[end:end+width]
    return history[-width:]


def common_commit(predictions, proposals):
    """Each row commits its shared accepted prefix plus a target-selected token."""
    counts = predictions[:, :proposals.shape[1]].eq(proposals).cumprod(dim=1).sum(dim=1)
    return int(counts.min())+1, counts.tolist()


def validate(prompts, budget, context, eos, active):
    length = len(prompts[0]) if prompts else 0
    if not length or any(len(row) != length for row in prompts):
        raise ValueError("equal nonempty unpadded rows required")
    if eos is not None or active is not None:
        raise ValueError("experimental fixed-batch protocol requires EOS disabled and all rows active")
    if budget < 1 or length+budget > context:
        raise ValueError("generation exceeds context or invalid token budget")
    return length


def greedy(scores):
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite target logits")
    return scores.argmax(dim=-1)


@torch.inference_mode()
def decode(target, prompts, budget, method, weights, *, diagnostic=False, eos=None, active=None,
           cancelled=lambda: False, profile=False, width_one_replay=False):
    model, device = target.model, target.device
    config = model.config.get_text_config()
    length = validate(prompts, budget, config.max_position_embeddings, eos, active)
    batch = len(prompts)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    admission = gate(target, batch, length, budget + (4 if method == "mixed" else 0))
    if admission["status"] != "feasible_estimate":
        return dict(status="rejected", admission=admission,
                    gpu_shortfall=max(0, admission["incremental"]+RESERVE-admission["before"]["free_vram_bytes"]))
    torch.cuda.reset_peak_memory_stats(device)
    cache = DynamicCache()
    layers = geometry(config)
    if len(weights) != 1:
        raise ValueError("fixed-batch protocol requires one resident memory domain")
    domain = next(iter(weights))
    widths, boundaries, traces = [], [], []
    provisional_bytes = 0
    proposals_issued = [0]*batch
    accepted = [0]*batch
    rejected = [0]*batch
    withheld = [0]*batch
    proposal_seconds = 0.
    prefill_seconds = 0.
    generated = [[] for _ in prompts]
    histories = [list(prompt) for prompt in prompts]
    advisory = [[] for _ in prompts]

    def forward(rows, cursor):
        if cancelled():
            raise InterruptedError("batch cancelled")
        width = rows.shape[1]
        end = cursor+width
        output = model(input_ids=rows, position_ids=positions(cursor,width,device),
                       attention_mask=torch.ones((batch,end),device=device,dtype=torch.long),
                       past_key_values=cache, use_cache=True, logits_to_keep=0)
        if output.past_key_values is not cache or any(cache.get_seq_length(i) != end for i in range(len(layers))):
            raise RuntimeError("cache ownership or cursor changed")
        widths.append(width)
        return output.logits

    def snapshot(cursor):
        observed = cache_inventory(cache)["devices"]
        cap = payload(layers,cursor,batch=batch,itemsize=model.dtype.itemsize)
        counted = ratios(weights,observed,cap)[domain]
        return dict(cursor=cursor, **counted)

    def record(cursor, logits, committed, width):
        if not diagnostic:
            return
        for index in range(committed):
            traces.append((logits[:,index,:].cpu(),
                           torch.stack([tensor[:, :1, cursor+index, :8].cpu()
                                        for layer in cache.layers for tensor in (layer.keys,layer.values)]),
                           width))

    try:
        start = perf_counter()
        context = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) if profile else nullcontext()
        with context as prof:
            scores = forward(torch.tensor(prompts,device=device),0)
        last = scores[:,-1:,:].clone()
        del scores
        torch.cuda.synchronize(device)
        prefill_seconds = perf_counter()-start
        first = greedy(last).flatten().tolist()
        for row, token in enumerate(first):
            generated[row].append(token)
            histories[row].append(token)
        ttft = perf_counter()-start
        record(length-1,last,1,length)
        del last
        cursor = length
        boundaries.append(snapshot(cursor))
        while len(generated[0]) < budget:
            remaining = budget-len(generated[0])
            pending = [[row[-1]] for row in generated]
            wide = method == "mixed" and not (width_one_replay and widths[-1] > 1 and len(widths)>1)
            width = min(5,remaining) if wide else 1
            if method != "cached":
                then = perf_counter()
                for row in range(batch):
                    if method == "mixed" and width > 1:
                        advisory[row] = propose(histories[row],width-1)
                        proposals_issued[row] += width-1
                    elif method == "canonical" and not advisory[row]:
                        advisory[row] = propose(histories[row],min(4,remaining))
                proposal_seconds += perf_counter()-then
            offered = torch.tensor(advisory,device=device) if width > 1 else None
            rows = [p+a for p,a in zip(pending,advisory)] if width > 1 else pending
            scores = forward(torch.tensor(rows,device=device),cursor)
            choices = greedy(scores)
            commit, counts = common_commit(choices,offered) if width > 1 else (1,[0]*batch)
            if width > 1:
                provisional_bytes = max(provisional_bytes,
                    payload(layers,width-commit,batch=batch,itemsize=model.dtype.itemsize))
                cache.crop(cursor+commit)
            record(cursor,scores,commit,width)
            for row, tokens in enumerate(choices[:,:commit].tolist()):
                if width > 1:
                    accepted[row] += commit-1
                    failed = int(counts[row] == commit-1 and commit < width)
                    rejected[row] += failed
                    withheld[row] += width-commit-failed
                elif method == "canonical":
                    proposals_issued[row] += 1
                    if advisory[row].pop(0) == tokens[0]:
                        accepted[row] += 1
                    else:
                        rejected[row] += 1
                        advisory[row].clear()
                generated[row].extend(tokens)
                histories[row].extend(tokens)
            del scores, choices
            cursor += commit
            if any(cache.get_seq_length(i) != cursor for i in range(len(layers))):
                raise RuntimeError("cache crop failed")
            boundaries.append(snapshot(cursor))
        torch.cuda.synchronize(device)
        seconds = perf_counter()-start
        measured = memory(device)
        operators = sorted({e.key for e in prof.key_averages() if "attention" in e.key}) if prof else []
    finally:
        del cache
        torch.cuda.synchronize(device)
    return dict(status="measured", admission=admission, method=method, digest=digest(generated),
                tokens=generated, traces=traces, widths=widths, boundaries=boundaries,
                proposed=proposals_issued, accepted=accepted, rejected=rejected, withheld=withheld,
                pending=1, provisional_payload_max=provisional_bytes, measured=measured,
                cleanup=memory(device), prefill_seconds=prefill_seconds, ttft=ttft, seconds=seconds,
                proposal_seconds=proposal_seconds, operators=operators)


def compare(reference, candidate):
    out = []
    for index,(left,right) in enumerate(zip(reference["tokens"],candidate["tokens"],strict=True)):
        mismatch = next((i for i,(a,b) in enumerate(zip(left,right,strict=True)) if a != b),None)
        out.append(dict(row=index,digest=digest(right),first_mismatch=mismatch))
    return out


def diagnose(reference, candidate, parity):
    report = []
    for step,(left,right) in enumerate(zip(reference["traces"],candidate["traces"],strict=True)):
        aligned = [r["row"] for r in parity if r["first_mismatch"] is None or r["first_mismatch"] >= step]
        if not aligned:
            break
        a, b = left[0][aligned].float(), right[0][aligned].float()
        error = (a-b).abs()
        top = a.topk(2).values
        other = b.topk(2).values
        margin = top[:,0]-top[:,1]
        maxima = error.amax(dim=1)
        kv = (left[1][:,aligned].float()-right[1][:,aligned].float()).abs().reshape(-1,2,len(aligned),8)
        evidence = [dict(row=row,error=float(maxima[i]),margin=float(margin[i]),
                         candidate_margin=float(other[i,0]-other[i,1]),
                         cached_choice=int(a[i].argmax()),candidate_choice=int(b[i].argmax()),
                         certified=bool(margin[i] > 2*maxima[i])) for i,row in enumerate(aligned)]
        report.append(dict(step=step,width=right[2],aligned=len(aligned), max_abs=float(maxima.max()),
                           mean_abs=float(error.mean()), certified=int((margin > 2*maxima).sum()),
                           kv_layer_kv_max=kv.amax(dim=(2,3)).tolist(),
                           mismatch=[item for item in evidence if parity[item["row"]]["first_mismatch"] == step],
                           predictors=evidence))
    return report


def setup(target):
    corpus = list(sources())
    batches, rows = [], []
    for cohort in range(2):
        inputs, provenance = [], []
        for row in range(32):
            name, blob, origin, license_name = corpus[row%5]
            slot = cohort*8+row//5
            # Separate the natural evaluation blocks from historical tokens 0..16383.
            if name == "natural":
                offset = 16384+slot*384
            else:
                offset = slot*384
            if name == "repetitive":
                rng = random.Random(61105+cohort*32+row)
                motif = " ".join(rng.sample("red blue green silver black white rose gold stone brick grain leaf".split(),6))
                blob = ((motif+" ")*512).encode()
                origin = "Phase 10.5 seeded repetition control"
                offset = 0
            ids = target.tokenizer.encode(blob.decode(),add_special_tokens=False,verbose=False)[offset:offset+384]
            if len(ids) != 384:
                raise ValueError(f"source too short: {name}, {slot}")
            inputs.append(ids)
            provenance.append(dict(row=row, category=name, origin=origin, license=license_name,
                                   source_sha256=sha256(blob).hexdigest(), offset=offset, prefix_sha256=digest(ids)))
        batches.append(inputs)
        rows.append(provenance)
    if len({tuple(row) for batch in batches for row in batch}) != 64:
        raise ValueError("duplicate evaluation rows")
    return batches, rows


def run(checkpoint, out, *, regression_only=False, prepare=False, followup=False):
    plan = json.loads((ROOT/"manifest.json").read_bytes())
    verify_checkpoint(checkpoint,"draft")
    device = torch.device("cuda")
    before = memory(device)
    size = PINS["draft"][0]
    status = feasibility(8192,1,1,{"host":(before["available_ram_bytes"],2*size),
                                 "device":(before["free_vram_bytes"],size)},RESERVE)
    if status != "feasible_estimate":
        raise RuntimeError(f"checkpoint admission failed: {status}; {before}")
    target, loading = load_stage(checkpoint,plan["revision"],device,"float16",RESERVE,PINS["draft"][0])
    config = target.model.config.get_text_config()
    if config._attn_implementation != "sdpa" or target.model.dtype != torch.float16:
        raise RuntimeError("unexpected execution backend or dtype")
    weights = inventory((p,) for p in target.model.parameters())["devices"]
    name = torch.cuda.get_device_name(device)
    case_inputs, sources_manifest = setup(target)
    frozen = dict(plan=digest(plan), provenance=sources_manifest, tokenizer=identity(target),
                  runtime=dict(torch=str(torch.__version__), transformers=transformers.__version__,
                               cuda=torch.version.cuda, device=name),
                  prefix_hashes={str(n):[digest([row[:n] for row in rows]) for rows in case_inputs]
                                 for n in (128,256,358,364,365,384)})
    if prepare:
        write_new(ROOT/"inputs.json",frozen)
        return
    if frozen != json.loads((ROOT/"inputs.json").read_bytes()):
        raise ValueError("execution does not match frozen inputs")
    identity_path = out/"loaded.json"
    run_identity = dict(weights=weights,inputs=digest(frozen),sha256=PINS["draft"][1])
    if not identity_path.exists():
        persist(identity_path,dict(load=loading,**run_identity))
    initial = json.loads(identity_path.read_bytes())
    if any(initial.get(key) != value for key,value in run_identity.items()):
        raise ValueError("existing run belongs to a different checkpoint or protocol")
    historical = json.loads((HISTORY/"summary.json").read_bytes())
    natural = next(sources())[1]
    ids = target.tokenizer.encode(natural.decode(),add_special_tokens=False,verbose=False)
    for n in (128,358,384):
        path = out/f"regression-{n}.json"
        if not path.exists():
            prompts = [ids[row*512:row*512+n] for row in range(32)]
            cached = decode(target,prompts,8,"cached",weights)
            canonical = decode(target,prompts,8,"canonical",weights)
            control = execute(target,prompts,8,weights,mixed=True) if n!=358 else None
            if control and control["status"] == "measured":
                for key in ("prefill_scores","retained","trace","tokens"):
                    control.pop(key)
            for result in (cached,canonical):
                result.pop("traces",None)
                result.pop("tokens",None)
            passed = (cached.get("digest") == historical[f"context-{n}"]["digest"] == canonical.get("digest")
                      and (control is None or control.get("digest") == historical[f"width5-{n}"]["digest"])
                      and (n!=358 or cached["boundaries"][-1]["occupied_bytes"] == 269107200))
            persist(path,dict(passed=passed,cached=cached,canonical=canonical,historical_width5=control))
        if not json.loads(path.read_bytes())["passed"]:
            raise RuntimeError(f"pretrained regression gate failed: {path}")
    if regression_only:
        return
    if followup:
        control = json.loads((ROOT/"followup-manifest.json").read_bytes())
        combinations = control["matched_prefill"]
        offset = control["matched_source_token_offset"]
        matched = [ids[offset+i*1536:offset+(i+1)*1536] for i in range(32)]
        if any(len(row) != 1536 for row in matched) or len({tuple(row[:384]) for row in matched}) != 32:
            raise ValueError("matched-occupancy controls require distinct complete rows")
        identity_path = out/"matched-inputs.json"
        inputs = dict(manifest=digest(control), tokenizer=identity(target), prefixes={
            f"{batch}-{n}":digest([row[:n] for row in matched[:batch]]) for batch,n in combinations})
        if not identity_path.exists():
            persist(identity_path,inputs)
        if json.loads(identity_path.read_bytes()) != inputs:
            raise ValueError("matched-occupancy control inputs changed")
        for batch,n in combinations:
            path = out/f"matched-{batch}-{n}.json"
            if path.exists():
                continue
            prompts = [row[:n] for row in matched[:batch]]
            results = {m:decode(target,prompts,8,m,weights,profile=True) for m in METHODS}
            for m in METHODS[1:]:
                if results["cached"]["status"] == results[m]["status"] == "measured":
                    results[m]["parity"] = compare(results["cached"],results[m])
            for arm in results.values():
                arm.pop("tokens",None)
                arm.pop("traces",None)
            persist(path,dict(batch=batch,context=n,budget=8,results=results))
        for n in control["contexts"]:
            path = out/f"width-one-followup-{n}.json"
            if path.exists():
                continue
            prompts = [row[:n] for row in case_inputs[0]]
            cached = decode(target,prompts,16,"cached",weights,diagnostic=True)
            candidate = decode(target,prompts,16,"mixed",weights,diagnostic=True,width_one_replay=True)
            result = None
            if cached["status"] == candidate["status"] == "measured":
                parity = compare(cached,candidate)
                result = dict(parity=parity,aligned=diagnose(cached,candidate,parity))
            for arm in (cached,candidate):
                arm.pop("tokens",None)
                arm.pop("traces",None)
            persist(path,dict(context=n,cached=cached,mixed=candidate,diagnostics=result))
        return
    for tier,cohort,batch,n,budget,rep in select_cells():
        cell_id = f"{tier}-{cohort}-{batch}-{n}-{budget}-{rep}"
        path = out/f"{cell_id}.json"
        if path.exists():
            if json.loads(path.read_bytes())["id"] != cell_id:
                raise ValueError(f"invalid completed cell: {path}")
            continue
        print(cell_id,flush=True)
        prompts = [row[:n] for row in case_inputs[cohort][:batch]]
        shift = (rep+cohort)%3 if tier=="primary" else 0
        order = METHODS[shift:]+METHODS[:shift]
        results = {m:decode(target,prompts,budget,m,weights,diagnostic=tier=="diagnostic",
                            profile=tier=="batch-control") for m in order}
        ref = results["cached"]
        for method in METHODS[1:]:
            result = results[method]
            if ref["status"] == result["status"] == "measured":
                result["parity"] = compare(ref,result)
                if tier=="diagnostic":
                    result["diagnostics"] = diagnose(ref,result,result["parity"])
        for result in results.values():
            result.pop("traces",None)
        persist(path,dict(id=cell_id,tier=tier,cohort=cohort,batch=batch,context=n,budget=budget,
                            rep=rep,order=order,results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--regression-only",action="store_true")
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--followup",action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    run(args.checkpoint,args.output,regression_only=args.regression_only,prepare=args.prepare,followup=args.followup)
