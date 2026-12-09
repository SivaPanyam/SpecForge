"""Run a frozen parity sweep with local checkpoints and bounded diagnostics."""
import argparse
from dataclasses import asdict
from pathlib import Path
import platform
import random
import subprocess

import torch
import transformers

from benchmarks.long_context.config import METHODS, KINDS, Ledger, digest, hash_file, model_profile, prefix, prompt_source, write_new
from benchmarks.long_context.diagnostics import aligned, parity, trace
from benchmarks.long_context.memory import feasibility, geometry, payload
from benchmarks.phase3_draft import load_stage, memory
from benchmarks.phase7_diagnose import ArchivedBlockAdaptiveEngine
from specforge.adaptive import AdaptiveEngine
from specforge.controller import PolicyConfig
from specforge.generation import AutoregressiveEngine, GenerationConfig
from specforge.retrieval_index import Candidate, Lookup, SuffixIndex

LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)
ROOT = Path(__file__).resolve().parents[2]


class TailSchedule:
    """Fixed lookahead control that proposes previously seen IDs from its own history."""

    def assert_compatible(self, adapter):
        pass

    def retrieve(self, history, length):
        tokens = tuple(history[-min(length, len(history)):])
        return Lookup(candidates=(Candidate(tokens, 1, ()),), reason="fixed_tail")


def methods(target, config, tokens, reserve, lookahead, index):
    policy = PolicyConfig(lookaheads=(lookahead,), reserve_bytes=reserve,
                          telemetry_rounds=config.max_new_tokens)
    cached = AutoregressiveEngine(target)
    mixed = ArchivedBlockAdaptiveEngine(target, policy=policy, index=index)
    canonical = AdaptiveEngine(target, policy=policy, index=index)
    arm = ("retrieval", lookahead)
    return {
        "cached": lambda: cached.generate_ids(tokens, config),
        "experimental_mixed_width": lambda: mixed.calibration_run(tokens, config, arm),
        "canonical_adaptive": lambda: canonical.calibration_run(tokens, config, arm),
    }


def timed(run, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    before = memory(device)
    result = run()
    after = memory(device)
    rounds = [row.observed for row in getattr(result, "decisions", ())]
    cursor = result.final_cache_position
    return dict(output=result.generated_token_ids, duration=result.duration_seconds, prefill=result.prefill_seconds,
                decode=result.decode_seconds, ttft=result.first_token_seconds,
                tokens_per_second=len(result.generated_token_ids)/result.duration_seconds,
                forwards=[asdict(step) for step in result.forwards],
                forward_count=result.forward_pass_count,
                processed=sum(step.input_positions for step in result.forwards),
                cursor=asdict(cursor), pending_token=result.generated_token_ids[-1] if cursor.pending else None,
                strategy=[dict(planned=asdict(event.selected), executed=event.executed, fallback=event.fallback,
                               observation=asdict(event.observed)) for event in getattr(result, "decisions", ())],
                verification=sum(row.verify for row in rounds) if rounds else None,
                cache_management=sum(row.sync for row in rounds) if rounds else None,
                controller=sum(row.controller for row in rounds) if rounds else None,
                memory_before=before, memory_after=after,
                logical_cache_bytes=result.cache_payload_bytes)


def evaluate(target, profile, tokens, budget, args, index, order):
    config = GenerationConfig(cache_mode="cached", max_new_tokens=budget, eos_token_ids=(), seed=args.seed,
                              profile=True, do_sample=False)
    reserve = args.reserve_mib << 20
    device = target.device
    layout = geometry(target.model.config.get_text_config())
    itemsize = target.model.dtype.itemsize
    projected_kv = payload(layout, len(tokens)+budget, itemsize=itemsize)
    logits = max(len(tokens), args.lookahead+1)*target.metadata.vocabulary_size*itemsize
    # Extra dense attention workspace estimate for the SDPA math fallback.
    attention = len(tokens)**2 * profile["attention_heads"] * 4
    host = memory(device)
    free = host.get("free_vram_bytes", host["available_ram_bytes"])
    projected = 2*projected_kv + logits + attention
    domains = {str(device): (free, projected)}
    if device.type == "cuda":
        domains["cpu"] = (host["available_ram_bytes"], 0)
    status = feasibility(profile["effective_limit"], len(tokens), budget, domains, reserve)
    admission = dict(status=status, domains=domains, reserve=reserve,
                     projected_kv=projected_kv, logits=logits, attention_workspace_allowance=attention,
                     cache_concatenation_bytes=projected_kv, draft_weight_bytes=0, draft_kv_bytes=0)
    if status != "feasible_estimate":
        return dict(status="rejected", admission=admission)
    runs = methods(target, config, tokens, reserve, args.lookahead, index)
    result = dict(status="measured", admission=admission, order=order, methods={})
    for name in order:
        try:
            result["methods"][name] = dict(status="measured", **timed(runs[name], device))
        except (RuntimeError, ValueError, OSError) as error:
            result.update(status="failed", failed_method=name, error=str(error))
            return result
    rows = result["methods"]
    baseline = rows["cached"]["output"]
    result["mixed_width_observed"] = any(step["input_positions"] > 1
                                        for step in rows["experimental_mixed_width"]["forwards"][1:])
    for name, row in rows.items():
        row["parity"] = parity(baseline, row["output"], len(tokens))
        row["theoretical_final_bytes"] = payload(layout, row["cursor"]["resident"], itemsize=itemsize)
    diagnostic_rows = args.diagnostic_rows
    if getattr(args, "diagnose_on_mismatch", False) and any(not row["parity"]["exact"] for row in rows.values()):
        diagnostic_rows = budget
    if diagnostic_rows:
        reference = None
        try:
            for name in METHODS:
                output, report = trace(runs[name], len(tokens), diagnostic_rows, args.sample_elements,
                                       full_logits=getattr(args, "full_logits", False))
                row = rows[name]
                row["diagnostic_replay_parity"] = parity(row["output"], output, len(tokens))
                if name == "cached":
                    reference = report
                if not row["diagnostic_replay_parity"]["exact"]:
                    result["status"] = "diagnostic_replay_mismatch"
                row["diagnostics"] = aligned(reference, report)
                row["diagnostics"].update(forwards=report["forwards"], top_rows=report["rows"],
                                          rollback=report["rollback"])
                row["cache_storage"] = report["cache"]
                ratio = {}
                for domain, counts in report["cache"]["devices"].items():
                    weights = profile["weight_storage"].get(domain, {}).get("storage", 0)
                    ratio[domain] = counts["storage"] / weights if weights else None
                row["cache_to_weight"] = ratio
                row["cache_dominated_domains"] = [domain for domain, value in ratio.items()
                                                  if value is not None and value > 1]
        except (RuntimeError, ValueError, OSError) as error:
            result.update(status="diagnostics_failed", error=str(error))
    return result


def execute(args):
    if (not 1 <= args.repetitions <= 100 or not 0 <= args.diagnostic_rows <= 128
            or not 1 <= args.sample_elements <= 64 or args.reserve_mib < 256 or args.threads < 1
            or any(length < 1 for length in args.lengths)
            or bool(args.index) != bool(args.index_sha)):
        raise ValueError("invalid experiment limits")
    if len(args.lengths) != len(set(args.lengths)) or len(args.budgets) != len(set(args.budgets)):
        raise ValueError("duplicate lengths or budgets")
    torch.set_num_threads(args.threads)
    weights = args.model / "model.safetensors"
    if hash_file(weights) != args.weights_sha:
        raise ValueError("weight SHA-256 mismatch")
    device = torch.device(args.device)
    target, loading = load_stage(args.model, args.revision, device, args.dtype,
                                 args.reserve_mib << 20, weights.stat().st_size)
    profile = model_profile(target, args.model_id)
    if (profile["offloading"] or profile["quantization"] or any(layer["window"] for layer in profile["layers"])
            or profile["backend"] != "sdpa"):
        raise ValueError("execution requires dense, resident, full-attention SDPA cache")
    tokens, provenance = prompt_source(target, args.source, args.source_sha, args.kind, args.source_id, args.license)
    index = TailSchedule()
    index_sha = None
    if args.index:
        index_sha = hash_file(args.index)
        if index_sha != args.index_sha:
            raise ValueError("index SHA-256 mismatch")
        index = SuffixIndex.load(args.index)
        index.assert_compatible(target)
    cases = []
    for length in args.lengths:
        for budget in args.budgets:
            valid = length+budget <= profile["effective_limit"] and length <= len(tokens)
            cases.append(dict(requested_input=length, effective_input=length if valid else None, budget=budget,
                              token_sha=digest(tokens[:length]) if valid else None))
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    runtime = dict(platform=platform.platform(), cpu=platform.processor(), python=platform.python_version(),
                   torch=str(torch.__version__), transformers=transformers.__version__, cuda=torch.version.cuda,
                   gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                   threads=args.threads)
    source_hashes = {str(p.relative_to(ROOT).as_posix()): hash_file(p)
                     for folder in ("benchmarks/long_context", "specforge")
                     for p in sorted((ROOT / folder).glob("*.py"))}
    for name in ("benchmarks/phase7_diagnose.py", "benchmarks/phase3_draft.py"):
        source_hashes[name] = hash_file(ROOT / name)
    ledger = Ledger(args.output, dict(git=git, implementation=source_hashes, model=profile, runtime=runtime,
                                    checkpoint_sha=args.weights_sha, provenance=provenance, cases=cases,
                                    methods=list(METHODS), seed=args.seed, repetitions=args.repetitions,
                                    reserve_mib=args.reserve_mib, lookahead=args.lookahead, index_sha=index_sha,
                                    schedule="fixed_retrieval" if index_sha else "fixed_history_tail",
                                    diagnostics=dict(rows=args.diagnostic_rows, elements=args.sample_elements)))
    print(ledger.directory, flush=True)
    for case in cases:
        length, budget = case["requested_input"], case["budget"]
        for repetition in range(args.repetitions):
            cell = f"{length}-{budget}-{repetition}"
            file = ledger.begin(cell)
            if file is None:
                continue
            if case["effective_input"] is None:
                reason = "unsupported_context" if length+budget > profile["effective_limit"] else "source_too_short"
                result = dict(status=reason)
            else:
                order = list(METHODS)
                random.Random(f"{args.seed}:{cell}").shuffle(order)
                chosen = prefix(tokens, length, budget, profile["effective_limit"])
                result = evaluate(target, profile, chosen, budget, args, index, order)
                result["prompt_ids"] = chosen
            write_new(file, dict(experiment_id=ledger.id, cell=cell, case=case, repetition=repetition,
                                 model_load=loading, **result))
            print(f"{cell} {result['status']}", flush=True)
    return ledger.directory


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "source", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("model-id", "revision", "weights-sha", "source-sha", "source-id", "license"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--kind", choices=KINDS, default="natural")
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), required=True)
    parser.add_argument("--lengths", nargs="+", type=int, default=LENGTHS)
    parser.add_argument("--budgets", nargs="+", type=int, choices=(16,32,64,128), default=(16,))
    parser.add_argument("--lookahead", type=int, choices=(1,2,4,8), default=4)
    parser.add_argument("--reserve-mib", type=int, default=256)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--diagnostic-rows", type=int, default=16)
    parser.add_argument("--sample-elements", type=int, default=8)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--index-sha")
    execute(parser.parse_args())


if __name__ == "__main__":
    cli()
