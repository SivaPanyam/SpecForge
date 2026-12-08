"""Pinned real-model acceptance gate and paired exact-speculation benchmark."""

import argparse
from dataclasses import asdict
from itertools import cycle, islice
from pathlib import Path
import platform
from random import Random
from statistics import median
import tomllib

import torch
from transformers import GenerationConfig as ReferenceConfig, __version__ as transformers_version

from benchmarks.phase2_profile import PASSAGE, ROOT, save_json
from benchmarks.phase3_draft import PINS, PROMPTS, load_stage, memory, verify_checkpoint
from specforge.drafting import DraftGenerator
from specforge.generation import AutoregressiveEngine, GenerationConfig
from specforge.kv_cache import RequestCache
from specforge.sampling import SamplingConfig, probabilities
from specforge.speculative import DRAFT_LENGTHS, SpeculativeEngine, normalized_law, residual_law

RESERVE = 256 << 20


def validate_real(target, draft, *, quick: bool = False) -> dict:
    baseline = AutoregressiveEngine(target)
    engine = SpeculativeEngine(target, draft, draft_length=2)
    device = target.device
    seeds = target.encode(PASSAGE)
    prompts = {
        "short": target.encode(PROMPTS["short"]),
        "repetitive": target.encode(PROMPTS["repetitive"]),
        "code": target.encode(PROMPTS["code"]),
        "long": tuple(islice(cycle(seeds), 128 if quick else 512)),
    }
    cfg = GenerationConfig(cache_mode="cached", max_new_tokens=4)
    checks = {}
    for category, ids in prompts.items():
        cached = baseline.generate_ids(ids, cfg)
        actual = engine.generate_ids(ids, cfg)
        input_ids = torch.tensor([ids], device=device)
        ref_cfg = ReferenceConfig(max_new_tokens=4, do_sample=False, use_cache=True,
                                  eos_token_id=list(target.metadata.eos_token_ids),
                                  pad_token_id=target.metadata.eos_token_ids[0])
        with torch.inference_mode():
            output = target.model.generate(input_ids, attention_mask=torch.ones_like(input_ids),
                                           generation_config=ref_cfg)
        ref = tuple(output[0, len(ids):].tolist())
        if cached.generated_token_ids != ref or actual.generated_token_ids != ref:
            raise RuntimeError(f"{category} reference mismatch: prompt={ids}, cached={cached.generated_token_ids}, "
                               f"speculative={actual.generated_token_ids}, Transformers={ref}, rounds={actual.rounds}")
        if cached.termination != actual.termination:
            raise RuntimeError(f"{category} termination differs")
        checks[category] = {"prompt_tokens": len(ids), "ids": ref, "rounds": len(actual.rounds)}

    prefix = target.encode("Speculative decoding accelerates language models by")
    cfg = GenerationConfig(cache_mode="speculative", max_new_tokens=6, do_sample=True,
                           temperature=.8, top_k=24, top_p=.9, seed=43, eos_token_ids=())
    stochastic = engine.generate_ids(prefix, cfg)
    events = list(engine.stream_ids(prefix, cfg))
    if (stochastic.generated_token_count != 6
            or stochastic.generated_token_ids != tuple(e.token_id for e in events[:-1])
            or stochastic.text != "".join(e.text_delta for e in events)
            or events[-1].final.termination != "max_new_tokens"):
        raise RuntimeError("real stochastic repeatability or stream mismatch")

    # Inspect aligned target laws from a block and an independent full-prefix forward.
    sampling = SamplingConfig(do_sample=True, temperature=.8, top_k=24, top_p=.9, seed=43)
    proposal = DraftGenerator(draft, engine.vocabulary).propose(prefix, 2, sampling, eos_token_ids=())
    diagnostics = []
    with torch.inference_mode(), RequestCache(target.model, target.metadata.context_window, len(prefix)) as cache:
        ids = torch.tensor([prefix], device=device)
        initial = cache.forward(ids, torch.ones_like(ids))
        with cache.transaction() as txn:
            rows = txn.append(proposal.token_ids)
            for i, (token, q) in enumerate(zip(proposal.token_ids, proposal.distributions)):
                logits = initial if i == 0 else rows[i - 1]
                p = normalized_law(probabilities(logits, sampling))
                q = normalized_law(q)
                independent_ids = torch.tensor([prefix + proposal.token_ids[:i]], device=device)
                independent = normalized_law(probabilities(
                    target.next_logits(independent_ids, torch.ones_like(independent_ids)), sampling,
                ))
                difference = float((p - independent).abs().max().item())
                if difference > .03 or q[token].item() <= 0:
                    raise RuntimeError(f"real alignment diagnostic exceeded tolerance at {i}: {difference}")
                mass = float((p - q).clamp_min(0).sum().item())
                diagnostics.append({
                    "position": i, "token": token, "p": p[token].item(), "q": q[token].item(),
                    "acceptance_probability": min(1., p[token].item() / q[token].item()),
                    "residual_mass": mass,
                    "residual_sum": residual_law(p, q).sum().item() if mass else None,
                    "max_probability_difference_vs_uncached": difference,
                })
    return {"greedy": checks, "stochastic_ids": stochastic.generated_token_ids,
            "stochastic_rounds": len(stochastic.rounds), "stream_and_seed_repeatable": True,
            "alignment_tolerance": .03, "alignment_diagnostics": diagnostics}


def measure(engine, ids: tuple[int, ...], cfg: GenerationConfig, device: torch.device) -> dict:
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    result = engine.generate_ids(ids, cfg)
    if cuda:
        torch.cuda.synchronize(device)
    if result.generated_token_count != cfg.max_new_tokens:
        raise RuntimeError("timed workload did not meet the fixed output budget")
    stats = memory(device)
    rounds = getattr(result, "rounds", ())
    return {
        "ids": result.generated_token_ids, "output_tokens": result.generated_token_count,
        "termination": result.termination, "seconds": result.duration_seconds,
        "tokens_per_second": result.generated_token_count / result.duration_seconds,
        "first_token_seconds": result.first_token_seconds, "target_prefill_seconds": result.prefill_seconds,
        "draft_prefill_seconds": getattr(result, "draft_prefill_seconds", None),
        "target_forward_calls": result.forward_pass_count,
        "target_positions": sum(x.input_positions for x in result.forwards),
        "draft_forward_calls": 1 + sum(len(r.draft_positions) for r in rounds) if rounds else None,
        "draft_positions": len(ids) + sum(sum(r.draft_positions) for r in rounds) if rounds else None,
        "verification_seconds": sum(r.target_seconds for r in rounds) if rounds else None,
        "draft_seconds": sum(r.draft_seconds for r in rounds) if rounds else None,
        "cache_sync_seconds": sum(r.synchronization_seconds for r in rounds) if rounds else None,
        "decision_seconds": sum(r.decision_seconds for r in rounds) if rounds else None,
        "rounds": [asdict(r) for r in rounds], "memory": stats,
    }


def summarize(cases: list[dict]) -> list[dict]:
    output = []
    for length in DRAFT_LENGTHS:
        rows = [pair for case in cases if case["draft_length"] == length for pair in case["pairs"]]
        if not rows:
            continue
        target = [r["cached"] for r in rows]
        spec = [r["speculative"] for r in rows]
        ratios = [p["cached"]["seconds"] / p["speculative"]["seconds"] for p in rows]
        rounds = [r for sample in spec for r in sample["rounds"]]
        output.append({
            "draft_length": length, "pairs": len(rows),
            "target_tps_median": median(x["tokens_per_second"] for x in target),
            "speculative_tps_median": median(x["tokens_per_second"] for x in spec),
            "speedup_median": median(ratios), "speedup_range": [min(ratios), max(ratios)],
            "verification_seconds_median": median(x["verification_seconds"] for x in spec),
            "draft_seconds_median": median(x["draft_seconds"] for x in spec),
            "ttft_target_median": median(x["first_token_seconds"] for x in target),
            "ttft_speculative_median": median(x["first_token_seconds"] for x in spec),
            "accepted_fraction": sum(r["accepted"] for r in rounds) / sum(r["proposed"] for r in rounds),
            "bonus_fraction": sum(r["bonus"] is not None for r in rounds) / len(rounds),
            "correction_fraction": sum(r["correction"] is not None for r in rounds) / len(rounds),
            "accepted_per_round": sum(r["accepted"] for r in rounds) / len(rounds),
            "committed_per_round": sum(r["committed"] for r in rounds) / len(rounds),
            "peak_gpu_allocated_bytes": max(x["memory"]["peak_allocated_bytes"] for x in spec),
            "peak_gpu_reserved_bytes": max(x["memory"]["peak_reserved_bytes"] for x in spec),
            "peak_process_rss_bytes": max(x["memory"]["process_peak_rss_bytes"]
                                          or x["memory"]["process_rss_bytes"] for x in spec),
        })
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--budget", type=int, default=12)
    args = parser.parse_args()
    if args.warmups < 1 or args.repetitions < 2 or args.budget < 1:
        parser.error("require positive budget/warmups and at least two repetitions")
    if args.device == "cpu" and not args.validate_only:
        parser.error("the timed phase 4 sweep is configured for CUDA")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    summary_path = args.output.with_name(args.output.stem + "-summary.json")
    if args.output.exists() or summary_path.exists():
        parser.error("use a fresh output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    dtype = "float16" if args.device == "cuda" else "bfloat16"
    torch.set_num_threads(2 if args.device == "cuda" else 4)
    with (ROOT / "configs" / "phase0.toml").open("rb") as file:
        pins = tomllib.load(file)["models"]
    report = {
        "device": str(device), "dtype": dtype, "torch": torch.__version__, "transformers": transformers_version,
        "python": platform.python_version(), "os": platform.platform(), "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if args.device == "cuda" else None, "model_pins": pins,
        "warmup_pairs": args.warmups, "measured_pairs_per_case": args.repetitions, "budget": args.budget,
        "reserve_bytes": RESERVE, "order_seed": 42, "cases": [],
    }
    try:
        verify_checkpoint(args.target, "target")
        verify_checkpoint(args.draft, "draft")
        target, report["target_load"] = load_stage(args.target, pins["target_revision"], device, dtype, RESERVE,
                                                   sum(item[0] for item in PINS.values()))
        draft, report["draft_load"] = load_stage(args.draft, pins["draft_revision"], device, dtype, RESERVE,
                                                 PINS["draft"][0])
        report["attention_backends"] = [target.model.config._attn_implementation, draft.model.config._attn_implementation]
        report["validation"] = validate_real(target, draft, quick=args.device == "cpu")
        save_json(args.output, report)
        print(f"{device}: three-way greedy parity, alignment and stochastic smoke passed", flush=True)
        if args.validate_only:
            return 0
        baseline = AutoregressiveEngine(target)
        engines = {k: SpeculativeEngine(target, draft, draft_length=k) for k in DRAFT_LENGTHS}
        prompts = {name: target.encode(text) for name, text in PROMPTS.items()}
        seeds = target.encode(PASSAGE)
        prompts["technical"] = tuple(islice(cycle(seeds), 128))
        prompts["long"] = tuple(islice(cycle(seeds), 512))
        report["prompt_ids"] = prompts
        rng = Random(42)
        for category, ids in prompts.items():
            for k in DRAFT_LENGTHS:
                case = {"category": category, "prompt_tokens": len(ids), "draft_length": k, "pairs": []}
                for index in range(args.warmups + args.repetitions):
                    cfg = GenerationConfig(
                        cache_mode="cached", max_new_tokens=args.budget, do_sample=True,
                        temperature=.8, top_k=24, top_p=.9, eos_token_ids=(), seed=73 + index, profile=True,
                    )
                    order = rng.sample(("cached", "speculative"), 2)
                    pair = {"order": order, "seed": cfg.seed}
                    for mode in order:
                        pair[mode] = measure(baseline if mode == "cached" else engines[k], ids, cfg, device)
                    if index >= args.warmups:
                        case["pairs"].append(pair)
                report["cases"].append(case)
                save_json(args.output, report)
                save_json(summary_path, summarize(report["cases"]))
                print(f"{category}, k={k}: {len(case['pairs'])} paired observations", flush=True)
    except (OSError, RuntimeError, ValueError, AssertionError) as error:
        report["error"] = str(error)
        save_json(args.output, report)
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
