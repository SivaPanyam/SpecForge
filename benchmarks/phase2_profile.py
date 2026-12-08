"""Compare uncached and KV-cached decoding on the pinned local SmolLM2 checkpoint."""

import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import platform
from random import Random
from statistics import median
from time import perf_counter
import tomllib

import psutil
import torch
from transformers import GenerationConfig as ReferenceConfig, __version__ as transformers_version

from benchmarks.phase1_smoke import ROOT, preflight
from specforge.generation import AutoregressiveEngine, CacheMode, GenerationConfig
from specforge.kv_cache import RequestCache, kv_bytes, require_headroom
from specforge.model import ModelAdapter, ModelConfig, load_model

PROMPTS = (8, 32, 128, 256, 512)
OUTPUTS = (8, 16, 32, 64)
MODES: tuple[CacheMode, ...] = ("uncached", "cached")
MIB = 1 << 20
PASSAGE = (
    "The small expedition reached the observatory before dawn. A technician opened the west "
    "shutter while the astronomer copied the previous night's readings. Outside, frost coated "
    "the brick steps and the hills appeared blue. Back inside, they drew a map of the valley, "
    "wrote the time in their notebook, and prepared to compare the two measurements. "
)


def reference_check(engine: AutoregressiveEngine,
                    prompt: str = "Speculative decoding accelerates language models by") -> dict:
    adapter = engine.model
    ids = adapter.encode(prompt)
    checks = {}
    for mode in MODES:
        config = GenerationConfig(cache_mode=mode, max_new_tokens=4)
        result = engine.generate(prompt, config)
        events = list(engine.stream(prompt, config))
        model_input = torch.tensor([ids], device=adapter.device)
        reference_config = ReferenceConfig(
            max_new_tokens=4, do_sample=False, use_cache=mode == "cached",
            eos_token_id=list(adapter.metadata.eos_token_ids),
            pad_token_id=adapter.metadata.eos_token_ids[0],
        )
        with torch.inference_mode():
            output = adapter.model.generate(
                model_input, attention_mask=torch.ones_like(model_input), generation_config=reference_config,

            )
        reference = tuple(output[0, len(ids):].tolist())
        if result.generated_token_ids != reference:
            raise RuntimeError(f"{mode} Transformers reference mismatch: {result.generated_token_ids} != {reference}")
        if (result.generated_token_ids != tuple(e.token_id for e in events[:-1])
                or result.text != "".join(e.text_delta for e in events)
                or result.termination != events[-1].final.termination):
            raise RuntimeError(f"{mode} streaming mismatch")
        stochastic = GenerationConfig(cache_mode=mode, max_new_tokens=2, do_sample=True, seed=42,
                                      top_k=min(20, adapter.metadata.vocabulary_size), top_p=.9)
        a = engine.generate(prompt, stochastic)
        if a.generated_token_ids != engine.generate(prompt, stochastic).generated_token_ids:
            raise RuntimeError(f"{mode} same-seed mismatch")
        checks[mode] = {"generated_ids": result.generated_token_ids, "transformers_ids": reference,
                        "streaming_equal": True, "same_seed_equal": True}
    if checks["uncached"]["generated_ids"] != checks["cached"]["generated_ids"]:
        raise RuntimeError("cached versus uncached reference workload mismatch")
    return {"prompt_ids": ids, "methods": checks, "cache_modes_equal": True}


def diagnose_mismatch(adapter: ModelAdapter, prompt: tuple[int, ...],
                      uncached: tuple[int, ...], cached: tuple[int, ...]) -> dict:
    index = next(i for i, pair in enumerate(zip(uncached, cached)) if pair[0] != pair[1])
    prefix = torch.tensor([prompt + uncached[:index]], device=adapter.device)
    mask = torch.ones_like(prefix)
    with torch.inference_mode(), RequestCache(adapter.model, adapter.metadata.context_window, len(prompt)) as cache:
        uncached_logits = adapter.next_logits(prefix, mask)
        cached_logits = cache.forward(prefix[:, :len(prompt)], mask[:, :len(prompt)])
        for end in range(len(prompt), prefix.shape[1]):
            cache.commit_token()
            cached_logits = cache.forward(prefix[:, end:end + 1], mask[:, :end + 1])
        contenders = [uncached[index], cached[index]]
        return {
            "index": index, "candidate_ids_uncached_then_cached": contenders,
            "uncached_scores": uncached_logits[contenders].tolist(),
            "cached_scores": cached_logits[contenders].tolist(),
            "same_prefix": prefix[0].tolist(),
        }


def collect_run(engine: AutoregressiveEngine, ids: tuple[int, ...], budget: int, mode: CacheMode) -> dict:
    device = engine.model.device
    model = engine.model.model
    cuda = device.type == "cuda"
    process = psutil.Process()
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    gpu_allocated_before = torch.cuda.memory_allocated(device) if cuda else None
    gpu_free_before = torch.cuda.mem_get_info(device)[0] if cuda else None
    ram_before = psutil.virtual_memory().available
    rss_before = process.memory_info().rss
    config = GenerationConfig(cache_mode=mode, max_new_tokens=budget, eos_token_ids=(), profile=True)
    result = engine.generate_ids(ids, config)
    sizes = [step.input_positions for step in result.forwards]
    expected = ([len(ids)] + [1] * (budget - 1) if mode == "cached"
                else list(range(len(ids), len(ids) + budget)))
    if result.generated_token_count != budget or sizes != expected:
        raise RuntimeError(f"unexpected {mode} forward trace or output length")
    position = result.final_cache_position
    theoretical = kv_bytes(model, position.resident) if position is not None else None
    if mode == "cached" and (position is None or position.pending != 1
                              or position.resident != len(ids) + budget - 1
                              or theoretical != result.cache_payload_bytes):
        raise RuntimeError("cache cursor or tensor payload does not match the forward trace")
    rss_after = process.memory_info()
    allocated_peak = torch.cuda.max_memory_allocated(device) if cuda else None
    return {
        "method": mode, "configuration": asdict(config), "prompt_tokens": len(ids),
        "generated_tokens": result.generated_token_count, "generated_ids": result.generated_token_ids,
        "termination": result.termination, "total_seconds": result.duration_seconds,
        "first_token_seconds": result.first_token_seconds, "prefill_seconds": result.prefill_seconds,
        "decode_seconds": result.decode_seconds,
        "decode_seconds_per_output_after_first": result.decode_seconds / (budget - 1) if budget > 1 else None,
        "tokens_per_second": budget / result.duration_seconds,
        "forward_calls": len(sizes), "input_positions_per_forward": sizes,
        "total_input_positions": sum(sizes), "maximum_forward_input": max(sizes),
        "forward_seconds": [step.seconds for step in result.forwards],
        "cache_lengths": [step.cache_resident for step in result.forwards] if position else None,
        "final_cache_position": asdict(position) if position else None,
        "final_pending_tokens": position.pending if position else None,
        "final_next_position": position.next_position if position else None,
        "theoretical_kv_bytes": theoretical, "observed_kv_tensor_bytes": result.cache_payload_bytes,
        "gpu_free_before_bytes": gpu_free_before, "gpu_allocated_before_bytes": gpu_allocated_before,
        "gpu_peak_allocated_bytes": allocated_peak,
        "gpu_peak_allocated_above_start_bytes": allocated_peak - gpu_allocated_before if cuda else None,
        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if cuda else None,
        "ram_available_before_bytes": ram_before, "ram_available_after_bytes": psutil.virtual_memory().available,
        "process_rss_before_bytes": rss_before, "process_rss_after_bytes": rss_after.rss,
        "process_lifetime_peak_rss_bytes": getattr(rss_after, "peak_wset", None),
    }


def preflight_case(adapter: ModelAdapter, prompt: int, output: int) -> None:
    length = prompt + output
    if length > adapter.metadata.context_window:
        raise ValueError("workload exceeds the configured context")
    model = adapter.model
    width = model.dtype.itemsize
    config = model.config.get_text_config()
    # Reserve for concatenation, full logits, dense attention and activation workspace.
    estimate = (2 * kv_bytes(model, length) + length * adapter.metadata.vocabulary_size * width
                + config.num_attention_heads * length**2 * 4 + 4 * length * config.hidden_size * width)
    require_headroom(model, estimate, 256 * MIB)
    if adapter.device.type == "cuda" and psutil.virtual_memory().available < 512 * MIB:
        raise RuntimeError("less than 512 MiB of host memory available")


def run_case(engine: AutoregressiveEngine, ids: tuple[int, ...], budget: int,
             warmups: int, repetitions: int, rng: Random) -> dict:
    case = {"prompt_tokens": len(ids), "output_tokens": budget, "status": "complete",
            "orders": [], "runs": [], "errors": []}
    try:
        preflight_case(engine.model, len(ids), budget)
    except (RuntimeError, ValueError) as error:
        case["status"] = "unsupported"
        case["errors"].append(str(error))
        return case
    try:
        for index in range(warmups + repetitions):
            order = rng.sample(MODES, len(MODES))
            measured = index >= warmups
            pair_id = index - warmups if measured else index
            case["orders"].append({"measured": measured, "pair": pair_id, "order": order})
            paired = {}
            for mode in order:
                row = collect_run(engine, ids, budget, mode)
                if measured:
                    case["runs"].append({"pair": pair_id, **row})
                paired[mode] = row["generated_ids"]
            if paired["uncached"] != paired["cached"]:
                case["status"] = "parity_failed"
                case["errors"].append({"measured": measured, "pair": pair_id,
                                       **diagnose_mismatch(engine.model, ids, **paired)})
                return case
    except (RuntimeError, ValueError) as error:
        case["status"] = "failed"
        case["errors"].append(str(error))
    return case


def summarize(cases: list[dict]) -> list[dict]:
    summaries = []
    for case in cases:
        if case["status"] != "complete":
            continue
        methods = {mode: [row for row in case["runs"] if row["method"] == mode] for mode in MODES}
        latency = {mode: [row["total_seconds"] for row in methods[mode]] for mode in MODES}
        by_pair = {mode: {row["pair"]: row["total_seconds"] for row in methods[mode]} for mode in MODES}
        ratios = [duration / by_pair["cached"][key] for key, duration in by_pair["uncached"].items()]
        summaries.append({
            "prompt_tokens": case["prompt_tokens"], "output_tokens": case["output_tokens"],
            "observations_per_method": len(ratios),
            "paired_speedup_median": median(ratios), "paired_speedup_range": [min(ratios), max(ratios)],
            "methods": {
                mode: {"latency_median_seconds": median(latency[mode]),
                       "latency_range_seconds": [min(latency[mode]), max(latency[mode])],
                       "first_token_median_seconds": median(row["first_token_seconds"] for row in methods[mode]),
                       "prefill_median_seconds": median(row["prefill_seconds"] for row in methods[mode]),
                       "decode_median_seconds": (median(row["decode_seconds"] for row in methods[mode])
                                                 if case["output_tokens"] > 1 else None),
                       "tokens_per_second_median": median(row["tokens_per_second"] for row in methods[mode]),
                       "forward_calls": methods[mode][0]["forward_calls"],
                       "total_input_positions": methods[mode][0]["total_input_positions"],
                       "observed_kv_tensor_bytes": methods[mode][0]["observed_kv_tensor_bytes"],
                       "peak_allocated_bytes": (max(row["gpu_peak_allocated_bytes"] for row in methods[mode])
                                                if methods[mode][0]["gpu_peak_allocated_bytes"] is not None else None),
                       "peak_reserved_bytes": (max(row["gpu_peak_reserved_bytes"] for row in methods[mode])
                                               if methods[mode][0]["gpu_peak_reserved_bytes"] is not None else None),
                       }
                for mode in MODES
            },
        })
    return summaries


def save_json(path: Path, data: dict | list) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def parse_case(value: str) -> tuple[int, int]:
    try:
        prompt, output = (int(part) for part in value.split(":"))
        if min(prompt, output) > 0:
            return prompt, output
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected positive PROMPT:OUTPUT token counts")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", action="append", type=parse_case, help="Repeatable PROMPT:OUTPUT override for the full grid")
    parser.add_argument("--warmups", type=int, default=3, help="Warmup pairs per case")
    parser.add_argument("--repetitions", type=int, default=5, help="Measured pairs per case")
    parser.add_argument("--seed", type=int, default=42, help="Pair ordering seed")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.warmups < 0 or args.repetitions < 1:
        parser.error("warmups must be nonnegative and repetitions positive")
    summary_path = args.output.with_name(args.output.stem + "-summary.json")
    if args.output.exists() or (not args.validate_only and summary_path.exists()):
        parser.error("output already exists; use a new path to preserve previous evidence")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("selected CUDA environment reports CUDA unavailable")
    device = torch.device(args.device)
    torch.set_num_threads(2 if args.device == "cuda" else 4)
    with (ROOT / "configs" / "phase0.toml").open("rb") as file:
        pins = tomllib.load(file)["models"]
    resources = preflight(args.target, device, args.dtype)
    start = perf_counter()
    adapter = load_model(ModelConfig(str(args.target), pins["target_revision"], args.device, args.dtype, offline=True))
    if device.type == "cuda":
        torch.cuda.synchronize(adapter.device)
    load_seconds = perf_counter() - start
    engine = AutoregressiveEngine(adapter)
    metadata = asdict(adapter.metadata)
    metadata["identifier"] = pins["target"]
    grid = args.case or list(product(PROMPTS, OUTPUTS))
    seed_ids = adapter.tokenizer.encode(PASSAGE, add_special_tokens=False)
    prompts = {n: tuple((seed_ids * ((n + len(seed_ids) - 1) // len(seed_ids)))[:n]) for n, _ in grid}
    report = {
        "kind": "phase2 cache profiling", "model": metadata, "model_load_seconds": load_seconds,
        "weight_bytes": sum(param.nbytes for param in adapter.model.parameters()),
        "initial_resources": resources, "attention_backend": adapter.model.config._attn_implementation,
        "environment": {"torch": torch.__version__, "transformers": transformers_version,
                        "python": platform.python_version(), "os": platform.platform(),
                        "cuda_runtime": torch.version.cuda, "threads": torch.get_num_threads(),
                        "gpu": torch.cuda.get_device_name(adapter.device) if device.type == "cuda" else None},
        "config": {"warmups_per_method": args.warmups, "repetitions_per_method": args.repetitions,
                   "order_seed": args.seed, "requested_grid": grid, "validate_only": args.validate_only},
        "prompt_source": PASSAGE, "prompt_ids_by_length": prompts, "cases": [],
    }
    try:
        report["real_model_validation"] = reference_check(engine)
    except (RuntimeError, ValueError) as error:
        report["validation_error"] = str(error)
        save_json(args.output, report)
        raise
    save_json(args.output, report)
    print(f"{adapter.device}: pretrained cached, uncached and Transformers parity passed.", flush=True)
    if args.validate_only:
        return 0
    rng = Random(args.seed)
    for length, budget in grid:
        case = run_case(engine, prompts[length], budget, args.warmups, args.repetitions, rng)
        report["cases"].append(case)
        save_json(args.output, report)
        save_json(summary_path, summarize(report["cases"]))
        print(f"{length}:{budget} {case['status']} ({len(case['runs'])} measured runs)", flush=True)
    return 0 if all(case["status"] in ("complete", "unsupported") for case in report["cases"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
