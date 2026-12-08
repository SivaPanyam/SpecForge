"""Profile pinned neural drafting and isolated target decoding on matched prompts."""

import argparse
from hashlib import file_digest
from itertools import cycle, islice
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter
import tomllib

import psutil
import torch
from transformers import __version__ as transformers_version

from benchmarks.phase2_profile import PASSAGE, ROOT, save_json
from specforge.drafting import DraftGenerator, SamplingVocabulary, validate_compatibility
from specforge.generation import AutoregressiveEngine, GenerationConfig
from specforge.kv_cache import RequestCache, kv_bytes, require_headroom
from specforge.model import ModelAdapter, ModelConfig, load_model
from specforge.sampling import SamplingConfig

PINS = {
    "target": (723674912, "7aaff6661428bed033abba9522bec81938678642cca3181fe752b6ca9e1e540f"),
    "draft": (269060552, "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"),
}
LENGTHS = (1, 2, 4, 8)
PROMPTS = {
    "general": "At the end of the afternoon, the gardener carried a basket of apples into",
    "technical": "A cache stores the result of an expensive computation. One common reason to invalidate it is",
    "code": "def factorial(n: int) -> int:\n    if n < 2:\n        return 1\n    return",
    "math": "Let x be a real number. If x squared equals four, then the possible values of x are",
    "repetitive": "red blue red blue red blue red blue red blue red blue red",
    "short": "The",
}


def verify_checkpoint(path: Path, role: str) -> None:
    expected_size, expected_hash = PINS[role]
    file = path / "model.safetensors"
    if file.stat().st_size != expected_size:
        raise ValueError(f"{role} checkpoint size differs from the pinned file")
    with file.open("rb") as handle:
        if file_digest(handle, "sha256").hexdigest() != expected_hash:
            raise ValueError(f"{role} checkpoint SHA-256 differs from the pinned file")


def memory(device: torch.device) -> dict:
    host = psutil.Process().memory_info()
    out = {"available_ram_bytes": psutil.virtual_memory().available,
           "process_rss_bytes": host.rss, "process_peak_rss_bytes": getattr(host, "peak_wset", None)}
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info(device)
        out.update(free_vram_bytes=free, total_vram_bytes=total,
                   allocated_bytes=torch.cuda.memory_allocated(device),
                   reserved_bytes=torch.cuda.memory_reserved(device),
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return out


def load_stage(path: Path, revision: str, device: torch.device, dtype: str,
               reserve: int, payload_floor: int) -> tuple[ModelAdapter, dict]:
    before = memory(device)
    if before["available_ram_bytes"] < payload_floor + reserve:
        raise RuntimeError("insufficient host RAM before checkpoint load")
    if device.type == "cuda":
        if before["free_vram_bytes"] < payload_floor + reserve:
            raise RuntimeError("insufficient VRAM before checkpoint load")
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    adapter = load_model(ModelConfig(str(path), revision, str(device), dtype, offline=True))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    after = memory(device)
    return adapter, {
        "seconds": elapsed, "before": before, "after": after, "dtype": adapter.metadata.dtype,
        "weight_bytes": sum(p.nbytes for p in adapter.model.parameters()),
        "delta_allocated_bytes": (after["allocated_bytes"] - before["allocated_bytes"]
                                  if device.type == "cuda" else None),
    }


def target_run(engine: AutoregressiveEngine, vocabulary: SamplingVocabulary, prefix: tuple[int, ...],
               length: int, sampling: SamplingConfig, reserve: int):
    config = GenerationConfig(**vars(sampling), cache_mode="cached", max_new_tokens=length,
                              eos_token_ids=(), profile=True)
    start = engine._start(config)
    mask = vocabulary.mask(engine.model.device)
    return engine._collect(engine._stream(
        "", prefix, config, start, excluded_mask=mask, reserve_bytes=reserve,
    ))


def validate_draft(adapter: ModelAdapter, generator: DraftGenerator) -> dict:
    prefix = adapter.encode("The future of artificial intelligence is")
    greedy = generator.propose(prefix, 4, profile=True)
    direct = AutoregressiveEngine(adapter).generate_ids(prefix, GenerationConfig(max_new_tokens=4))
    if greedy.token_ids != direct.generated_token_ids:
        raise RuntimeError("cached draft greedy IDs differ from independent uncached draft")
    sampling = SamplingConfig(do_sample=True, temperature=.8, top_k=32, top_p=.9, seed=42)
    sampled = generator.propose(prefix, 4, sampling, profile=True)
    repeated = generator.propose(prefix, 4, sampling)
    if sampled.token_ids != repeated.token_ids:
        raise RuntimeError("draft repeated-seed IDs differ")
    for index, law in enumerate(sampled.distributions):
        torch.testing.assert_close(law.sum(), torch.ones((), device=law.device, dtype=law.dtype))
        if law.min().item() < 0 or law.requires_grad or law.device != adapter.device:
            raise RuntimeError("invalid retained draft law")
        torch.testing.assert_close(law[sampled.token_ids[index]], sampled.selected_probabilities[index])
        torch.testing.assert_close(law, repeated.distributions[index])
    return {"greedy": greedy.summary(), "stochastic": sampled.summary(),
            "uncached_greedy_equal": True, "seeded_laws_equal": True, "laws_normalized": True}


def hold_target_probe(target: ModelAdapter, draft: ModelAdapter, generator: DraftGenerator, prefix: tuple[int, ...],
                      reserve: int) -> dict:
    device = target.device
    require_headroom(target.model, 2 * kv_bytes(target.model, len(prefix))
                     + len(prefix) * target.metadata.vocabulary_size * target.model.dtype.itemsize, reserve)
    torch.cuda.reset_peak_memory_stats(device)
    before = memory(device)
    with torch.inference_mode(), RequestCache(target.model, target.metadata.context_window, len(prefix)) as cache:
        ids = torch.tensor([prefix], device=device)
        cache.forward(ids, torch.ones_like(ids))
        torch.cuda.synchronize(device)
        held = memory(device)
        cursor = cache.position
        payload = cache.payload_bytes()

        def forbid(*_args):
            raise RuntimeError("draft unexpectedly invoked the target while its cache was held")

        with target.model.register_forward_pre_hook(forbid):
            proposal = generator.propose(prefix, 8, eos_token_ids=(), profile=True)
        after = memory(device)
        if cache.position != cursor or cache.payload_bytes() != payload:
            raise RuntimeError("draft changed the held target cache")
    return {
        "prompt_tokens": len(prefix), "target_kv_bytes": payload,
        "target_theoretical_kv_bytes": kv_bytes(target.model, len(prefix)),
        "draft_kv_bytes": proposal.generation.cache_payload_bytes,
        "draft_theoretical_kv_bytes": kv_bytes(draft.model,
                                              proposal.generation.final_cache_position.resident),
        "target_cursor_preserved": True, "target_calls_during_proposal": 0,
        "memory_before": before, "memory_with_target_cache": held, "memory_after_proposal": after,
        "peak_above_loaded_weights_bytes": after["peak_allocated_bytes"] - before["allocated_bytes"],
    }


def trial(engine: AutoregressiveEngine, generator: DraftGenerator, vocabulary: SamplingVocabulary,
          prefix: tuple[int, ...], length: int, seed: int, order: list[str], reserve: int) -> dict:
    device = engine.model.device
    sampling = SamplingConfig(do_sample=True, temperature=.8, top_k=min(32, vocabulary.size), top_p=.9, seed=seed)
    row = {"seed": seed, "order": order}
    for mode in order:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        before = memory(device)
        if mode == "draft":
            proposal = generator.propose(prefix, length, sampling, eos_token_ids=(), profile=True)
            metrics = proposal.summary()
            del proposal
        else:
            gen = target_run(engine, vocabulary, prefix, length, sampling, reserve)
            metrics = {
                "effective_length": gen.generated_token_count,
                "forward_count": gen.forward_pass_count, "kv_payload_bytes": gen.cache_payload_bytes,
                "tokens_processed": sum(s.input_positions for s in gen.forwards),
                "prefill_seconds": gen.prefill_seconds, "decode_seconds": gen.decode_seconds,
                "latency_seconds": gen.duration_seconds,
            }
        if metrics["effective_length"] != length or metrics["forward_count"] != length:
            raise RuntimeError("draft or target did not honor the fixed workload budget")
        after = memory(device)
        metrics.update(memory_before=before, memory_after=after,
                       tokens_per_second=length / metrics["latency_seconds"],
                       decode_step_seconds=metrics["decode_seconds"] / (length - 1) if length > 1 else None)
        row[mode] = metrics
    row["draft_over_target_step_ratio"] = (
        row["draft"]["decode_step_seconds"] / row["target"]["decode_step_seconds"] if length > 1 else None
    )
    return row


def summarize(trials: list[dict]) -> dict:
    ratios = [r["draft_over_target_step_ratio"] for r in trials if r["draft_over_target_step_ratio"] is not None]
    chosen = [p for row in trials for p in row["draft"]["selected_probabilities"]]
    return {
        "draft_over_target_step_ratio_median": median(ratios) if ratios else None,
        "draft_over_target_step_ratio_range": [min(ratios), max(ratios)] if ratios else None,
        "selected_probability_median": median(chosen),
        "selected_probability_range": [min(chosen), max(chosen)],
        "methods": {
            mode: {field: (median(row[mode][field] for row in trials)
                           if trials[0][mode][field] is not None else None)
                   for field in ("prefill_seconds", "decode_step_seconds", "latency_seconds", "tokens_per_second")}
            for mode in ("draft", "target")
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", required=True, type=Path)
    parser.add_argument("--target", type=Path, help="Required for CUDA dual-model sweep")
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reserve-mib", type=int, default=256)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.reserve_mib < 0 or args.warmups < 1 or args.repetitions < 2:
        parser.error("use a nonnegative reserve, at least one warmup and at least two repetitions")
    if args.output.exists():
        parser.error("output already exists; use a new filename")
    if args.device == "cuda" and (args.target is None or not torch.cuda.is_available()):
        parser.error("CUDA sweep requires CUDA and a local target directory")
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    dtype = "float16" if device.type == "cuda" else "bfloat16"
    reserve = args.reserve_mib * (1 << 20)
    torch.set_num_threads(2 if device.type == "cuda" else 4)
    with (ROOT / "configs" / "phase0.toml").open("rb") as file:
        pins = tomllib.load(file)["models"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"device": str(device), "dtype": dtype, "torch": torch.__version__,
              "cuda_runtime": torch.version.cuda, "transformers": transformers_version,
              "model_pins": pins, "memory_reserve_bytes": reserve, "warmups": args.warmups,
              "repetitions": args.repetitions, "cases": []}
    try:
        verify_checkpoint(args.draft, "draft")
        if args.device == "cpu":
            draft, report["draft_load"] = load_stage(args.draft, pins["draft_revision"], device,
                                                     dtype, reserve, PINS["draft"][0])
            report["validation"] = validate_draft(draft, DraftGenerator(draft, reserve_bytes=reserve))
            print("CPU draft greedy and stochastic validation passed.", flush=True)
        else:
            verify_checkpoint(args.target, "target")
            target, report["target_load"] = load_stage(args.target, pins["target_revision"], device,
                                                       dtype, reserve, sum(value[0] for value in PINS.values()))
            draft, report["draft_load"] = load_stage(args.draft, pins["draft_revision"], device,
                                                     dtype, reserve, PINS["draft"][0])
            vocabulary = validate_compatibility(target, draft)
            report["compatibility"] = {
                "output_width": vocabulary.size, "mapped_ids": len(vocabulary.token_ids),
                "excluded_ids": vocabulary.excluded_ids, "actual_output_width_verified": True,
                "tokenizer_configuration_equal": True, "bos_id": draft.tokenizer.bos_token_id,
                "eos_ids": draft.metadata.eos_token_ids, "pad_id": draft.tokenizer.pad_token_id,
                "target_context": target.metadata.context_window, "draft_context": draft.metadata.context_window,
                "target_attention": target.model.config._attn_implementation,
                "draft_attention": draft.model.config._attn_implementation,
            }
            report["combined_weight_bytes"] = report["target_load"]["weight_bytes"] + report["draft_load"]["weight_bytes"]
            generator = DraftGenerator(draft, vocabulary, reserve_bytes=reserve)
            engine = AutoregressiveEngine(target)
            report["validation"] = validate_draft(draft, generator)
            prompt_ids = {name: target.encode(text) for name, text in PROMPTS.items()}
            practical_limit = min(target.metadata.context_window, draft.metadata.context_window) - max(LENGTHS)
            long_count = min(512, practical_limit)
            prompt_ids["long"] = tuple(islice(cycle(target.encode(PASSAGE)), long_count))
            report["prompt_ids"] = prompt_ids
            report["dual_cache_probe"] = hold_target_probe(target, draft, generator, prompt_ids["long"], reserve)
            save_json(args.output, report)
            rng = Random(42)
            for category, prefix in prompt_ids.items():
                require_headroom(target.model, 2 * (kv_bytes(target.model, len(prefix) + 8)
                                                     + kv_bytes(draft.model, len(prefix) + 8)), reserve)
                g_draft = generator.propose(prefix, max(LENGTHS), eos_token_ids=()).token_ids
                g_target = target_run(engine, vocabulary, prefix, max(LENGTHS), SamplingConfig(), reserve).generated_token_ids
                for length in LENGTHS:
                    agreement = [a == b for a, b in zip(g_draft[:length], g_target[:length])]
                    runs = []
                    for index in range(args.warmups + args.repetitions):
                        row = trial(engine, generator, vocabulary, prefix, length, 42 + index,
                                    rng.sample(["draft", "target"], 2), reserve)
                        if index >= args.warmups:
                            runs.append(row)
                    report["cases"].append({
                        "category": category, "prompt_tokens": len(prefix), "proposal_length": length,
                        "greedy_draft_ids": g_draft[:length], "greedy_target_ids": g_target[:length],
                        "greedy_position_matches": sum(agreement),
                        "greedy_common_prefix": next((i for i, match in enumerate(agreement) if not match), length),
                        "runs": runs, "summary": summarize(runs),
                    })
                    save_json(args.output, report)
                    print(f"{category} length={length}: {len(runs)} matched-cost repetitions", flush=True)
    except (OSError, RuntimeError, ValueError, AssertionError) as error:
        report["error"] = str(error)
        save_json(args.output, report)
        raise
    save_json(args.output, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
