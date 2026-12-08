"""Run pinned, offline retrieval parity and paired performance measurements."""
import argparse
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
import random
from statistics import median
from time import perf_counter
import tracemalloc

import torch
from transformers import __version__ as transformers_version

from benchmarks.phase2_profile import ROOT, save_json
from benchmarks.phase3_draft import PINS, load_stage, memory, verify_checkpoint
from specforge.generation import AutoregressiveEngine, GenerationConfig
from specforge.retrieval import RetrievalEngine
from specforge.retrieval_index import CorpusDocument, SuffixIndex
from specforge.speculative import DRAFT_LENGTHS, SpeculativeEngine

TARGET_REVISION = "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"
DRAFT_REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
BUILD = (
    "red blue red blue red blue red blue red blue red blue red blue",
    "Once upon a time, an engineer kept a notebook beside the telescope.",
    "Once upon a time, a farmer opened the windows before daybreak.",
    "def add(a, b):\n    return a + b\n\ndef subtract(a, b):\n    return a - b",
    "A cache stores the result of a calculation to avoid redundant work.",
    "Green trees shade the path. The path crosses a bridge over a quiet river.",
    "Alpha copper violet nickel cedar quartz oak bronze boundary marker",
    "The weather near the coast depends on the direction of the wind.",
)
PROMPTS = {
    "repetition": "red blue red blue red blue",
    "common": "Once upon a time",
    "unseen": "A committee in Reykjavík reviewed the opera score.",
    "code": "def add(a, b):",
    "short": "The",
    "long": "A notebook records the observations of a telescope. " * 64 + "A cache stores the result of",
    "no_match": "Zygomorphic fjord xylophones.",
    "ambiguous": "Once upon a time,",
    "multiple_documents": "the",
    "boundary": "bronze boundary marker",
}


def document(identifier, text, split="build"):
    return CorpusDocument(identifier, "benchmarks/phase5_retrieval.py", "phase5-fixtures-v1",
                          "MIT", split, text)


def build_index(target, count):
    docs = [document(f"build-{i:03}", text) for i, text in enumerate(BUILD[:count])]
    if count > len(BUILD):
        for i in range(count - len(BUILD)):
            docs.append(document(f"extra-{i:03}", f"Catalog entry {i} records mineral specimens from district {i}."))
    docs.extend(document(f"prompt-{name}", text, "validation" if i % 2 else "test")
                for i, (name, text) in enumerate(PROMPTS.items()))
    tracemalloc.start()
    try:
        start = perf_counter()
        index = SuffixIndex.build(target, docs)
        duration = perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return index, dict(build_seconds=duration, python_build_peak_bytes=peak,
                       estimated_resident_bytes=index.resident_bytes, manifest=index.manifest())


def measure(engine, prefix, config, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    result = engine.generate_ids(prefix, config)
    stats = memory(device)
    rounds = getattr(result, "rounds", ())
    retrieval = [row for row in rounds if hasattr(row, "lookup")]
    return result, dict(
        seconds=result.duration_seconds, first_token_seconds=result.first_token_seconds,
        prefill_seconds=result.prefill_seconds, decode_forward_seconds=result.decode_seconds,
        tokens=result.generated_token_count, forward_calls=result.forward_pass_count,
        target_positions=sum(row.input_positions for row in result.forwards),
        cache_bytes=result.cache_payload_bytes, memory=stats, rounds=len(rounds),
        hits=sum(row.lookup.reason == "hit" for row in retrieval),
        misses=sum(row.lookup.reason == "miss" for row in retrieval),
        timeouts=sum(row.lookup.reason == "timeout" for row in retrieval),
        suffix_lengths=[row.lookup.suffix_length for row in retrieval],
        occurrences_inspected=sum(row.lookup.occurrences_inspected for row in retrieval),
        proposed=sum(row.proposed for row in rounds), accepted=sum(row.accepted for row in rounds),
        committed=sum(row.committed for row in rounds),
        lookup_seconds=sum(row.lookup_seconds for row in retrieval),
        prepare_seconds=sum(row.prepare_seconds for row in retrieval),
        verification_seconds=sum(row.verification_seconds for row in retrieval),
        rollback_seconds=sum(row.rollback_seconds for row in retrieval),
    )


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["arm"]].append(row)
    result = {}
    for name, group in groups.items():
        ratios = [row["paired_speedup"] for row in group]
        proposed = sum(row["proposed"] for row in group)
        rounds = sum(row["rounds"] for row in group)
        accepted = sum(row["accepted"] for row in group)
        hits = sum(row["hits"] for row in group)
        suffix_lengths = [length for row in group for length in row["suffix_lengths"] if length]
        peak_vram = [row["memory"]["peak_allocated_bytes"] for row in group if "peak_allocated_bytes" in row["memory"]]
        result[name] = dict(
            trials=len(group), parity=sum(row["parity"] for row in group),
            median_seconds=median(row["seconds"] for row in group),
            median_tokens_per_second=median(row["tokens"] / row["seconds"] for row in group),
            median_speedup=median(ratios), speedup_range=[min(ratios), max(ratios)],
            accepted_per_round=accepted / rounds if rounds else None,
            candidate_utilization=accepted / proposed if proposed else None,
            hits=hits, misses=sum(row["misses"] for row in group),
            hit_rate=hits / rounds if name.startswith(("B2", "B3", "B4")) and rounds else None,
            mean_matched_suffix=sum(suffix_lengths) / len(suffix_lengths) if suffix_lengths else None,
            committed_per_round=sum(row["committed"] for row in group) / rounds if rounds else None,
            peak_allocated_bytes=max(peak_vram, default=None),
            timeouts=sum(row["timeouts"] for row in group),
            median_lookup_ms=1000 * median(row["lookup_seconds"] for row in group),
            median_verification_ms=1000 * median(row["verification_seconds"] for row in group),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--validate-only", action="store_true", help="Run only the pretrained target retrieval checks")
    args = parser.parse_args()
    if args.repeats < 1 or args.warmups < 1:
        parser.error("positive repetition and warmup counts required")
    artifacts = [args.output, *(args.output.with_suffix(suffix) for suffix in
                                (".summary.json", ".small.sfi", ".large.sfi"))]
    if any(path.exists() for path in artifacts):
        parser.error("an output artifact already exists")
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device)
    dtype = "float16" if device.type == "cuda" else "bfloat16"
    target_path = ROOT / "models/tokenizers/SmolLM2-360M"
    draft_path = ROOT / "models/tokenizers/SmolLM2-135M"
    reserve = 256 << 20
    verify_checkpoint(target_path, "target")
    target, target_load = load_stage(target_path, TARGET_REVISION, device, dtype, reserve, PINS["target"][0])
    small, small_info = build_index(target, 4)
    large, large_info = build_index(target, 72)
    config = GenerationConfig(max_new_tokens=8, eos_token_ids=(), profile=True, cache_mode="cached")
    prefixes = {name: target.encode(text)[-512 if args.device == "cuda" else -128:]
                for name, text in PROMPTS.items()}
    cached = AutoregressiveEngine(target)
    rng = random.Random(305)
    probes = {}
    for label, index, info in (("small", small, small_info), ("large", large, large_info)):
        path = args.output.with_suffix(f".{label}.sfi")
        path.parent.mkdir(parents=True, exist_ok=True)
        index.save(path)
        loaded = SuffixIndex.load(path)
        loaded.assert_compatible(target)
        started = perf_counter()
        hits = [loaded.retrieve(prefix, 4) for _ in range(20) for prefix in prefixes.values()]
        probes[label] = dict(**info, file_bytes=path.stat().st_size,
                             lookup_seconds=perf_counter() - started, lookups=len(hits),
                             hits=sum(hit.reason == "hit" for hit in hits))
    baseline = cached.generate_ids(prefixes["repetition"], config)
    for strategy in ("linear", "tree-reference"):
        result = RetrievalEngine(target, large, strategy=strategy).generate_ids(prefixes["repetition"], config)
        if result.generated_token_ids != baseline.generated_token_ids:
            raise RuntimeError(f"target-only {strategy} probe diverged")
    sampled = GenerationConfig(max_new_tokens=8, cache_mode="cached", do_sample=True, seed=305, top_p=.9)
    fallback = RetrievalEngine(target, large).generate_ids(prefixes["short"], sampled)
    if fallback.generated_token_ids != cached.generate_ids(prefixes["short"], sampled).generated_token_ids:
        raise RuntimeError("seeded stochastic fallback diverged")
    if args.validate_only:
        save_json(args.output, dict(device=str(device), dtype=dtype, torch=torch.__version__,
                                    transformers=transformers_version, target_revision=TARGET_REVISION,
                                    target_load=target_load, indexes=probes, seed=305,
                                    target_only_parity=True, seeded_fallback_parity=True))
        return 0
    verify_checkpoint(draft_path, "draft")
    draft, draft_load = load_stage(draft_path, DRAFT_REVISION, device, dtype, reserve, PINS["draft"][0])
    engines = {"B0": cached}
    for length in DRAFT_LENGTHS:
        engines[f"B1-{length}"] = SpeculativeEngine(target, draft, draft_length=length)
        engines[f"B2-{length}"] = RetrievalEngine(target, large, draft_length=length)
        engines[f"B3-{length}"] = RetrievalEngine(target, large, draft_length=length, strategy="tree-reference")
    engines["B4"] = RetrievalEngine(target, large, min_suffix=64)
    results = []
    for name, prefix in prefixes.items():
        print(f"{device}: {name} ({len(prefix)} positions)", flush=True)
        for repeat in range(-args.warmups, args.repeats):
            order = list(engines)
            rng.shuffle(order)
            paired = {}
            for arm in order:
                result, row = measure(engines[arm], prefix, config, device)
                paired[arm] = (result, row)
            reference, base = paired["B0"]
            for arm, (result, row) in paired.items():
                parity = result.generated_token_ids == reference.generated_token_ids
                if arm == "B4" and (row["hits"] or row["timeouts"]):
                    raise RuntimeError("miss control retrieved a candidate")
                if not parity or repeat >= 0:
                    row.update(case=name, input_positions=len(prefix), arm=arm, repeat=repeat, parity=parity,
                               paired_speedup=base["seconds"] / row["seconds"])
                    if not parity:
                        row.update(observed=result.generated_token_ids, expected=reference.generated_token_ids)
                    results.append(row)
    report = dict(device=str(device), dtype=dtype, torch=torch.__version__, transformers=transformers_version,
                  device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  warmups=args.warmups, repeats=args.repeats, seed=305, cpu_threads=args.cpu_threads,
                  target_revision=TARGET_REVISION, draft_revision=DRAFT_REVISION, target_load=target_load,
                  draft_load=draft_load, indexes=probes, target_only_parity=True, seeded_fallback_parity=True,
                  rows=results, summary=summarize([row for row in results if row["repeat"] >= 0]))
    save_json(args.output, report)
    save_json(args.output.with_suffix(".summary.json"), report["summary"])
    print(report["summary"])
    return int(not all(row["parity"] for row in results))


if __name__ == "__main__":
    raise SystemExit(main())
