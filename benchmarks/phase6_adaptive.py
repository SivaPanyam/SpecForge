"""Calibrate and evaluate the adaptive controller on disjoint local fixtures."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import platform
import random
from statistics import median
from pathlib import Path

import torch
from transformers import __version__ as transformers_version

from benchmarks.phase2_profile import ROOT, save_json
from benchmarks.phase3_draft import PINS, load_stage, memory, verify_checkpoint
from benchmarks.phase5_retrieval import DRAFT_REVISION, TARGET_REVISION, build_index
from specforge.adaptive import AdaptiveEngine, calibration_identity
from specforge.controller import CACHED, Calibration, Estimate, PolicyConfig, context_bucket
from specforge.generation import AutoregressiveEngine, GenerationConfig
from specforge.retrieval import RetrievalEngine
from specforge.speculative import DRAFT_LENGTHS, SpeculativeEngine

CALIBRATION = {
    "short": "Once upon a time, there lived a",
    "long": "A telescope collects light from stars. " * 18 + "A cache stores",
}
HELDOUT = {
    "code": "def add(a, b):",
    "unseen": "The orchestra rehearsed beside the ocean.",
    "long": "An engineer recorded the readings yesterday. " * 19 + "A cache stores the result of",
    "short": "The",
}


def make_estimates(observations):
    entries = []
    for (bucket, arm), group in sorted(observations.items()):
        transitions = [row.transition for row in group if row.transition > 0]
        entries.append((bucket, arm, Estimate(
            len(group), median(row.seconds - row.transition for row in group),
            median(row.committed for row in group), median(row.draft for row in group),
            median(row.lookup for row in group), median(row.verify for row in group),
            median(row.sync for row in group), median(transitions) if transitions else 0.,
        )))
    return tuple(entries)


def timed(engine, prefix, config, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    result = engine.generate_ids(prefix, config)
    decisions = getattr(result, "decisions", ())
    rounds = getattr(result, "rounds", ())
    observed = [item.observed for item in decisions]
    selection = Counter(f"{item.arm[0]}-{item.arm[1]}" for item in observed)
    errors = [item.prediction_error for item in decisions if item.prediction_error is not None]
    return result, {
        "seconds": result.duration_seconds, "tokens": result.generated_token_count,
        "ttft": result.first_token_seconds, "forwards": result.forward_pass_count,
        "controller_seconds": sum(item.controller for item in observed),
        "transition_seconds": sum(item.transition for item in observed), "selection": selection,
        "switches": getattr(result, "switches", 0), "fallbacks": getattr(result, "fallbacks", 0),
        "fallback_reasons": Counter(item.fallback for item in decisions if item.fallback),
        "rounds": len(observed or rounds) or result.generated_token_count,
        "committed": sum(item.committed for item in observed or rounds) or result.generated_token_count,
        "accepted": sum(item.accepted for item in observed or rounds),
        "proposed": sum(item.proposed for item in observed)
                    if decisions else sum(item.proposed for item in rounds),
        "hits": sum(item.hit is True for item in observed) if decisions else
                sum(item.lookup.reason == "hit" for item in rounds if hasattr(item, "lookup")),
        "retrieval_rounds": sum(item.hit is not None for item in observed) if decisions else
                            sum(hasattr(item, "lookup") for item in rounds),
        "prediction_abs_error_s": [abs(value) for value in errors],
        "memory": memory(device),
    }


def summarize(rows):
    by_arm = defaultdict(list)
    for row in rows:
        by_arm[row["arm"]].append(row)
    summary = {}
    for arm, group in sorted(by_arm.items()):
        def count(field):
            return sum(row[field] for row in group)

        def combine(field):
            return dict(sum((Counter(row[field]) for row in group), Counter()))

        errors = [value for row in group for value in row["prediction_abs_error_s"]]
        summary[arm] = dict(
            trials=len(group), parity=count("parity"), selection=combine("selection"),
            fallback_reasons=combine("fallback_reasons"),
            tokens_per_second=median(row["tokens"] / row["seconds"] for row in group),
            paired_speedup=median(row["speedup"] for row in group),
            speedup_range=[min(row["speedup"] for row in group), max(row["speedup"] for row in group)],
            median_ttft_ms=1000 * median(row["ttft"] for row in group),
            median_controller_ms=1000 * median(row["controller_seconds"] for row in group),
            median_transition_ms=1000 * median(row["transition_seconds"] for row in group),
            switches=count("switches"), fallbacks=count("fallbacks"),
            committed_per_round=count("committed") / count("rounds"),
            accepted_per_proposed=count("accepted") / count("proposed") if count("proposed") else None,
            retrieval_hit_rate=count("hits") / count("retrieval_rounds") if count("retrieval_rounds") else None,
            median_prediction_error_ms=1000 * median(errors) if errors else None,
            peak_allocated_mib=max(row["memory"].get("peak_allocated_bytes", 0) for row in group) / 2**20,
            peak_reserved_mib=max(row["memory"].get("peak_reserved_bytes", 0) for row in group) / 2**20,
            peak_host_mib=max(row["memory"]["process_peak_rss_bytes"] or row["memory"]["process_rss_bytes"]
                              for row in group) / 2**20,
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--smoke-only", "--cpu-smoke", action="store_true", help="Run pretrained parity and transitions only")
    args = parser.parse_args()
    paths = [args.output, args.output.with_suffix(".calibration.json"), args.output.with_suffix(".summary.json"),
             args.output.with_suffix(".index.sfi")]
    if any(path.exists() for path in paths) or min(args.warmups, args.repeats) < 1:
        parser.error("require unused output paths and positive warmups/repeats")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    dtype = "float16" if device.type == "cuda" else "bfloat16"
    policy = PolicyConfig()
    adapters, loads = {}, {}
    for role, name, revision in (("target", "360M", TARGET_REVISION), ("draft", "135M", DRAFT_REVISION)):
        path = ROOT / "models/tokenizers" / f"SmolLM2-{name}"
        verify_checkpoint(path, role)
        adapters[role], loads[role] = load_stage(path, revision, device, dtype, policy.reserve_bytes, PINS[role][0])
    target, draft = adapters["target"], adapters["draft"]
    index, index_info = build_index(target, 72)
    index.save(paths[3])
    adaptive = AdaptiveEngine(target, draft=draft, index=index, policy=policy)
    cached = AutoregressiveEngine(target)
    config = GenerationConfig(cache_mode="cached", max_new_tokens=8, eos_token_ids=(), profile=True)
    smoke_prefix = target.encode(HELDOUT["code"])
    reference = cached.generate_ids(smoke_prefix, config)
    smoke = {}
    for arm in (CACHED, ("retrieval", 4), ("neural", 4)):
        result = adaptive.calibration_run(smoke_prefix, config, arm)
        smoke[str(arm)] = dict(parity=result.generated_token_ids == reference.generated_token_ids,
                               selected=[decision.selected.arm for decision in result.decisions])
        if not all(decision.selected.arm == arm for decision in result.decisions):
            raise RuntimeError(f"smoke arm did not execute: {arm}")
    sampled = replace(config, do_sample=True, temperature=.8, top_k=30, top_p=.9, seed=610)
    exploring = AdaptiveEngine(target, draft=draft,
                               policy=replace(policy, exploration=True, cooldown_tokens=0, min_rounds=0))
    sampled_result = exploring.generate_ids(smoke_prefix, sampled)
    smoke["sampled"] = dict(repeatable=sampled_result.generated_token_ids ==
                           exploring.generate_ids(smoke_prefix, sampled).generated_token_ids,
                           methods=sorted({item.selected.arm[0] for item in sampled_result.decisions}))
    report = dict(platform=platform.platform(), torch=str(torch.__version__), transformers=transformers_version,
                  device=str(device), dtype=dtype, loads=loads, smoke=smoke, index=index_info,
                  warmups=args.warmups, repetitions=args.repeats, seed=610, policy=asdict(policy),
                  calibration_fixture_ids=list(CALIBRATION), evaluation_fixture_ids=list(HELDOUT))
    if not all(smoke[str(arm)]["parity"] for arm in (CACHED, ("retrieval", 4), ("neural", 4))):
        save_json(args.output, report)
        return 1
    if args.smoke_only:
        save_json(args.output, report)
        return int(not smoke["sampled"]["repeatable"])

    observations = defaultdict(list)
    arms = (CACHED, *((name, size) for name in ("neural", "retrieval") for size in DRAFT_LENGTHS))
    for label, prompt in CALIBRATION.items():
        prefix = target.encode(prompt)
        for arm in arms:
            print(f"calibrate {label} {arm}", flush=True)
            for repeat in range(-args.warmups, 2):
                result = adaptive.calibration_run(prefix, config, arm)
                if repeat >= 0:
                    for decision in result.decisions:
                        observation = decision.observed
                        if decision.selected.arm == arm:
                            observations[context_bucket(observation.context), arm].append(observation)
    calibration = Calibration(calibration_identity(target, draft, index, config), make_estimates(observations))
    calibration.save(paths[1])
    if calibration != Calibration.load(paths[1]):
        raise RuntimeError("calibration snapshot failed round trip")
    engines = {
        "B0": cached,
        "B1": SpeculativeEngine(target, draft, draft_length=4),
        "B2": RetrievalEngine(target, index, draft_length=4),
        "B3": AdaptiveEngine(target, draft=draft, index=index, policy=policy, calibration=calibration),
        "B4": AdaptiveEngine(target, draft=draft, index=index, policy=replace(policy, memory_gating=False),
                             calibration=calibration),
        "B5": AdaptiveEngine(target, draft=draft, index=index,
                             policy=replace(policy, improvement=0., cooldown_tokens=0, min_rounds=0),
                             calibration=calibration),
    }
    rows = []
    rng = random.Random(610)
    for label, prompt in HELDOUT.items():
        prefix = target.encode(prompt)
        print(f"evaluate {label}", flush=True)
        for repeat in range(-args.warmups, args.repeats):
            order = list(engines)
            rng.shuffle(order)
            matched = {arm: timed(engines[arm], prefix, config, device) for arm in order}
            baseline, base_stats = matched["B0"]
            for arm, (result, row) in matched.items():
                parity = result.generated_token_ids == baseline.generated_token_ids
                if repeat >= 0 or not parity:
                    row.update(arm=arm, case=label, repeat=repeat, parity=parity,
                               speedup=base_stats["seconds"] / row["seconds"])
                    if not parity:
                        row.update(expected=baseline.generated_token_ids, observed=result.generated_token_ids)
                    rows.append(row)
    summary = summarize([row for row in rows if row["repeat"] >= 0])
    save_json(args.output, {**report, "rows": rows, "summary": summary})
    save_json(paths[2], summary)
    return int(not all(row["parity"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
