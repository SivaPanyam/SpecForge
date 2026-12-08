"""Execute frozen Phase 7 pairs sequentially and checkpoint each complete block."""
import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import json
from math import isfinite
import os
from pathlib import Path
import platform
from random import Random
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from transformers import __version__ as transformers_version

from benchmarks.phase2_profile import ROOT, save_json
from benchmarks.phase3_draft import PINS, load_stage, verify_checkpoint
from benchmarks.phase6_adaptive import make_estimates, timed
from benchmarks.phase7_design import digest, json_bytes, validate_manifest, write_new
from specforge.adaptive import AdaptiveEngine, calibration_identity
from specforge.controller import CACHED, Calibration, PolicyConfig, context_bucket
from specforge.generation import AutoregressiveEngine, GenerationConfig
from specforge.retrieval import RetrievalEngine
from specforge.retrieval_index import SuffixIndex
from specforge.speculative import DRAFT_LENGTHS, SpeculativeEngine


def block_id(case, repeat):
    suffix = "warmup" if repeat == -1 else f"warmup-{abs(repeat)}" if repeat < -1 else f"{repeat:02}"
    return f"{case['id']}--{suffix}"


def order_for(case, arms, repeat, seed):
    ordered = sorted(arms)
    Random(f"{seed}:{case}:{repeat}").shuffle(ordered)
    return ordered


def checkpoint(path, block):
    """Publish a complete block without overwriting a previous run."""
    with NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(json_bytes(block))
            file.flush()
            os.fsync(file.fileno())
        except BaseException:
            file.close()
            temporary.unlink()
            raise
    try:
        if os.name == "nt":
            temporary.rename(path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def match_rows(rows, budget, eos, limit):
    reference = rows["B0"]

    def eligible(row):
        return (not row.get("error") and isfinite(row["seconds"]) and row["seconds"] > 0 and
                0 <= row["tokens"] <= budget and (eos or row["tokens"] == budget) and
                row["memory"].get("peak_allocated_bytes", 0) <= limit)

    baseline_valid = eligible(reference)
    for row in rows.values():
        left, right = reference.get("output", ()), row.get("output", ())
        mismatch = None
        if left != right:
            mismatch = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b),
                            min(len(left), len(right)))
        row["first_mismatch"] = mismatch
        row["parity"] = not reference.get("error") and not row.get("error") and mismatch is None
        row["valid"] = bool(row["parity"] and baseline_valid and eligible(row))
        row["speedup"] = reference["seconds"] / row["seconds"] if row["valid"] else None


def calibration_for(path, engine, manifest, prompts, condition, config):
    if path.exists():
        snapshot = Calibration.load(path)
    else:
        observations = defaultdict(list)
        cal_config = replace(config, max_new_tokens=8)
        definitions = [case for case in manifest["cases"] if case["split"] == "calibration"]
        arms = (CACHED, *((style, length) for style in ("neural", "retrieval") for length in DRAFT_LENGTHS))
        for case in definitions:
            for arm in arms:
                engine.calibration_run(prompts[case["id"]], cal_config, arm)
                result = engine.calibration_run(prompts[case["id"]], cal_config, arm)
                for decision in result.decisions:
                    observation = decision.observed
                    if decision.selected.arm == arm:
                        observations[context_bucket(observation.context), arm].append(observation)
        snapshot = Calibration(calibration_identity(engine.target, engine.draft, engine.index, config),
                               make_estimates(observations))
        snapshot.save(path)
    if snapshot.identity != calibration_identity(engine.target, engine.draft, engine.index, config):
        raise ValueError(f"calibration snapshot is incompatible with {condition}")
    return snapshot


def measurements(engine, prefix, config, device):
    result, row = timed(engine, prefix, config, device)
    row.update(output=result.generated_token_ids, termination=result.termination,
               cache=asdict(result.final_cache_position) if result.final_cache_position else None,
               prefill=result.prefill_seconds, target_positions=sum(step.input_positions for step in result.forwards))
    row["post_first_per_token"] = ((row["seconds"] - row["ttft"]) / (row["tokens"] - 1)
                                   if row["tokens"] > 1 else None)
    row["draft_seconds"] = row["verify_seconds"] = row["lookup_seconds"] = row["sync_seconds"] = 0.
    row["draft_positions"] = row["draft_forwards"] = None
    rounds = getattr(result, "rounds", ())
    if rounds and hasattr(rounds[0], "draft_positions"):
        row.update(draft_seconds=sum(r.draft_seconds for r in rounds),
                   verify_seconds=sum(r.target_seconds + r.decision_seconds for r in rounds),
                   sync_seconds=sum(r.synchronization_seconds for r in rounds),
                   draft_prefill=result.draft_prefill_seconds,
                   draft_positions=len(prefix) + sum(sum(r.draft_positions) for r in rounds),
                   draft_forwards=1 + sum(len(r.draft_positions) for r in rounds))
    if rounds and hasattr(rounds[0], "lookup_seconds"):
        row.update(lookup_seconds=sum(r.lookup_seconds for r in rounds),
                   verify_seconds=sum(r.verification_seconds for r in rounds),
                   sync_seconds=sum(r.rollback_seconds for r in rounds))
    decisions = getattr(result, "decisions", ())
    row["predictions"] = []
    if decisions:
        row.update(draft_seconds=sum(d.observed.draft for d in decisions),
                   verify_seconds=sum(d.observed.verify for d in decisions),
                   lookup_seconds=sum(d.observed.lookup for d in decisions),
                   sync_seconds=sum(d.observed.sync for d in decisions))
        row["predictions"] = [
            dict(context=d.context, budget=config.max_new_tokens, arm=d.selected.arm,
                 predicted=d.selected.predicted_seconds, actual=d.observed.seconds,
                 switched=d.previous[0] != d.executed[0], reason=d.selected.reason)
            for d in decisions if d.selected.predicted_seconds is not None
        ]
    return row


def run(directory, expected_hash, *, cpu=False, runtime_minutes=None):
    starting = perf_counter()
    manifest_bytes = (directory / "manifest.json").read_bytes()
    fingerprint = digest(manifest_bytes)
    if fingerprint != expected_hash:
        raise ValueError("manifest hash differs from the frozen experiment")
    manifest = json.loads(manifest_bytes)
    prompts = json.loads((directory / "prompts.json").read_bytes())
    validate_manifest(manifest, prompts)
    identity = manifest.get("identity")
    if identity:
        from benchmarks.phase7_v2 import engine_identity
        from specforge.adaptive import GREEDY_POLICY_VERSION

        if (identity["policy"] != GREEDY_POLICY_VERSION or identity["source_sha256"] != engine_identity()):
            raise ValueError("v2 manifest was frozen for a different adaptive engine")
    env = manifest["environment"]
    device = torch.device("cpu" if cpu else "cuda")
    dtype = "bfloat16" if cpu else env["dtype"]
    torch.set_num_threads(env["cpu_threads"])
    if not cpu:
        actual = (torch.cuda.get_device_name(device), str(torch.__version__), transformers_version,
                  platform.python_version())
        if actual != (env["device"], env["torch"], env["transformers"], env["python"]):
            raise RuntimeError(f"host differs from the frozen environment: {actual}")
    policy = PolicyConfig(reserve_bytes=manifest["limits"]["reserve_mib"] << 20)
    raw = directory / ("cpu" if cpu else "raw")
    raw.mkdir(exist_ok=True)
    adapters, loads = {}, {}
    for role, size in (("target", 360), ("draft", 135)):
        local = ROOT / f"models/tokenizers/SmolLM2-{size}M"
        verify_checkpoint(local, role)
        adapters[role], loads[role] = load_stage(local, manifest[role], device, dtype,
                                                  policy.reserve_bytes, PINS[role][0])
    target, draft = adapters["target"], adapters["draft"]
    if identity and not cpu and target.model.config._attn_implementation != identity["attention_backend"]:
        raise RuntimeError("target attention backend differs from the frozen v2 policy")
    indexes = {}
    index_load_seconds = {}
    for condition, spec in manifest["indexes"].items():
        path = directory / spec["file"]
        if digest(path.read_bytes()) != spec["hash"]:
            raise ValueError(f"frozen index integrity mismatch: {condition}")
        tick = perf_counter()
        indexes[condition] = SuffixIndex.load(path)
        index_load_seconds[condition] = perf_counter() - tick
    cfg = GenerationConfig(cache_mode="cached", eos_token_ids=(), profile=True)
    cached = AutoregressiveEngine(target)
    fixed_neural = {f"B{i}": SpeculativeEngine(target, draft, draft_length=n)
                    for i, n in enumerate(DRAFT_LENGTHS, 1)}
    adaptive = {}
    calibration_hashes = {}
    calibration_seconds = {}
    for condition in ("external", "high", "low") if not cpu else ("external",):
        index = indexes[condition]
        engine = AdaptiveEngine(target, draft=draft, index=index, policy=policy)
        snapshot = None
        if not cpu:
            path = directory / f"calibration-{condition}.json"
            tick = perf_counter()
            snapshot = calibration_for(path, engine, manifest, prompts, condition, cfg)
            calibration_seconds[condition] = perf_counter() - tick
            calibration_hashes[condition] = digest(path.read_bytes())
        adaptive[condition] = {
            "B10": AdaptiveEngine(target, draft=draft, index=index, policy=policy, calibration=snapshot),
            "B11": AdaptiveEngine(target, draft=draft, index=index, calibration=snapshot,
                                  policy=replace(policy, min_rounds=0, cooldown_tokens=0, improvement=0.)),
            "B12": AdaptiveEngine(target, draft=draft, index=index, calibration=snapshot,
                                  policy=replace(policy, memory_gating=False)),
        }
    if identity and not cpu and "calibration_hashes" in identity:
        if calibration_hashes != identity["calibration_hashes"]:
            raise ValueError("performance calibration differs from the passed parity run")
    record = dict(hash=fingerprint, device=str(device), dtype=dtype, platform=platform.platform(),
                  target_attention=target.model.config._attn_implementation,
                  torch=str(torch.__version__), transformers=transformers_version,
                  python=platform.python_version(), loads=loads, index_load_seconds=index_load_seconds,
                  calibration_seconds=calibration_seconds, calibration_hashes=calibration_hashes)
    run_info = raw / "setup.json"
    if not run_info.exists():
        if not cpu:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,memory.total",
                                  "--format=csv,noheader"], capture_output=True, text=True, check=False)
            record["driver_and_total"] = gpu.stdout.strip()
        write_new(run_info, record)
    else:
        stored = json.loads(run_info.read_bytes())
        if any(stored[key] != record[key] for key in ("hash", "device", "dtype", "calibration_hashes")):
            raise ValueError("cannot resume with a different setup")
    cases = [case for case in manifest["cases"] if case["split"] == "test"]
    if cpu:
        cases = [dict(next(case for case in manifest["cases"] if case["id"] == "validation"),
                      arms=["B0", "B3", "B7", "B10"], budget=4)]
    planned = []
    for case in cases:
        reps = range(0, 1) if cpu or case["eos"] else range(-manifest["warmups"], manifest["repetitions"])
        planned.extend((case, repeat) for repeat in reps)
    minutes = manifest["limits"]["max_gpu_hours"] * 60
    if runtime_minutes is not None:
        minutes = min(runtime_minutes, minutes)
    completed = []
    invalid = 0
    for case, repeat in planned:
        identifier = block_id(case, repeat)
        path = raw / f"{identifier}.json"
        if path.exists():
            stored = json.loads(path.read_bytes())
            if (stored["manifest"] != fingerprint or stored["case"] != case or stored["repeat"] != repeat or
                    set(stored["rows"]) != set(case["arms"])):
                raise ValueError(f"invalid resume block: {identifier}")
            completed.append(identifier)
            invalid += sum(not row["valid"] for row in stored["rows"].values())
            continue
        if (perf_counter() - starting) / 60 >= minutes:
            break
        if repeat in (-1, 0):
            print(f"{device}: {identifier}", flush=True)
        condition = case["condition"]
        index = indexes[condition]
        engines = {"B0": cached, **fixed_neural, **adaptive[condition]}
        for i, n in enumerate(DRAFT_LENGTHS, 5):
            if f"B{i}" in case["arms"]:
                engines[f"B{i}"] = RetrievalEngine(target, index, draft_length=n)
        if "B9" in case["arms"]:
            engines["B9"] = RetrievalEngine(target, index, draft_length=4, strategy="tree-reference")
        if "B14" in case["arms"]:
            engines["B14"] = RetrievalEngine(target, indexes["prompt-" + case["id"]], draft_length=4)
        config = replace(cfg, max_new_tokens=case["budget"], eos_token_ids=None if case["eos"] else ())
        order = order_for(case["id"], case["arms"], repeat, manifest["order_seed"])
        rows = {}
        for arm in order:
            try:
                rows[arm] = measurements(engines[arm], prompts[case["id"]], config, device)
            except (ValueError, RuntimeError, OSError) as error:
                rows[arm] = dict(error=str(error), error_type=type(error).__name__)
        match_rows(rows, case["budget"], case["eos"], manifest["limits"]["hard_peak_allocated_limit_mib"] << 20)
        invalid += sum(not row["valid"] for row in rows.values())
        checkpoint(path, dict(manifest=fingerprint, case=case, repeat=repeat, order=order, rows=rows))
        completed.append(identifier)
    expected = [block_id(case, repeat) for case, repeat in planned]
    missing = sorted(set(expected) - set(completed))
    save_json(raw / "ledger.json", dict(manifest=fingerprint, expected=expected, completed=completed,
                                       missing=missing, invalid_arm_records=invalid,
                                       invocation_seconds=perf_counter() - starting))
    print(f"{len(completed)}/{len(expected)} blocks recorded; {invalid} invalid arm records", flush=True)
    return bool(missing or invalid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--cpu-smoke", action="store_true")
    parser.add_argument("--runtime-minutes", type=float)
    args = parser.parse_args()
    if args.runtime_minutes is not None and args.runtime_minutes <= 0:
        parser.error("runtime minutes must be positive")
    raise SystemExit(run(args.directory, args.manifest_sha256,
                         cpu=args.cpu_smoke, runtime_minutes=args.runtime_minutes))
