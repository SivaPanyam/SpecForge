"""Freeze and execute the controlled Phase 10.2 grid in length-major order."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import sysconfig
from types import SimpleNamespace

import torch
import transformers

from benchmarks.long_context.config import METHODS, Ledger, digest, hash_file, model_profile, write_new
from benchmarks.long_context.runner import ROOT, TailSchedule, evaluate
from benchmarks.phase3_draft import PINS, load_stage
from specforge.retrieval_index import identity

LENGTHS = (2048, 4096, 8064)
BUDGET = 128
REPEATS = 3
SEED = 1001
REVISION = "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"
MODEL = "HuggingFaceTB/SmolLM2-360M"
DRACULA = "96cd16eacdbfebae8fdda5591f66e0cc8ee76be18e0cd1aca02bc00615782d28"
TECHNICAL = (
    "docs/numerical-correctness.md", "docs/phase7-parity-investigation.md", "docs/phase7-v2-validation.md",
    "docs/verification-math.md", "docs/cache-transactions.md", "docs/architecture.md", "docs/api.md",
    "docs/deployment.md", "docs/rest-decoding.md", "docs/retrieval-index.md", "docs/adaptive-controller.md",
    "docs/phase7-experiment-design.md", "docs/phase7-reproduction.md", "docs/phase8-validation.md",
)


def sources(root=ROOT):
    def document(path):
        # Normalize line endings in authored/code inputs for identical tokenizer text across hosts.
        return path.read_text(encoding="utf-8").encode()

    natural = (root / "data/phase7/345.txt").read_bytes()
    if sha256(natural).hexdigest() != DRACULA:
        raise ValueError("retained Gutenberg edition does not match its pinned hash")
    yield "natural", natural, "Project Gutenberg 345, Dracula, raw UTF-8 edition", "US public domain; Gutenberg terms"
    technical = b"\n\n".join(document(root / name) for name in TECHNICAL)
    yield "technical", technical, "SpecForge independent documentation corpus, ordered by TECHNICAL", "Apache-2.0"
    stdlib = Path(sysconfig.get_path("stdlib"))
    code = document(stdlib / "argparse.py")
    license_sha = hash_file(Path(sys.base_prefix) / "LICENSE.txt")
    yield "code", code, f"CPython {platform.python_version()} Lib/argparse.py; license SHA-256 {license_sha}", "PSF-2.0"
    motif = " red blue red green silver blue red blue red green silver blue"
    yield "repetitive", (motif * 1024).encode(), "SpecForge periodic control v1", "Apache-2.0"
    rng = random.Random(935552)
    unique = b"\n".join(rng.getrandbits(192).to_bytes(24, "big").hex().encode() for _ in range(768))
    yield "low_overlap", unique, "SpecForge deterministic independent hex records v1, seed 935552", "Apache-2.0"


def inputs(target):
    records, fixtures = {}, {}
    fingerprint = identity(target)
    for name, data, provenance, license_name in sources():
        tokens = target.tokenizer.encode(data.decode(), add_special_tokens=False, verbose=False)
        if len(tokens) < max(LENGTHS):
            raise ValueError(f"{name} source supplies only {len(tokens)} tokens")
        exact = tokens[:max(LENGTHS)]
        fixtures[name] = exact
        records[name] = dict(source=provenance, source_sha256=sha256(data).hexdigest(),
                             license=license_name, tokenizer=fingerprint,
                             nested={str(n): digest(exact[:n]) for n in LENGTHS})
    return records, fixtures


def frozen_grid():
    cells = []
    for prompt in LENGTHS:
        for repetition in range(REPEATS):
            for name in ("natural", "technical", "code", "repetitive", "low_overlap"):
                order = list(METHODS)
                random.Random(f"{SEED}:{prompt}:{repetition}:{name}").shuffle(order)
                cells.append(dict(source=name, input=prompt, budget=BUDGET, repetition=repetition, order=order,
                                  diagnostic_rows=BUDGET if repetition == 0 else 0))
    return cells


def freeze_file(path, data):
    if not path.exists():
        write_new(path, data)
    if json.loads(path.read_bytes()) != data:
        raise ValueError(f"frozen inputs differ at {path}")


def setup(output):
    torch.set_num_threads(2)
    device = torch.device("cuda", 0)
    gpu = torch.cuda.get_device_name(device)
    if "RTX 2050" not in gpu or str(torch.__version__) != "2.11.0+cu128" or transformers.__version__ != "5.6.2":
        raise ValueError("runtime differs from the frozen RTX 2050 FP16 protocol")
    model_path = ROOT / "models/tokenizers/SmolLM2-360M"
    size, weight_sha = PINS["target"]
    if hash_file(model_path / "model.safetensors") != weight_sha:
        raise ValueError("pinned model weight SHA-256 mismatch")
    target, loading = load_stage(model_path, REVISION, device, "float16", 256 << 20, size)
    profile = model_profile(target, MODEL)
    if profile["backend"] != "sdpa" or profile["weight_dtype"] != "torch.float16":
        raise ValueError("expected FP16 and SDPA")
    source_metadata, fixtures = inputs(target)
    driver = subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                     text=True).splitlines()[0].strip()
    code_paths = [*Path(__file__).parent.glob("*.py"), *(ROOT / "specforge").glob("*.py"),
                  ROOT / "benchmarks/phase7_diagnose.py", ROOT / "benchmarks/phase3_draft.py"]
    implementation = {p.resolve().relative_to(ROOT).as_posix(): hash_file(p) for p in code_paths
                      if p.name != "report10_2.py"}
    gpu_info = torch.cuda.get_device_properties(device)
    manifest = dict(phase="10.2", model=profile, checkpoint_sha256=weight_sha,
                    hardware=dict(gpu=gpu, device_bytes=gpu_info.total_memory, driver=driver,
                                  cpu=platform.processor(), platform=platform.platform()),
                    runtime=dict(python=platform.python_version(), torch=str(torch.__version__),
                                 transformers=transformers.__version__, cuda=torch.version.cuda, threads=2,
                                 sdpa_flags={
                                     "flash": torch.backends.cuda.flash_sdp_enabled(),
                                     "efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
                                     "math": torch.backends.cuda.math_sdp_enabled(),
                                 }),
                    decoding=dict(greedy=True, eos_enabled=False, seed=SEED, methods=list(METHODS),
                                  proposal="fixed_history_tail", lookahead=4),
                    admission=dict(reserve_mib=256, workspace="dense_fp32_attention_heads_times_prompt_squared"),
                    diagnostics=dict(kv_heads_sampled=[0], channels=8, layers="all", logits="full",
                                     positions="all committed predictors", repeat_policy="first and any mismatch"),
                    sources=source_metadata, grid=frozen_grid(), implementation=implementation)
    ledger = Ledger(output, manifest)
    freeze_file(ledger.directory / "prefixes.json", fixtures)
    return target, loading, profile, ledger, fixtures


def run(output, freeze=False, replay=None):
    target, loading, profile, ledger, fixtures = setup(output)
    print(ledger.directory, flush=True)
    if freeze:
        return
    for index, case in enumerate(frozen_grid()):
        length, repetition, source = case["input"], case["repetition"], case["source"]
        if replay is not None and replay != f"{source}:{length}:{repetition}":
            continue
        cell = f"{length}-{BUDGET}-{index}"
        if replay is not None:
            original = json.loads((ledger.directory / f"{cell}.json").read_bytes())
            attempt = 0
            while (ledger.directory / f"{length}-{BUDGET}-{1000+index+45*attempt}.started").exists():
                attempt += 1
            file = ledger.begin(f"{length}-{BUDGET}-{1000+index+45*attempt}")
        else:
            file = ledger.begin(cell)
        if file is None:
            continue
        options = SimpleNamespace(seed=SEED, reserve_mib=256, lookahead=4,
                                  diagnostic_rows=BUDGET if replay else case["diagnostic_rows"],
                                  sample_elements=8, full_logits=True, diagnose_on_mismatch=True)
        tokens = fixtures[source][:length]
        result = evaluate(target, profile, tokens, BUDGET, options, TailSchedule(), case["order"])
        if replay is not None:
            result["replay_matches_original"] = {
                key: original["methods"][key]["output"] == row.get("output")
                for key, row in result.get("methods", {}).items() if key in original.get("methods", {})
            }
        write_new(file, dict(experiment_id=ledger.id, cell=cell, case=case, prompt_sha256=digest(tokens),
                             model_load=loading, **result))
        print(f"{source} {length} repeat={repetition+1} {result['status']}", flush=True)
        if replay is not None:
            return
    if replay is not None:
        raise ValueError("unknown replay cell")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/phase10-2"))
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--freeze", action="store_true")
    actions.add_argument("--replay", help="source:input:zero-based repetition")
    args = parser.parse_args()
    run(args.output, args.freeze, args.replay)


if __name__ == "__main__":
    main()
