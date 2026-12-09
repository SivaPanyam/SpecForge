"""Prepare independent parity and timing manifests from the frozen Phase 7 archive."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess

from benchmarks.phase2_profile import ROOT
from benchmarks.phase7_design import digest, validate_manifest, write_new
from specforge.adaptive import GREEDY_POLICY_VERSION

ORIGINAL_SHA = "8cb49c2e3b4e34bf1ed4d2f24122ec3155bcb1d00bd6af8478efc5ff1eb92673"


def engine_identity():
    return {name: digest((ROOT / "specforge" / name).read_text(encoding="utf-8").encode())
            for name in ("adaptive.py", "controller.py", "generation.py", "kv_cache.py", "model.py",
                         "retrieval.py", "sampling.py", "speculative.py")}


def require_parity(parity, manifest):
    ledger = json.loads((parity / "raw/ledger.json").read_bytes())
    fingerprint = digest((parity / "manifest.json").read_bytes())
    expected = {f"{case['id']}--00": case for case in manifest["cases"] if case["split"] == "test"}
    if (ledger["manifest"] != fingerprint or ledger["missing"] or ledger.get("invalid_arm_records") != 0 or
            set(ledger["completed"]) != expected.keys()):
        raise ValueError("the complete parity gate must pass before independent timing")
    for identifier, case in expected.items():
        block = json.loads((parity / "raw" / f"{identifier}.json").read_bytes())
        if (block["manifest"] != fingerprint or block["case"] != case or
                block["repeat"] != 0 or set(block["rows"]) != set(case["arms"]) or
                any(not row["valid"] for row in block["rows"].values())):
            raise ValueError(f"invalid parity block: {identifier}")
    return fingerprint


def prepare(source, output, *, parity=None):
    source_bytes = (source / "manifest.json").read_bytes()
    if digest(source_bytes) != ORIGINAL_SHA:
        raise ValueError("the frozen Phase 7 v1 workload differs")
    manifest = json.loads(source_bytes)
    prompts = json.loads((source / "prompts.json").read_bytes())
    validate_manifest(manifest, prompts)
    manifest["identity"] = dict(
        policy=GREEDY_POLICY_VERSION, source_workload_sha256=ORIGINAL_SHA,
        created_utc=datetime.now(timezone.utc).isoformat(),
        git_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        source_sha256=engine_identity(), attention_backend="sdpa",
        purpose="parity" if parity is None else "independent-performance",
        rationale="Use the same target prefill and sequential token forwards as cached greedy decoding.",
    )
    if parity is None:
        manifest.update(repetitions=1, warmups=0)
    else:
        gate = json.loads((parity / "manifest.json").read_bytes())
        if (gate["identity"]["policy"] != GREEDY_POLICY_VERSION or
                gate["identity"]["purpose"] != "parity" or gate["identity"]["source_sha256"] != engine_identity() or
                gate["identity"]["source_workload_sha256"] != ORIGINAL_SHA or gate["cases"] != manifest["cases"]):
            raise ValueError("gate workload or repaired engine differs")
        manifest["identity"]["parity_manifest_sha256"] = require_parity(parity, manifest)
        for case in manifest["cases"]:
            case["arms"] = [arm for arm in case["arms"] if arm in ("B0", "B10", "B11", "B12")]
        manifest["primary"]["arms"] = ["B10", "B11"]
        manifest["oracle"] = "Not part of the repaired-policy timing comparison"
        manifest["unrun"] = ["Fixed baselines other than cached were rerun in the v2 parity matrix."]
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source / "prompts.json", output / "prompts.json")
    for spec in manifest["indexes"].values():
        indexfile = source / spec["file"]
        if digest(indexfile.read_bytes()) != spec["hash"]:
            raise ValueError(f"original index digest differs: {indexfile.name}")
        shutil.copyfile(indexfile, output / indexfile.name)
    if parity is not None:
        setup = json.loads((parity / "raw/setup.json").read_bytes())
        manifest["identity"]["calibration_hashes"] = setup["calibration_hashes"]
        for name, expected in setup["calibration_hashes"].items():
            snapshot = parity / f"calibration-{name}.json"
            if digest(snapshot.read_bytes()) != expected:
                raise ValueError(f"parity calibration digest differs: {name}")
            shutil.copyfile(snapshot, output / snapshot.name)
    write_new(output / "manifest.json", manifest)
    print(digest((output / "manifest.json").read_bytes()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parity", type=Path, help="completed v2 parity directory for timing preparation")
    args = parser.parse_args()
    prepare(args.source, args.output, parity=args.parity)
