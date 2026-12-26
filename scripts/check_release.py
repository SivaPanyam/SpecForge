"""Check release documentation links and the frozen evidence inventory."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]


def check_hashes(directory, expected, *, allow_missing=False):
    missing = []
    for name, digest in expected.items():
        artifact = directory / name
        if not artifact.is_file() and allow_missing:
            missing.append(name)
            continue
        if sha256(artifact.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Hash mismatch: {artifact}")
    return len(expected) - len(missing), missing


def check_links():
    paths = [*ROOT.glob("*.md"), *ROOT.glob("docs/**/*.md"), *ROOT.glob("research/**/*.md")]
    for source in paths:
        for target in re.findall(r"\]\(([^()\s]+)\)", source.read_text(encoding="utf-8")):
            target = unquote(target.split("#", 1)[0])
            if target and ":" not in target and not (source.parent / target).exists():
                raise ValueError(f"Broken link in {source.relative_to(ROOT)}: {target}")
    return len(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="Also inventory local Phase 7 and 7.1 evidence")
    args = parser.parse_args()
    for phase in ("phase7", "phase7-v2"):
        directory = ROOT / "experiments" / phase
        inventory = json.loads((directory / "checksums.json").read_text(encoding="utf-8"))
        count, _ = check_hashes(directory, inventory["published"])
        print(f"{phase}: {count} published files verified")
        if args.local:
            raw = ROOT / "results" / "phase7-v1" if phase == "phase7" else ROOT / "results"
            count, missing = check_hashes(raw, inventory["local_run"], allow_missing=True)
            print(f"{phase}: {count} local files verified, {len(missing)} missing")
            for name in missing:
                print(f"  missing: {name}")

    parity = ROOT / "experiments/phase10/cache-dominated-parity-v1"
    hashes = json.loads((parity / "sha256.json").read_bytes())
    for name, expected in hashes.items():
        content = (parity / name).read_bytes().replace(b"\r\n", b"\n")
        if sha256(content).hexdigest() != expected:
            raise ValueError(f"Hash mismatch: {parity / name}")
    print(f"Phase 10.5: {len(hashes)} public artifacts verified")

    with (ROOT / "research/evidence-ledger.csv").open(encoding="utf-8", newline="") as ledger:
        rows = list(csv.DictReader(ledger))
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Evidence ledger requires unique claim IDs")
    for row in rows:
        if any(not value for value in row.values()):
            raise ValueError(f"Empty evidence field in {row['id']}")
        for field in ("manifest", "analysis", "summary"):
            if not (ROOT / row[field]).is_file():
                raise ValueError(f"Missing {field} for {row['id']}: {row[field]}")
    print(f"{len(rows)} evidence rows and {check_links()} Markdown files checked")


if __name__ == "__main__":
    main()
