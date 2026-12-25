"""Export guarded study evidence without generated token IDs."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from benchmarks.phase10_3_divergence_export import sanitized


ARM_FIELDS = ("status", "gate", "duration", "ttft", "decode", "prefill", "forward_count", "processed",
              "verification", "cache_management", "controller", "memory_before", "memory_after",
              "logical_cache_bytes", "cursor", "parity")


def plot(metrics):
    names = {"cached": "Cached", "canonical_adaptive": "Canonical adaptive",
             "experimental_mixed_width": "Mixed-width experimental"}
    peak = max(row["duration_median"] for row in metrics.values())
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="700" height="205" viewBox="0 0 700 205">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="sans-serif" font-size="14" fill="#172b40">',
             '<text x="16" y="25" font-size="17">Median latency and exact greedy parity at 256 inputs</text>']
    for index, (name, row) in enumerate(metrics.items()):
        y = 53 + 38 * index
        d = row["duration_median"]
        length = d / peak * 300
        lines.extend((f'<text x="16" y="{y+15}">{names[name]}</text>',
                      f'<rect x="210" y="{y}" width="{length:.1f}" height="20" fill="#206987"/>',
                      f'<text x="{218+length:.1f}" y="{y+15}">{d:.2f}s, {row["parity"]}/{row["parity_comparisons"]} exact</text>'))
    lines.append('<text x="16" y="182">32-token budget. Incorrect runs remain in the latency median.</text>')
    return "\n".join([*lines, "</g>", "</svg>"]) + "\n"


def export(raw, destination, archive):
    files, groups, ratios = {}, {}, {}
    timing_status = Counter()
    for path in sorted(raw.glob("*.json")):
        result = json.loads(path.read_bytes())
        if path.stem.startswith("replay-") and result["status"] == "measured":
            length = path.stem.split("-")[-1]
            original = json.loads((archive / f"{length}-16-4.json").read_bytes())
            result["first_aligned_logit_difference"] = {
                method: next((row["position"] for row in arm["margins"] if row["error"]["max_abs"]), None)
                for method, arm in result["methods"].items()
            }
            result["exact_archived_outputs"] = {
                method: arm["output"] == original["methods"][method]["output"]
                for method, arm in result["methods"].items()
            }
        if path.stem.startswith("timing-"):
            arms = result["arms"]
            for name, arm in arms.items():
                timing_status[f"{name}/{arm['status']}"] += 1
                if arm["status"] == "measured":
                    groups.setdefault(name, []).append(arm)
                    if "duration" in arms["cached"]:
                        ratios.setdefault(name, []).append(arms["cached"]["duration"] / arm["duration"])
            result["arms"] = {
                name: {key: arm[key] for key in (*ARM_FIELDS, "output") if key in arm}
                | {"widths": [step["input_positions"] for step in arm.get("forwards", [])]}
                for name, arm in arms.items()
            }
        elif path.stem == "warmup":
            result = {name: {"status": arm["status"], "gate": arm["gate"]} for name, arm in result.items()}
        files[path.name] = sanitized(result)
    metrics = {}
    for name, rows in groups.items():
        paired = ratios.get(name, [])
        durations = [row["duration"] for row in rows]
        metrics[name] = dict(n=len(rows), parity=sum(row.get("parity", {}).get("exact", False) for row in rows),
                             parity_comparisons=sum("parity" in row for row in rows),
                             duration_median=median(durations), duration_range=[min(durations), max(durations)],
                             ttft_median=median(row["ttft"] for row in rows),
                             decode_tokens_per_second_median=median(31 / row["decode"] for row in rows),
                             forwards_median=median(row["forward_count"] for row in rows),
                             verification_median=(median(row["verification"] for row in rows
                                                         if row["verification"] is not None)
                                                  if any(row["verification"] is not None for row in rows) else None),
                             peak_allocated=max(row["memory_after"]["peak_allocated_bytes"] for row in rows),
                             peak_reserved=max(row["memory_after"]["peak_reserved_bytes"] for row in rows),
                             peak_rss=max(row["memory_after"]["process_peak_rss_bytes"] for row in rows),
                             minimum_endpoint_free_vram=min(row[snapshot]["free_vram_bytes"] for row in rows
                                                            for snapshot in ("memory_before", "memory_after")),
                             logical_cache_max=max(row["logical_cache_bytes"] for row in rows),
                             paired_speedup=median(paired) if paired else None,
                             paired_speedup_range=[min(paired), max(paired)] if paired else None)
    if not (raw / "admission.json").exists():
        raise ValueError("missing study admission record")
    files["summary.json"] = dict(admission=files["admission.json"]["admission"],
                                 timing_status=dict(timing_status), methods=metrics)
    for name, obj in files.items():
        (destination / name).write_text(json.dumps(obj, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    figures = []
    if metrics:
        filename = "latency-parity.svg"
        (destination / filename).write_text(plot(metrics), encoding="utf-8")
        figures.append(filename)
    digests = {name: sha256((destination / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
               for name in sorted((*files, *figures, "manifest.json", "architectures.json"))}
    (destination / "sha256.json").write_text(json.dumps(digests, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    export(args.raw, args.destination, args.archive)
