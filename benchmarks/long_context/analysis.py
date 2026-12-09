"""Summarize frozen paired cells without treating repetitions as documents."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

from benchmarks.long_context.config import METHODS, SCHEMA, digest, write_new
from benchmarks.phase7_analysis import interval


def summarize(directory):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    identity = manifest.pop("experiment_id")
    if manifest["schema"] != SCHEMA or digest(manifest) != identity:
        raise ValueError("manifest integrity check failed")
    statuses = Counter()
    groups = defaultdict(list)
    validated = 0
    for case in manifest["cases"]:
        length, budget = case["requested_input"], case["budget"]
        for repetition in range(manifest["repetitions"]):
            cell = f"{length}-{budget}-{repetition}"
            path = directory / f"{cell}.json"
            if not path.is_file():
                statuses["incomplete" if path.with_suffix(".started").exists() else "missing"] += 1
                continue
            run = json.loads(path.read_bytes())
            if run["experiment_id"] != identity or run["cell"] != cell or run["case"] != case:
                raise ValueError(f"result is not bound to the manifest: {cell}")
            if case["token_sha"] and digest(run["prompt_ids"]) != case["token_sha"]:
                raise ValueError(f"prompt integrity check failed: {cell}")
            statuses[run["status"]] += 1
            if run["status"] != "measured":
                continue
            if run["methods"]["canonical_adaptive"]["parity"]["exact"]:
                validated = max(validated, length + budget)
            for name in METHODS:
                row = run["methods"][name]
                if row["parity"]["exact"]:
                    row["paired_speedup"] = run["methods"]["cached"]["duration"] / row["duration"]
                groups[(length, budget, name)].append(row)
    summaries = []
    for (length, budget, method), rows in sorted(groups.items()):
        differences = [d for row in rows for p in row.get("diagnostics", {}).get("rows", ())
                       for layer in p["per_layer"] for d in layer.values()]
        margins = [p["candidate_margin"] for row in rows for p in row.get("diagnostics", {}).get("rows", ())]
        ratios = defaultdict(list)
        for row in rows:
            for domain, value in row.get("cache_to_weight", {}).items():
                if value is not None:
                    ratios[domain].append(value)
        mismatch = [row["parity"]["first_mismatch"] for row in rows if not row["parity"]["exact"]]
        cuda_peak = [row["memory_after"]["peak_allocated_bytes"] for row in rows
                     if "peak_allocated_bytes" in row["memory_after"]]
        summaries.append(dict(input=length, budget=budget, method=method, runs=len(rows),
                              parity_rate=1-len(mismatch)/len(rows), mismatches=mismatch,
                              eligible_paired_speedups=[row["paired_speedup"] for row in rows
                                                       if "paired_speedup" in row],
                              sampled_first_differences=[row.get("diagnostics", {}).get("first_sampled_difference")
                                                         for row in rows],
                              max_sampled_kv_delta=max((d["max_abs"] for d in differences), default=None),
                              median_logit_margin=median(margins) if margins else None,
                              median_cache_to_weight={k:median(v) for k,v in ratios.items()},
                              peak_cuda_bytes=max(cuda_peak, default=None),
                              peak_host_bytes=max(row["memory_after"]["process_peak_rss_bytes"]
                                                  or row["memory_after"]["process_rss_bytes"] for row in rows),
                              median_latency=median(row["duration"] for row in rows),
                              median_throughput=median(row["tokens_per_second"] for row in rows)))
    comparison = {key: manifest.get(key) for key in ("model", "runtime", "checkpoint_sha", "schedule",
                                                       "index_sha", "lookahead", "diagnostics", "reserve_mib")}
    comparison["condition"] = manifest["provenance"].get("kind")
    return dict(experiment_id=identity, comparison_sha=digest(comparison),
                source_cluster=manifest["provenance"]["source"], status_counts=dict(statuses), groups=summaries,
                validated_canonical_context=validated or None,
                source_clusters=1, intervals=None, interval_reason="one independently pinned source per manifest")


def pooled(directories):
    summaries = [summarize(directory) for directory in directories]
    if (len({row["comparison_sha"] for row in summaries}) != 1
            or len({row["experiment_id"] for row in summaries}) != len(summaries)):
        raise ValueError("pooling requires distinct runs with matched configuration and source condition")
    groups = defaultdict(lambda: defaultdict(list))
    for summary in summaries:
        for row in summary["groups"]:
            key = (row["input"], row["budget"], row["method"])
            groups[key][summary["source_cluster"]].extend(row["eligible_paired_speedups"])
    return dict(runs=summaries, bootstrap_seed=702, bootstrap_draws=5000,
                paired_speedup=[dict(input=length, budget=budget, method=method,
                                     source_clusters=sum(bool(v) for v in clusters.values()),
                                     interval_95=interval(clusters))
                                 for (length, budget, method), clusters in sorted(groups.items())])


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(args.directory[0]) if len(args.directory) == 1 else pooled(args.directory)
    write_new(args.output, summary)


if __name__ == "__main__":
    cli()
