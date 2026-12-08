"""Analyze correctness-gated paired runs with a source-cluster bootstrap."""
import argparse
from collections import Counter, defaultdict
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import StatisticsError, correlation, geometric_mean, mean, median

from benchmarks.phase7_design import digest, write_new


def interval(clusters, *, seed=702, draws=5000):
    """Percentile interval for the paired-run median, resampling whole source groups."""
    groups = [clusters[key] for key in sorted(clusters) if clusters[key]]
    if len(groups) < 2:
        return None
    if draws < 2:
        raise ValueError("bootstrap requires at least two draws")
    rng = Random(seed)
    estimates = sorted(median(value for group in rng.choices(groups, k=len(groups)) for value in group)
                       for _ in range(draws))

    def quantile(p):
        index = (draws - 1) * p
        lower = int(index)
        fraction = index - lower
        return estimates[lower] * (1 - fraction) + estimates[min(lower + 1, draws - 1)] * fraction

    return [quantile(.025), quantile(.975)]


def clustered(rows, key, settings):
    groups = defaultdict(list)
    for row in rows:
        groups[row["source"]].append(row[key])
    return interval(groups, seed=settings["bootstrap_seed"], draws=settings["resamples"])


def paired_rows(raw_directory, manifest, manifest_hash):
    expected = {}
    for case in manifest["cases"]:
        if case["split"] != "test":
            continue
        repeats = range(1) if case["eos"] else range(manifest["repetitions"])
        expected.update({f"{case['id']}--{repeat:02}": case for repeat in repeats})
    rows, missing = [], []
    for identifier, case in expected.items():
        path = raw_directory / f"{identifier}.json"
        if not path.exists():
            missing.append(identifier)
            continue
        block = json.loads(path.read_bytes())
        if (block["manifest"] != manifest_hash or block["case"] != case or
                identifier != f"{case['id']}--{block['repeat']:02}" or
                set(block["rows"]) != set(case["arms"])):
            raise ValueError(f"misaligned paired block: {identifier}")
        baseline = block["rows"]["B0"]
        if baseline.get("valid") and not isfinite(baseline["seconds"]):
            raise ValueError(f"nonfinite baseline: {identifier}")
        for arm, value in block["rows"].items():
            row = dict(value, block=identifier, case=case["id"], source=case["source"], arm=arm,
                       context=case["context"], budget=case["budget"], condition=case["condition"], eos=case["eos"])
            if row["valid"]:
                if (not baseline.get("valid") or not isfinite(row["seconds"]) or row["seconds"] <= 0 or
                        row["output"] != baseline["output"] or row["speedup"] != baseline["seconds"] / row["seconds"]):
                    raise ValueError(f"invalid correctness gate: {identifier}/{arm}")
                row["delta"] = row["seconds"] - baseline["seconds"]
            rows.append(row)
    return rows, missing


def summary_for(rows, manifest):
    valid = [row for row in rows if row["valid"]]
    result = dict(total=len(rows), pairs=len(valid), invalid=len(rows) - len(valid),
                  sources=len({row["source"] for row in valid}),
                  failure_rate=(len(rows) - len(valid)) / len(rows) if rows else None)
    if valid:
        speeds = [row["speedup"] for row in valid]
        interval95 = clustered(valid, "speedup", manifest)
        result.update(median=median(speeds), arithmetic=mean(speeds), geometric=geometric_mean(speeds),
                      interval=interval95, includes_one=interval95[0] <= 1 <= interval95[1] if interval95 else None,
                      delta_ms=1000 * median(row["delta"] for row in valid),
                      latency_ms=1000 * median(row["seconds"] for row in valid),
                      tps=median(row["tokens"] / row["seconds"] for row in valid),
                      ttft_ms=1000 * median(row["ttft"] for row in valid if row["ttft"] is not None),
                      peak_allocated_mib=max(row["memory"]["peak_allocated_bytes"] for row in valid) / 2**20,
                      peak_reserved_mib=max(row["memory"]["peak_reserved_bytes"] for row in valid) / 2**20,
                      peak_host_mib=max(row["memory"].get("process_peak_rss_bytes") or
                                        row["memory"]["process_rss_bytes"] for row in valid) / 2**20)
    return result


def oracle_rows(rows):
    blocks = defaultdict(dict)
    for row in rows:
        if row["valid"]:
            blocks[row["block"]][row["arm"]] = row
    values = []
    for block, arms in blocks.items():
        if not {"B0", "B7", "B10", "B11"} <= arms.keys():
            continue
        oracle = min(("B0", "B7"), key=lambda arm: (arms[arm]["seconds"], arm))
        oracle_time = arms[oracle]["seconds"]
        selection = arms["B10"]["selection"]
        cached_rounds = selection.get("cached-0", 0)
        retrieval_rounds = sum(count for arm, count in selection.items() if arm.startswith("retrieval-"))
        neural_rounds = sum(count for arm, count in selection.items() if arm.startswith("neural-"))
        dominant = max(((cached_rounds, "B0"), (retrieval_rounds, "B7"), (neural_rounds, "neural")),
                       key=lambda item: (item[0], item[1] == "B0"))[1]
        values.append(dict(
            block=block, source=arms["B0"]["source"], fastest=oracle, dominant=dominant, oracle=oracle_time,
            **{name: arms[name]["seconds"] for name in ("B0", "B7", "B10", "B11")},
            **{f"{name}-regret": arms[name]["seconds"] / oracle_time - 1 for name in ("B0", "B7", "B10", "B11")},
            missed_retrieval=oracle == "B7" and retrieval_rounds == 0,
            switched_without_gain=arms["B10"]["switches"] > 0 and arms["B10"]["seconds"] >= arms["B0"]["seconds"],
        ))
    return values


def calibration_errors(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["arm"] not in ("B10", "B11", "B12") or not row["valid"]:
            continue
        for prediction in row["predictions"]:
            relative = (prediction["predicted"] - prediction["actual"]) / prediction["actual"]
            signed = 1000 * (prediction["predicted"] - prediction["actual"])
            for key in ("all", row["arm"], "strategy:" + prediction["arm"][0], f"context:{row['context']}",
                        f"budget:{row['budget']}", f"switched:{prediction['switched']}"):
                groups[key].append((signed, relative))
    return {
        key: dict(count=len(data), median_absolute_ms=median(abs(pair[0]) for pair in data),
                  signed_bias_ms=mean(pair[0] for pair in data), median_absolute_relative=median(abs(x[1]) for x in data))
        for key, data in sorted(groups.items())
    }


def correlate(rows, key):
    if len(rows) < 2:
        return None
    try:
        return correlation([key(row) for row in rows], [row["speedup"] for row in rows], method="ranked")
    except StatisticsError:
        return None


def summarize(directory):
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    fingerprint = digest(manifest_path.read_bytes())
    rows, missing = paired_rows(directory / "raw", manifest, fingerprint)
    fixed_length = [row for row in rows if not row["eos"]]
    by_arm = {
        arm: summary_for([row for row in fixed_length if row["arm"] == arm], manifest)
        for arm in manifest["methods"]
    }
    oracle = oracle_rows(fixed_length)
    primary = [row for row in fixed_length if row["arm"] == "B10" and row["valid"]]
    observed = [row for row in fixed_length if row["arm"] == "B7" and row["valid"]]
    valid_retrieval = [row for row in observed if row["retrieval_rounds"]]
    match = defaultdict(dict)
    for row in fixed_length:
        if row["valid"]:
            match[row["block"]][row["arm"]] = row
    ablations = {}
    for arm in ("B11", "B12"):
        comparisons = [dict(source=block["B10"]["source"],
                            ratio=block["B10"]["seconds"] / block[arm]["seconds"])
                       for block in match.values() if {"B10", arm} <= block.keys()]
        ablations[arm] = dict(pairs=len(comparisons),
                              median=median(row["ratio"] for row in comparisons) if comparisons else None,
                              interval=clustered(comparisons, "ratio", manifest))
    result = dict(
        manifest=fingerprint, completed_blocks=len({row["block"] for row in rows}), missing_blocks=missing,
        fixed_length_trials=len(fixed_length), valid_trials=sum(row["valid"] for row in fixed_length),
        eos_trials=sum(row["eos"] for row in rows), eos_valid=sum(row["eos"] and row["valid"] for row in rows),
        methods=by_arm, prediction=calibration_errors(fixed_length), ablations=ablations,
        eos_stops=dict(Counter(row.get("termination", "failure") for row in rows if row["eos"])),
        cases={case["id"]: {arm: summary_for([r for r in fixed_length if r["case"] == case["id"]
                                             and r["arm"] == arm], manifest) for arm in case["arms"]}
               for case in manifest["cases"] if case["split"] == "test" and not case["eos"]},
        failures=[dict(block=row["block"], arm=row["arm"], parity=row["parity"],
                       mismatch=row["first_mismatch"], error=row.get("error"))
                  for row in rows if not row["valid"]],
        oracle=dict(pairs=len(oracle),
                    median_oracle_ms=1000 * median(x["oracle"] for x in oracle) if oracle else None,
                    median_adaptive_ms=1000 * median(x["B10"] for x in oracle) if oracle else None,
                    median_cached_ms=1000 * median(x["B0"] for x in oracle) if oracle else None,
                    regrets={arm: dict(median=median(r[f"{arm}-regret"] for r in oracle),
                                       interval=clustered(oracle, f"{arm}-regret", manifest))
                             for arm in ("B0", "B7", "B10", "B11")} if oracle else {},
                    dominant_matches=sum(row["fastest"] == row["dominant"] for row in oracle),
                    adaptive_at_or_below_oracle=sum(row["B10"] <= row["oracle"] for row in oracle),
                    slower_than_cached=sum(row["B10"] > row["B0"] for row in oracle),
                    missed_retrieval=sum(row["missed_retrieval"] for row in oracle),
                    switched_without_gain=sum(row["switched_without_gain"] for row in oracle)),
        controller=dict(selection=dict(sum((Counter(row["selection"]) for row in primary), Counter())),
                        switches=sum(row["switches"] for row in primary), fallbacks=sum(row["fallbacks"] for row in primary),
                        median_overhead_ms=1000 * median(row["controller_seconds"] for row in primary)
                        if primary else None, median_transition_ms=1000 * median(row["transition_seconds"] for row in primary)
                        if primary else None),
        correlations=dict(
            hit_rate=correlate(valid_retrieval, lambda r: r["hits"] / r["retrieval_rounds"]),
            accepted_per_round=correlate(valid_retrieval, lambda r: r["accepted"] / r["retrieval_rounds"]),
            verification_time=correlate(valid_retrieval, lambda r: r["verify_seconds"]),
        ),
        retrieval_conditions={condition: summary_for([r for r in observed if r["condition"] == condition], manifest)
                              for condition in ("external", "high", "low")},
    )
    return result, rows, oracle


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result, _, _ = summarize(args.directory)
    write_new(args.output, result)
