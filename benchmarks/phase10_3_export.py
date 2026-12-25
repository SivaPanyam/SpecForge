"""Publish Qwen feasibility aggregates while retaining raw traces locally."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def redact_arm(arm):
    published = {key: value for key, value in arm.items()
                 if key not in {"output", "pending_token", "trace", "strategy", "forwards"}}
    published["output_sha256"] = sha256(json.dumps(arm["output"], separators=(",", ":")).encode()).hexdigest()
    published["target_forward_widths"] = [row["input_positions"] for row in arm["forwards"]]
    for name in ("parity", "replay_parity"):
        if name in published:
            published[name] = {key: value for key, value in published[name].items()
                               if key not in {"reference_token", "candidate_token"}}
    if "diagnostics" in published:
        published["diagnostics"] = compact_diagnostics(published["diagnostics"])
    return published


def compact_diagnostics(diagnostics):
    rows = []
    for row in diagnostics["rows"]:
        stats = [entry[kind] for entry in row["per_layer"] for kind in ("key", "value")]
        rows.append(dict(
            position=row["position"], reference_margin=row["reference_margin"],
            candidate_margin=row["candidate_margin"], full_logits=row["logits"],
            kv_max_abs=max(stat["max_abs"] for stat in stats),
            kv_relative_linf=max((stat["relative_linf"] for stat in stats
                                 if stat["relative_linf"] is not None), default=None),
            kv_sampled_elements=sum(stat["count"] for stat in stats),
        ))
    return dict(diagnostics, rows=rows)


def export_fresh(run, output, plan):
    observations = []
    results, samples = {}, {}
    for pass_name in plan["passes"]:
        for method in plan["method_order"]:
            path = run / f"{pass_name}-{method}.json"
            if not path.exists():
                observations.append(dict(pass_name=pass_name, method=method, status="unstarted"))
                continue
            record = read(path)
            if record["status"] == "measured":
                result = record.pop("result")
                results[pass_name, method] = result
                if pass_name == "timing":
                    record["result"] = redact_arm(result)
                else:
                    import torch
                    samples[method] = torch.load(path.with_suffix(".pt"), weights_only=True)
                    record["result"] = {
                        key: value for key, value in result.items() if key not in {"output", "forwards"}
                    }
                    record["result"]["target_forward_widths"] = [row["width"] for row in result["forwards"]]
            observations.append(record)

    comparisons = {}
    if len(samples) == len(plan["method_order"]):
        from benchmarks.long_context.diagnostics import aligned, parity
        for method in plan["method_order"]:
            result = results["timing", method]
            reference = results["timing", "cached"]
            replay = results["diagnostics", method]
            comparisons[method] = dict(
                parity=parity(reference["output"], result["output"], plan["input"])["exact"],
                first_mismatch=parity(reference["output"], result["output"], plan["input"])["first_mismatch"],
                max_decode_width=max(row["input_positions"] for row in result["forwards"][1:]),
                replay_parity=parity(result["output"], replay["output"], plan["input"])["exact"],
                diagnostics=compact_diagnostics(aligned(samples["cached"], samples[method])),
            )
    write(output, dict(observations=observations, comparisons=comparisons))


def summarize_trace(source):
    samples = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    stages = [sample for sample in samples if sample["stage"] != "sample"]
    return dict(sample_interval_seconds=0.2, samples=len(samples), stages=stages,
                minimum_available_bytes=min(row["available"] for row in samples),
                peak_private_bytes=max(row["private"] for row in samples),
                peak_rss_bytes=max(row["rss"] for row in samples),
                minimum_cuda_free_bytes=min((row["cuda_free"] for row in samples if "cuda_free" in row), default=None),
                maximum_cuda_allocated_bytes=max((row.get("cuda_allocated", 0) for row in samples)),
                maximum_cuda_reserved_bytes=max((row.get("cuda_reserved", 0) for row in samples)))


def plot_loading(trace, output):
    stages = trace["stages"]
    points = [row for row in stages if row["stage"] in {
        "python_start", "torch_import", "transformers_import", "before_weights",
        "after_weights", "after_generation", "exit",
    }]
    width, height = 760, 256
    mib = 1 << 20
    maximum = max(row["available"] for row in points) / mib
    content = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="13" fill="#172539">',
        '<text x="20" y="23" font-size="17">Available host RAM during the standard CUDA smoke</text>',
    ]
    for index, row in enumerate(points):
        y = 46 + 28 * index
        value = row["available"] / mib
        length = 400 * value / maximum
        label = row["stage"].replace("_", " ")
        content.extend((
            f'<text x="20" y="{y + 13}">{label}</text>',
            f'<rect x="175" y="{y}" width="{length:.1f}" height="16" fill="#23738e"/>',
            f'<text x="{183 + length:.1f}" y="{y + 13}">{value:,.0f} MiB</text>',
        ))
    output.write_text("\n".join([*content, "</g>", "</svg>"]) + "\n", encoding="utf-8")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("loading_evidence", type=Path)
    parser.add_argument("comparison_evidence", type=Path)
    parser.add_argument("--frozen-inputs", type=Path, required=True)
    args = parser.parse_args()
    args.loading_evidence.mkdir(parents=True, exist_ok=True)
    args.comparison_evidence.mkdir(parents=True, exist_ok=True)
    for path in args.run.glob("*-trace.jsonl"):
        trace = summarize_trace(path)
        write(args.loading_evidence / f"{path.stem}.json", trace)
        if path.stem == "cuda-trace":
            plot_loading(trace, args.loading_evidence / "cuda-host-memory.svg")
    for path in args.run.glob("*-smoke.json"):
        probe = read(path)
        if "execution_error" in probe:
            probe["execution_error"] = "See local probe for error details."
        smoke = probe.get("cache_smoke", {})
        if "result" in smoke:
            smoke["result"] = redact_arm(smoke["result"])
        write(args.loading_evidence / path.name, probe)
    fresh_plan = args.comparison_evidence / "fresh-protocol.json"
    if fresh_plan.exists():
        export_fresh(args.run / "fresh", args.comparison_evidence / "fresh-results.json", read(fresh_plan))
    for manifest_path in args.run.glob("*/manifest.json"):
        manifest = read(manifest_path)
        frozen = read(args.frozen_inputs)
        if frozen["tokenizer"] != manifest["tokenizer"]:
            raise ValueError("Frozen tokenizer differs from observed tokenizer")
        for expected, observed in zip(frozen["sources"], manifest["sources"], strict=True):
            if (expected["source"], expected["source_sha256"], expected["prefixes"]) != (
                    observed["source"], observed["sha256"], observed["prefixes"]):
                raise ValueError("Frozen source or tokenized prefixes differ")
        write(args.comparison_evidence / "manifest.json", manifest)
        cells = []
        for length in manifest["lengths"]:
            for index, source in enumerate(manifest["sources"]):
                path = manifest_path.with_name(f"{length}-{manifest['budget']}-{index}.json")
                if path.exists():
                    record = read(path)
                    if "error" in record:
                        record["error"] = "See local cell for error details."
                    record["methods"] = {key: redact_arm(arm) for key, arm in record.get("methods", {}).items()}
                else:
                    status = "incomplete" if path.with_suffix(".started").exists() else "unstarted"
                    record = dict(input=length, source=source["source"], status=status)
                cells.append(record)
        records = ",\n".join(json.dumps(row, sort_keys=True, separators=(",", ":")) for row in cells)
        (args.comparison_evidence / "cells.json").write_text(f"[\n{records}\n]\n", encoding="utf-8")
        summary = []
        for length in manifest["lengths"]:
            group = [cell for cell in cells if cell["input"] == length]
            evaluated = [cell for cell in group if cell["status"] == "evaluated"]
            methods = {}
            for method in manifest["schedule"]:
                rows = [cell["methods"][method] for cell in evaluated]
                if rows:
                    methods[method] = dict(
                        pairs=len(rows), exact=sum(row["parity"]["exact"] for row in rows),
                        max_width=max(max(row["target_forward_widths"][1:]) for row in rows),
                        median_ttft_seconds=median(row["ttft"] for row in rows),
                        median_tokens_per_second=median(row["tokens_per_second"] for row in rows),
                        median_decode_tokens_per_second=median(
                            (manifest["budget"] - 1) / row["decode"] for row in rows),
                        max_logical_kv_bytes=max(row["logical_cache_bytes"] for row in rows),
                        max_cuda_peak_allocated_bytes=max(row["memory_after"]["peak_allocated_bytes"] for row in rows),
                        max_cuda_peak_reserved_bytes=max(row["memory_after"]["peak_reserved_bytes"] for row in rows),
                        max_process_peak_rss_bytes=max(row["memory_after"]["process_peak_rss_bytes"] for row in rows),
                    )
            summary.append(dict(input=length, statuses=dict(Counter(row["status"] for row in group)), methods=methods))
        write(args.comparison_evidence / "summary.json", summary)


if __name__ == "__main__":
    main()
