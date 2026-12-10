"""Export sanitized results and reproducible Phase 10.2 plots."""
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

CACHED = "cached"
CANON = "canonical_adaptive"
MIXED = "experimental_mixed_width"
MIB = 1 << 20


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def maximum(values):
    return max((x for x in values if x is not None), default=None)


def metrics(method, row, base):
    trace = row.get("diagnostics", {})
    positions = trace.get("rows", [])
    layers = [x for pos in positions for pair in pos["per_layer"] for x in pair.values()]
    logits = [p["logits"] for p in positions if p.get("logits") is not None]
    observed = [d["observation"] for d in row["strategy"]]
    proposed = sum(n["proposed"] for n in observed)
    accepted = sum(n["accepted"] for n in observed)
    memory = row["memory_after"]
    storage = row.get("cache_storage", {}).get("devices")
    first = row["parity"]["first_mismatch"]
    # Predictor indexes are one position to the left of the emitted token.
    mismatch_position = row["parity"]["absolute_position"]
    margin = next((p["reference_margin"] for p in positions if p["position"] == mismatch_position-1), None) if first is not None else None
    return dict(method=method, token_parity=row["parity"]["exact"], matching_prefix=row["parity"]["matching_prefix"],
                first_token_mismatch=first, absolute_output_position=mismatch_position,
                distinct_output_ids=len(set(row["output"])),
                constant_tail_after_16=len(set(row["output"][16:])) == 1,
                first_kv_difference=trace.get("first_sampled_kv_difference"),
                first_logit_difference=trace.get("first_full_logit_difference"),
                max_kv_abs=maximum(x["max_abs"] for x in layers),
                max_kv_relative=maximum(x.get("relative_linf") for x in layers),
                max_logit_abs=maximum(x["max_abs"] for x in logits),
                max_logit_relative=maximum(x.get("relative_linf") for x in logits),
                aligned_predictors=len(positions), excluded_predictors=trace.get("history_mismatches_excluded"),
                min_reference_margin=min((p["reference_margin"] for p in positions), default=None),
                first_mismatch_reference_margin=margin, max_width=max((x["input_positions"] for x in row["forwards"][1:]), default=0),
                wide_forwards=sum(x["input_positions"] > 1 for x in row["forwards"][1:]),
                proposed=proposed, accepted=accepted, acceptance_rate=accepted/proposed if proposed else None,
                fallbacks=sum(d["fallback"] is not None for d in row["strategy"]),
                rollback_events=len(trace["rollback"]) if "rollback" in trace else None,
                cropped_positions=sum(d["cropped"] for d in trace["rollback"]) if "rollback" in trace else None,
                logical_kv_bytes=row["logical_cache_bytes"], theoretical_kv_bytes=row["theoretical_final_bytes"],
                backing_bytes=sum(x["storage"] for x in storage.values()) if storage else None,
                max_cache_to_weight=maximum(row.get("cache_to_weight", {}).values()),
                peak_allocated=memory.get("peak_allocated_bytes"), peak_reserved=memory.get("peak_reserved_bytes"),
                host_working_set=memory["process_rss_bytes"], host_peak=memory["process_peak_rss_bytes"],
                ttft=row["ttft"], tokens_per_second=row["tokens_per_second"], seconds=row["duration"],
                paired_speedup=base["duration"]/row["duration"] if row["parity"]["exact"] else None)


def read_results(run):
    frozen = json.loads((run / "manifest.json").read_bytes())
    manifest = dict(frozen)
    run_id = manifest.pop("experiment_id")
    if run.name != run_id or sha256(canonical(manifest)).hexdigest() != run_id:
        raise ValueError("manifest integrity check failed")
    rows, cells = [], []
    for index, case in enumerate(manifest["grid"]):
        cell = f"{case['input']}-{case['budget']}-{index}"
        file = run / f"{cell}.json"
        keys = {k:case[k] for k in ("source", "input", "budget", "repetition")}
        if not file.exists():
            status = "incomplete" if file.with_suffix(".started").exists() else "missing"
            cells.append(dict(**keys, status=status))
            continue
        raw = file.read_bytes()
        record = json.loads(raw)
        if (record["experiment_id"] != run_id or record["case"] != case or record["cell"] != cell
                or record["prompt_sha256"] != manifest["sources"][case["source"]]["nested"][str(case["input"])]):
            raise ValueError(f"result differs from its frozen case: {cell}")
        entry = dict(**keys, status=record["status"], admission=record["admission"],
                     raw_sha256=sha256(raw).hexdigest(), failure=record.get("error"),
                     mixed_width_observed=record.get("mixed_width_observed"))
        cells.append(entry)
        recovery = run / f"{case['input']}-{case['budget']}-{1000+index}.json"
        attempt = "initial"
        if entry["status"] == "rejected" and recovery.is_file():
            raw_recovery = recovery.read_bytes()
            recovered = json.loads(raw_recovery)
            for key in ("experiment_id","cell","case","prompt_sha256"):
                if recovered[key] != record[key]:
                    raise ValueError(f"fresh-process result differs from the original cell: {cell}")
            entry["recovery"] = dict(status=recovered["status"], admission=recovered["admission"],
                                     mixed_width_observed=recovered.get("mixed_width_observed"),
                                     failure=recovered.get("error"), failed_method=recovered.get("failed_method"),
                                     partial_arms={name: row["memory_after"] for name, row in
                                                   recovered.get("methods", {}).items()}
                                     if recovered["status"] == "failed" else {},
                                     raw_sha256=sha256(raw_recovery).hexdigest())
            record = recovered
            attempt = "fresh_process"
        methods = record.get("methods", {})
        if "parity" not in methods.get(CACHED, {}):
            continue
        rows.extend(dict(**keys, status=record["status"], attempt=attempt, **metrics(method, row, methods[CACHED]))
                    for method, row in methods.items() if "parity" in row)
    return frozen, cells, rows


def summarize(cells, rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["input"], row["method"]].append(row)
    output = []
    for (length, method), records in sorted(grouped.items()):
        accepted = sum(r["accepted"] for r in records)
        proposed = sum(r["proposed"] for r in records)
        parity = sum(r["token_parity"] for r in records)
        output.append(dict(input=length, method=method, executions=len(records), parity=parity,
                           sources=len({r["source"] for r in records}),
                           diagnostics=sum(r["aligned_predictors"] > 0 for r in records),
                           wide_runs=sum(r["wide_forwards"] > 0 for r in records),
                           max_kv_abs=maximum(r["max_kv_abs"] for r in records),
                           max_logit_abs=maximum(r["max_logit_abs"] for r in records),
                           peak_allocated=maximum(r["peak_allocated"] for r in records),
                           peak_reserved=maximum(r["peak_reserved"] for r in records),
                           max_backing_bytes=maximum(r["backing_bytes"] for r in records),
                           median_tokens_per_second=median(r["tokens_per_second"] for r in records),
                           median_ttft=median(r["ttft"] for r in records),
                           acceptance=accepted/proposed if proposed else None))
    return dict(initial_status_counts=dict(Counter(c["status"] for c in cells)),
                status_counts=dict(Counter(c.get("recovery", c)["status"] for c in cells)), groups=output)


def plots(summary, rows, cells, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "axes.spines.top":False,
                         "axes.spines.right":False, "svg.hashsalt":"specforge-10.2"})
    fig, panels = plt.subplots(4, 2, figsize=(11, 13), layout="constrained")
    fig.suptitle("SpecForge 10.2   |   SmolLM2-360M · RTX 2050 · FP16 SDPA",
                 fontsize=16, fontweight="bold", x=.03, ha="left")
    keys = ("cached", "canonical_adaptive", "experimental_mixed_width")
    statuses = defaultdict(set)
    for cell in cells:
        statuses[cell["input"]].add(cell.get("recovery", cell)["status"])
    rejected = {n for n, values in statuses.items() if values == {"rejected"}}
    no_pairs = {n for n, values in statuses.items() if values == {"rejected", "failed"}}
    styles = dict(zip(keys, [("Cached","#475569","o"), ("Canonical","#007c76","s"), ("Mixed-width","#ac5421","D")]))
    for axis, (title, label, value) in zip(panels.flat, [
        ("A  Exact token parity","Share of executions",lambda r:r["parity"]/r["executions"]),
        ("B  Sampled KV difference","Maximum absolute difference",lambda r:r["max_kv_abs"]),
        ("C  Aligned full-logit difference","Maximum absolute difference",lambda r:r["max_logit_abs"]),
        ("D  Peak CUDA allocation","MiB",lambda r:r["peak_allocated"]/MIB if r["peak_allocated"] is not None else None),
        ("E  Measured KV backing storage","MiB",lambda r:r["max_backing_bytes"]/MIB if r["max_backing_bytes"] is not None else None),
        ("F  Median throughput","Tokens/s",lambda r:r["median_tokens_per_second"]),
        ("G  Logit margin and token divergence","Token divergence",None),
        ("H  Wide decode coverage","Share of executions",lambda r:r["wide_runs"]/r["executions"]),
    ]):
        axis.set_title(title, loc="left", fontweight="bold", pad=8)
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=.24)
        if value is None:
            axis.set_xlabel("Cached top-two logit margin")
            for method in (CANON,MIXED):
                matching = [r for r in rows if r["method"] == method and
                            (r["first_mismatch_reference_margin"] if not r["token_parity"]
                             else r["min_reference_margin"]) is not None]
                tag, color, marker = styles[method]
                axis.scatter([r["min_reference_margin"] if r["token_parity"] else r["first_mismatch_reference_margin"]
                              for r in matching], [not r["token_parity"] for r in matching],
                             label=tag, c=color, marker=marker, alpha=.55)
            axis.set_yticks([0,1],["Parity","Divergence"])
            continue
        axis.set_xlabel("Input tokens")
        ticks = (2048,4096,8064)
        axis.set_xticks(ticks,[f"{n:,}\nAdmission rejected" if n in rejected else
                               f"{n:,}\nNo complete pairs" if n in no_pairs else f"{n:,}" for n in ticks])
        x_by_method = dict(zip(keys,(-100,0,100)))
        for method, (tag,color,marker) in styles.items():
            members = [(r["input"],value(r)) for r in summary if r["method"] == method and value(r) is not None]
            if members:
                axis.plot([x+x_by_method[method] for x,y in members], [y for x,y in members],
                          label=tag,color=color,marker=marker,linewidth=1.5,markersize=5)
        if title.startswith("D"):
            for n in sorted(no_pairs):
                partial = [arm["peak_allocated_bytes"] / MIB for cell in cells if cell["input"] == n
                           for arm in cell.get("recovery", {}).get("partial_arms", {}).values()]
                if partial:
                    axis.scatter([n], [max(partial)], marker="^", c="#a21caf",
                                 label="Partial pair · cached arm", zorder=5)
            if no_pairs:
                axis.legend(frameon=False, fontsize=8)
        if title.startswith("E"):
            lengths = sorted({r["input"] for r in summary if r["max_backing_bytes"] is not None})
            axis.plot(lengths, [(n+127)*40960/MIB for n in lengths], linestyle="--", marker="_", markersize=14, color="#252a30",
                      label="Theoretical logical payload")
            axis.legend(frameon=False, fontsize=8)
        if title.startswith(("A","H")):
            axis.set_ylim(-.05,1.08)
            axis.yaxis.set_major_formatter(PercentFormatter(1))
        if title.startswith("A"):
            axis.legend(frameon=False, fontsize=8)
        if title.startswith(("D","E","F")):
            axis.set_ylim(0, axis.get_ylim()[1] * 1.10)
        axis.set_xlim(1700, 8550)
    path = output / "controlled-parity.svg"
    fig.savefig(path, metadata={"Date":None})
    svg = path.read_text(encoding="utf-8")
    path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n", encoding="utf-8")
    plt.close(fig)


def export(run, output):
    manifest, cells, rows = read_results(run)
    summary = summarize(cells, rows)
    output.mkdir(parents=True, exist_ok=True)
    for name, data in (("manifest",manifest),("summary",summary),("cells",cells)):
        (output / f"{name}.json").write_text(json.dumps(data, indent=2, sort_keys=True)+"\n", encoding="utf-8")
    if rows:
        with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        plots(summary["groups"], rows, cells, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    export(args.run,args.output)
