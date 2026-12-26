"""Summarize the final study without publishing output token IDs."""

from collections import Counter
from hashlib import sha256
from math import log2
import json
from pathlib import Path
from statistics import median
import argparse

from benchmarks.phase10_3_divergence_export import sanitized


def load(path):
    return json.loads(path.read_bytes())


def write(path, record):
    path.write_text(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")


def summarize(rows, ratios, qualified, budget):
    durations = [row["duration"] for row in rows]
    return dict(runs=len(rows), compared=sum("parity" in row for row in rows),
                exact=sum(row.get("parity", {}).get("exact", False) for row in rows),
                first_mismatches=dict(Counter(str(row["parity"]["first_mismatch"]) for row in rows
                                             if "parity" in row and not row["parity"]["exact"])),
                wide=sum(any(width > 1 for width in row["widths"][1:]) for row in rows),
                latency_median=median(durations), latency_range=[min(durations), max(durations)],
                latency_mad=median(abs(d - median(durations)) for d in durations),
                ttft_median=median(row["ttft"] for row in rows),
                decode_tps=median((budget-1)/row["decode"] for row in rows),
                paired=median(ratios) if ratios else None,
                paired_range=[min(ratios), max(ratios)] if ratios else None,
                qualified_paired=median(qualified) if qualified else None, qualified_count=len(qualified),
                forwards=median(row["forward_count"] for row in rows),
                width_one_forwards=median(row["widths"][1:].count(1) for row in rows),
                wide_forwards=median(sum(w > 1 for w in row["widths"][1:]) for row in rows),
                peak_allocated=max(row["memory_after"]["peak_allocated_bytes"] for row in rows),
                peak_reserved=max(row["memory_after"]["peak_reserved_bytes"] for row in rows),
                peak_host_rss=max(row["memory_after"]["process_peak_rss_bytes"] for row in rows),
                minimum_endpoint_free=min(row[name]["free_vram_bytes"] for row in rows
                                          for name in ("memory_before", "memory_after")),
                logical_kv=max(row["logical_cache_bytes"] for row in rows))


def timing_arms(arms):
    kept = {}
    for method, row in arms.items():
        kept[method] = {key: value for key, value in row.items() if key not in {"strategy", "forwards"}}
        mismatch = row.get("parity", {}).get("absolute_position")
        if mismatch is not None and row.get("forwards"):
            predictor = mismatch - 1
            kept[method]["mismatch_predictor"] = predictor
            kept[method]["forwards_covering_mismatch_predictor"] = [
                dict(start=step["cache_resident"]-step["input_positions"],
                     stop=step["cache_resident"], width=step["input_positions"])
                for step in row["forwards"]
                if step["cache_resident"]-step["input_positions"] <= predictor < step["cache_resident"]
            ]
        if row.get("strategy"):
            rounds = [entry["observation"] for entry in row["strategy"]]
            kept[method]["proposals"] = sum(r.get("proposed", 0) for r in rounds)
            kept[method]["accepted"] = sum(r.get("accepted", 0) for r in rounds)
            kept[method]["unaccepted"] = kept[method]["proposals"] - kept[method]["accepted"]
            kept[method]["proposal_seconds"] = sum(r.get("lookup", 0) + r.get("draft", 0) for r in rounds)
    return sanitized(kept)


def parity_figure(summary, output):
    colors = ("#146c94", "#983953")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="680" height="330" viewBox="0 0 680 330">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="14" fill="#172b40">',
        '<text x="18" y="25" font-size="18">Exact cached-reference parity at 128 output tokens</text>',
        '<text x="18" y="53">Context</text>',
        '<text x="150" y="53" fill="#146c94">Canonical adaptive</text>',
        '<text x="355" y="53" fill="#983953">Mixed width</text>',
    ]
    for i, (length, section) in enumerate(summary.items()):
        y = 77 + 55 * i
        svg.append(f'<text x="18" y="{y+16}">{length} inputs</text>')
        for index, key in enumerate(("canonical_adaptive", "experimental_mixed_width")):
            x = 150 + index * 205
            data = section["methods"].get(key)
            if not data or not data["compared"]:
                svg.append(f'<text x="{x}" y="{y+16}" fill="#59656d">No paired measure</text>')
                continue
            width = 140 * data["exact"] / data["compared"]
            color = colors[index]
            svg.extend((f'<rect x="{x}" y="{y}" width="140" height="18" fill="#e8edf0"/>',
                        f'<rect x="{x}" y="{y}" width="{width:.2f}" height="18" fill="{color}"/>',
                        f'<text x="{x+145}" y="{y+15}">{data["exact"]}/{data["compared"]}</text>'))
    svg.append('<text x="18" y="318">Resident Qwen2.5-0.5B CUDA FP16 SDPA. Rejected arms are excluded from parity denominators.</text>')
    output.write_text("\n".join([*svg, "</g>", "</svg>"]) + "\n", encoding="utf-8")


def budget_figure(history, summary, output):
    rows = []
    for budget in (16, 32):
        counts = Counter()
        for cell in history:
            if cell.get("budget") != budget or cell.get("length") != 256:
                continue
            for method, arm in cell.get("arms", {}).items():
                parity = arm if budget == 16 else arm.get("parity")
                if isinstance(parity, dict) and "exact" in parity:
                    counts[method, "n"] += 1
                    counts[method, "exact"] += parity["exact"]
        rows.append((budget, counts))
    counts = Counter()
    for method, values in summary.get("256", {}).get("methods", {}).items():
        counts[method, "n"] = values["compared"]
        counts[method, "exact"] = values["exact"]
    rows.append((128, counts))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="655" height="216" viewBox="0 0 655 216">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" font-size="14" fill="#172b40">',
           '<text x="16" y="24" font-size="17">Qwen parity by output budget at 256 inputs</text>',
           '<text x="150" y="51" fill="#146c94">Canonical adaptive</text>',
           '<text x="370" y="51" fill="#983953">Mixed width</text>']
    for index, (budget, counts) in enumerate(rows):
        y = 67 + 38 * index
        svg.append(f'<text x="16" y="{y+15}">{budget} outputs</text>')
        for column, (key, color) in enumerate((("canonical_adaptive", "#146c94"), ("experimental_mixed_width", "#983953"))):
            total, exact = counts[key,"n"], counts[key,"exact"]
            x = 150 + 220 * column
            if not total:
                svg.append(f'<text x="{x}" y="{y+14}">Unavailable</text>')
                continue
            svg.extend((f'<rect x="{x}" y="{y}" width="128" height="17" fill="#e8edf0"/>',
                        f'<rect x="{x}" y="{y}" width="{128*exact/total:.1f}" height="17" fill="{color}"/>',
                        f'<text x="{x+135}" y="{y+14}">{exact}/{total}</text>'))
    svg.append('<text x="16" y="200">Distinct historical and extended protocols. Counts are not pooled.</text>')
    output.write_text("\n".join([*svg, "</g>", "</svg>"]) + "\n", encoding="utf-8")


def paired_figure(ledger, output):
    groups = {}
    for cell in ledger:
        arms = cell.get("arms", {})
        reference = arms.get("cached", {})
        cached = reference.get("duration") if reference.get("status") == "measured" else None
        if cached is None:
            continue
        for key in ("canonical_adaptive", "experimental_mixed_width"):
            arm = arms.get(key, {})
            if arm.get("status") == "measured" and arm.get("duration"):
                groups.setdefault((cell["length"], key), []).append(
                    (cached / arm["duration"], arm["parity"]["exact"]))
    if not groups:
        return
    radius = max(1.0, max(abs(log2(x)) for group in groups.values() for x, _ in group))
    def horizontal(value):
        return 360 + 255 * log2(value) / radius
    bottom = 95 + 28 * len(groups)
    items = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="653" height="{bottom+36}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="13" fill="#18293a">',
        '<text x="16" y="24" font-size="17">Paired latency ratios by context and verification method</text>',
        f'<path d="M360 48V{bottom-18}" fill="none" stroke="#647586" stroke-dasharray="4 3"/>',
        f'<text x="349" y="{bottom}">1.0×</text>',
    ]
    for index, ((length, method), points) in enumerate(groups.items()):
        y = 67 + 28 * index
        label = "canonical" if method == "canonical_adaptive" else "mixed"
        items.append(f'<text x="16" y="{y+4}">{length} {label}</text>')
        for n, (value, exact) in enumerate(points):
            color = "#177397" if exact else "#ac304e"
            items.append(f'<circle cx="{horizontal(value):.1f}" cy="{y+(n%3-1)*3}" r="3.5" fill="{color}" opacity=".75"/>')
    items.append(f'<text x="16" y="{bottom+24}">Cached divided by arm latency, log scale. Red dots mark unequal output.</text>')
    output.write_text("\n".join([*items, "</g>", "</svg>"]) + "\n", encoding="utf-8")


def memory_figure(summary, output):
    rows = [(int(length), data["methods"]["cached"]["peak_allocated"] / (1 << 20),
             data["methods"]["cached"]["peak_reserved"] / (1 << 20))
            for length, data in summary.items() if "cached" in data["methods"]]
    if not rows:
        return
    ceiling = 512 * (1 + int(max(row[2] for row in rows) / 512))
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="650" height="300" viewBox="0 0 650 300">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" font-size="13" fill="#172b40">',
           '<text x="16" y="25" font-size="17">Observed peak CUDA memory for cached Qwen</text>',
           '<text x="91" y="55" fill="#146c94">Allocated</text><text x="185" y="55" fill="#a45d34">Reserved</text>',
           '<path d="M88 75V240H620" stroke="#425466" fill="none"/>',
           f'<text x="21" y="80">{ceiling} MiB</text><text x="62" y="244">0</text>']
    for i, (length, allocated, reserved) in enumerate(rows):
        x = 112 + 119 * i
        for offset, value, color in ((0, allocated, "#146c94"), (30, reserved, "#a45d34")):
            height = value / ceiling * 165
            svg.append(f'<rect x="{x+offset}" y="{240-height:.2f}" width="22" height="{height:.2f}" fill="{color}"/>')
        svg.append(f'<text x="{x+2}" y="260">{length} inputs</text>')
    svg.append('<text x="16" y="286">128 generated tokens. Max endpoint-reported peak among measured cached arms.</text>')
    output.write_text("\n".join([*svg, "</g>", "</svg>"]) + "\n", encoding="utf-8")


def history_index(root):
    records = []
    phase = root / "qwen25-v2"
    for cell in load(phase / "cells.json"):
        records.append(dict(phase="10.3", cohort="sequential", purpose="original",
                            source=cell["source"], length=cell["input"], budget=16,
                            status=cell["status"], artifact="../qwen25-v2/cells.json",
                            arms={name: row.get("parity") for name, row in cell.get("methods", {}).items()}))
    fresh = load(phase / "fresh-results.json")
    records.append(dict(phase="10.3", cohort="fresh_per_arm", purpose="original",
                        source="natural", length=2048, budget=16, status="complete" if fresh["comparisons"] else "incomplete",
                        artifact="../qwen25-v2/fresh-results.json",
                        arms={name: row["parity"] for name, row in fresh["comparisons"].items()}))
    diagnostics = load(root / "numerical-divergence-v1/summary.json")
    for length in (256, 512, 1024):
        key = f"matrix-auto-{length}"
        row = diagnostics[key]
        records.append(dict(phase="10.3.1", cohort="resident_reproduction", purpose="diagnostic_replay",
                            source="low_overlap", length=length, budget=16, status=row["replay"],
                            artifact=f"../numerical-divergence-v1/{key}.json",
                            canonical_exact=row["canonical_exact"], mixed_first_mismatch=row["mismatch"]))
    for file in sorted((root / "guarded-verification-v1").glob("timing-*.json")):
        timing = load(file)
        _, rep, source = file.stem.split("-", 2)
        records.append(dict(phase="10.3.2", cohort="resident_32", purpose="paired_timing",
                            source=source, length=256, budget=32, repetition=int(rep),
                            artifact=f"../guarded-verification-v1/{file.name}", arms={
                                name: dict(parity=row.get("parity"), seconds=row.get("duration"), status=row["status"])
                                for name, row in timing["arms"].items()}))
    return records


def aggregate(raw, destination):
    plan = load(destination / "manifest.json")
    for field in ("lengths", "sources", "methods"):
        if len(set(plan[field])) != len(plan[field]):
            raise ValueError(f"duplicate entries in {field}")
    admission = load(raw / "admission.json")
    write(destination / "admission.json", admission)
    for attempt in raw.glob("admission-resume-*.json"):
        write(destination / attempt.name, load(attempt))
    if (raw / "load.json").exists():
        write(destination / "load.json", load(raw / "load.json"))
    for file in raw.glob("smol-*.json"):
        write(destination / file.name, sanitized(load(file)))
    for file in raw.glob("operator-probe*.json"):
        write(destination / file.name, sanitized(load(file)))
    if (raw / "independent-256.json").exists():
        write(destination / "independent-256.json", sanitized(load(raw / "independent-256.json")))
    summary, ledger = {}, []
    for length in plan["lengths"]:
        rows = {method: [] for method in plan["methods"]}
        ratios = {method: [] for method in plan["methods"]}
        qualified = {method: [] for method in plan["methods"]}
        counts, margin = Counter(), Counter()
        source_margins = {}
        diagnostics = {}
        for source in plan["sources"]:
            diagnostic = raw / f"diagnostics-{length}-{source}.json"
            diagnostic_rows = load(diagnostic) if diagnostic.exists() else {}
            if diagnostic_rows:
                write(destination / diagnostic.name, sanitized(diagnostic_rows))
                source_margin = Counter()
                for row in diagnostic_rows.get("experimental_mixed_width", {}).get("margins", []):
                    source_margin["aligned"] += 1
                    source_margin["certified"] += row["strict_bound"]
                    source_margin["changed"] += row["changed"]
                    flag = row["candidate"]["margin"] == 0
                    source_margin["ties"] += flag
                    source_margin["ties_changed"] += flag and row["changed"]
                margin.update(source_margin)
                source_margins[source] = dict(source_margin)
                for method, row in diagnostic_rows.items():
                    if row["status"] != "measured":
                        continue
                    peak = diagnostics.setdefault(method, dict(max_logit_error=0, max_sampled_kv=0, max_backing=0))
                    error = max((m["error"]["max_abs"] for m in row.get("margins", [])), default=0)
                    peak["max_logit_error"] = max(peak["max_logit_error"], error)
                    peak["max_sampled_kv"] = max(peak["max_sampled_kv"], row.get("max_sampled_kv", 0))
                    storage = sum(d["storage"] for d in row["backing"]["devices"].values())
                    peak["max_backing"] = max(peak["max_backing"], storage)
            for repeat in range(plan["repetitions"]):
                key = f"timing-{length}-{repeat}-{source}"
                path = raw / f"{key}.json"
                cell = dict(cell=key, length=length, source=source, repeat=repeat, budget=plan["budget"],
                            protocol="resident_trim_per_arm", interrupted_attempts=len(list(raw.glob(f"{key}.interrupted-*"))))
                if not path.exists():
                    state = "interrupted" if path.with_suffix(".started").exists() else "unstarted"
                    counts[state] += 1
                    ledger.append(dict(cell, status=state))
                    continue
                timing = load(path)
                arms = timing["arms"]
                if set(arms) != set(plan["methods"]) or sorted(timing["order"]) != sorted(arms):
                    raise ValueError(f"{key} method set differs from frozen protocol")
                for arm in arms.values():
                    if arm["status"] == "measured" and len(arm["output"]) != plan["budget"]:
                        arm.update(status="failed", error="generated length differs from frozen budget")
                complete = all(arm["status"] == "measured" for arm in arms.values())
                state = "complete" if complete else "failed" if any(
                    arm["status"] == "failed" for arm in arms.values()) else "admission_rejected"
                counts[state] += 1
                reference = arms["cached"].get("duration") if arms["cached"]["status"] == "measured" else None
                links = {}
                for method, arm in arms.items():
                    counts[f"arm_{arm['status']}"] += 1
                    if arm["status"] != "measured":
                        continue
                    rows[method].append(arm)
                    if reference is not None:
                        ratios[method].append(reference / arm["duration"])
                        if arm.get("parity", {}).get("exact"):
                            qualified[method].append(reference / arm["duration"])
                    diagnostic_arm = diagnostic_rows.get(method, {})
                    links[method] = (arm["output"] == diagnostic_arm.get("output")
                                     and arm["widths"] == diagnostic_arm.get("widths"))
                ledger.append(dict(cell, status=state, order=timing["order"], arms=timing_arms(arms),
                                   diagnostic=diagnostic.name if diagnostic_rows else None,
                                   diagnostic_output_width_match=links))
        summary[str(length)] = dict(counts=dict(counts), margins=dict(margin), source_margins=source_margins, diagnostics=diagnostics, methods={
            name: summarize(rows[name], ratios[name], qualified[name], plan["budget"])
            for name in plan["methods"] if rows[name]})
    history = {
        "10.3": "../qwen25-v2/summary.json",
        "10.3-fresh": "../qwen25-v2/fresh-results.json",
        "10.3.1": "../numerical-divergence-v1/summary.json",
        "10.3.2": "../guarded-verification-v1/summary.json",
    }
    for provenance in history.values():
        if not (destination / provenance).is_file():
            raise ValueError("missing historical reference")
    old_cells = history_index(destination.parent)
    write(destination / "history-index.json", old_cells)
    write(destination / "cells.json", ledger)
    write(destination / "summary.json", dict(admission=admission["gate"], lengths=summary,
           historical_references=history, counts_policy="Historical cohorts kept separate; no pooled counts"))
    parity_figure(summary, destination / "parity-by-context.svg")
    budget_figure(old_cells, summary, destination / "parity-by-budget.svg")
    paired_figure(ledger, destination / "paired-speedups.svg")
    memory_figure(summary, destination / "peak-memory-by-context.svg")
    hashes = {file.name: sha256(file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for file in sorted(destination.iterdir()) if file.is_file() and file.name != "sha256.json"}
    write(destination / "sha256.json", hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    aggregate(args.raw, args.destination)
