"""Export Phase 10.3.1 summaries without generated token IDs or raw tensor data."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def sanitized(record):
    if isinstance(record, list):
        return [sanitized(row) for row in record]
    if isinstance(record, dict):
        hidden = {"output", "selected", "top_ids", "reference_token", "candidate_token", "pending_token"}
        result = {key: sanitized(value) for key, value in record.items() if key not in hidden}
        if "output" in record:
            result["output_sha256"] = sha256(json.dumps(record["output"], separators=(",", ":")).encode()).hexdigest()
        ranks = record.get("cached_top_ids_competition_ranks_in_candidate")
        if ranks is not None:
            result["cached_top_ids_competition_ranks_in_candidate"] = list(ranks.values())
        if "error" in record and isinstance(record["error"], str):
            message = record["error"].splitlines()[0]
            workspace = str(Path.cwd())
            result["error"] = message.replace(workspace, "<checkout>").replace(Path.cwd().as_posix(), "<checkout>")
        return result
    return record


def distribution(rows):
    if not rows:
        return None
    margins = [r["reference"]["margin"] for r in rows]
    errors = [r["error"]["max_abs"] for r in rows]
    changed = [r for r in rows if r["changed"]]
    zero = [r for r in rows if r["candidate"]["margin"] == 0]
    return dict(rows=len(rows), changed=len(changed), strict_bound=sum(r["strict_bound"] for r in rows),
                reference_exact_ties=margins.count(0), mixed_exact_ties=len(zero),
                reference_margin=[min(margins), median(margins), max(margins)],
                perturbation=[min(errors), median(errors), max(errors)],
                changed_reference_margins=[r["reference"]["margin"] for r in changed],
                zero_margin_flags=len(zero), changed_flagged=sum(r["changed"] for r in zero),
                unchanged_flagged=sum(not r["changed"] for r in zero),
                changed_unflagged=sum(r["candidate"]["margin"] != 0 for r in changed))


def backend_status(record):
    if record.get("unsupported"):
        return "unavailable"
    error = record.get("error") or record.get("replay", {}).get("error", "")
    if any(phrase in error.lower() for phrase in (
        "no available kernel", "no viable backend", "no execution plans", "not compiled with flash attention",
    )):
        return "unavailable_for_request"
    if error:
        return "failed"
    if record.get("load_admission") != "feasible_estimate":
        return "load_rejected"
    return record.get("replay", {}).get("status", "incomplete")


def figure(summary, output):
    series = [(key, item["width_logit_max_abs"]) for key, item in summary.items()
              if key.startswith("matrix-auto-") and item.get("width_logit_max_abs")]
    if not series:
        series = [(key, item["width_logit_max_abs"]) for key, item in summary.items()
                  if key.startswith("cuda-fp16-auto-") and item.get("width_logit_max_abs")]
    values = [value for _, points in series for value in points if value is not None]
    if not values:
        return
    scale = max(values) or 1
    colors = ("#146c94", "#a23b58", "#28764b")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="300" viewBox="0 0 640 300">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="13" fill="#18293a">',
        '<text x="20" y="26" font-size="17">Same-history Qwen full-logit error by forward width</text>',
        '<path d="M80 55V235H565" stroke="#263c50" fill="none"/>',
        '<text x="20" y="239">0</text>',
        f'<text x="20" y="59">{scale:.5f}</text>',
        '<text x="230" y="282">Target forward width</text>',
    ]
    for width in range(1, 6):
        svg.append(f'<text x="{76 + 115*(width-1)}" y="256">{width}</text>')
    for index, (key, points) in enumerate(series):
        color = colors[index % len(colors)]
        coords = [(80 + 115*i, 235 - 180*value/scale) for i, value in enumerate(points) if value is not None]
        if not coords:
            continue
        joined = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
        svg.append(f'<polyline points="{joined}" fill="none" stroke="{color}" stroke-width="2"/>')
        svg.extend(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{color}"/>' for x, y in coords)
        svg.append(f'<text x="470" y="{67 + 17*index}" fill="{color}">{key.rsplit("-",1)[-1]} input tokens</text>')
    output.write_text("\n".join([*svg, "</g>", "</svg>"]) + "\n", encoding="utf-8")


def margin_figure(path, output):
    archive = json.loads(path.read_bytes())
    marks = []
    for cell in archive:
        if cell["status"] != "evaluated":
            continue
        mixed = cell["methods"]["experimental_mixed_width"]
        boundary = mixed["parity"]["absolute_position"]
        for row in mixed["diagnostics"]["rows"]:
            marks.append((row["reference_margin"], 2 * row["full_logits"]["max_abs"],
                          boundary is not None and row["position"] == boundary - 1))
    limit = 0.125
    nearby = sorted((mark for mark in marks if max(mark[:2]) <= limit), key=lambda mark: mark[2])
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="510" height="365" viewBox="0 0 510 365">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="13" fill="#142b3a">',
        '<text x="20" y="25" font-size="17">Archived margin and twice the perturbation</text>',
        '<text x="58" y="49">2e</text>',
        '<path d="M66 60V298H465" stroke="#283547" fill="none"/>',
        '<path d="M66 298L465 60" stroke="#607384" stroke-dasharray="5 4"/>',
        '<text x="170" y="335">Cached top-two margin</text>',
        '<text x="45" y="309">0</text><text x="442" y="317">0.125</text>',
        '<text x="22" y="69">0.125</text>',
    ]
    for margin, twice_error, mismatch in nearby:
        x, y = 66 + 399 * margin / limit, 298 - 238 * twice_error / limit
        radius, color = (5, "#a51d35") if mismatch else (3, "#1a718b")
        svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}" opacity=".75"/>')
    svg.append(f'<text x="72" y="358">{len(nearby)} near-boundary rows of {len(marks)}. Red marks first mismatches.</text>')
    output.write_text("\n".join([*svg, "</g>", "</svg>"]) + "\n", encoding="utf-8")


def archival_audit(path, raw):
    archive = json.loads(path.read_bytes())
    groups = {}
    failures = []
    audit = dict(changed_flagged=0, unchanged_flagged=0, changed_unflagged=0, unchanged_unflagged=0)
    plan = json.loads((raw / "manifest.json").read_bytes())
    source_indices = {source["source"]: index for index, source in enumerate(plan["sources"])}
    for cell in archive:
        arm = cell.get("methods", {}).get("experimental_mixed_width")
        if cell["status"] != "evaluated" or not arm:
            continue
        group = groups.setdefault(cell["source"], dict(aligned=0, strict_bound=0, zero_candidate_margin=0))
        boundary = arm["parity"]["absolute_position"]
        index = source_indices[cell["source"]]
        local = json.loads((raw / f'{cell["input"]}-{plan["budget"]}-{index}.json').read_bytes())
        cached = local["methods"]["cached"]["output"]
        mixed = local["methods"]["experimental_mixed_width"]["output"]
        for row in arm["diagnostics"]["rows"]:
            error = row["full_logits"]["max_abs"]
            group["aligned"] += 1
            group["strict_bound"] += row["reference_margin"] > 2 * error
            group["zero_candidate_margin"] += row["candidate_margin"] == 0
            output_index = row["position"] + 1 - cell["input"]
            if 0 <= output_index < min(len(cached), len(mixed)) and cached[:output_index] == mixed[:output_index]:
                changed = cached[output_index] != mixed[output_index]
                flagged = row["candidate_margin"] == 0
                key = ("changed" if changed else "unchanged") + ("_flagged" if flagged else "_unflagged")
                audit[key] += 1
            if boundary is not None and row["position"] == boundary - 1:
                failures.append(dict(source=cell["source"], input=cell["input"], predictor=row["position"],
                                     mismatch=arm["parity"]["first_mismatch"],
                                     cached_margin=row["reference_margin"], mixed_margin=row["candidate_margin"],
                                     full_logit_max_abs=error,
                                     zero_margin_flag=row["candidate_margin"] == 0))
    return dict(source_groups=groups, first_output_mismatches=failures, zero_margin_screen=audit)


def layer_figure(record, output):
    width_five = next((row for row in record.get("widths", []) if row["width"] == 5), None)
    if not width_five or width_five["status"] != "measured":
        return
    errors = [row["max_abs"] for row in width_five["operations"] if row["operation"].endswith(".q_proj:0")]
    scale = max(errors) or 1
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="255" viewBox="0 0 640 255">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="13" fill="#172b3c">',
        '<text x="24" y="27" font-size="17">Qwen query-projection error by layer, widths 1 and 5</text>',
        '<path d="M66 53V202H600" stroke="#283547" fill="none"/>',
        f'<text x="10" y="57">{scale:.5f}</text>',
        '<text x="38" y="205">0</text>',
        '<text x="252" y="242">Layer index</text>',
    ]
    for index, error in enumerate(errors):
        x = 73 + index * 21
        height = 149 * error / scale
        svg.append(f'<rect x="{x}" y="{202-height:.2f}" width="11" height="{height:.2f}" fill="#146c94"/>')
        if index % 4 == 0 or index == len(errors)-1:
            svg.append(f'<text x="{x}" y="221">{index}</text>')
    output.write_text("\n".join([*svg, "</g>", "</svg>"]) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("public", type=Path)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    summary = {}
    baseline_rows = {}
    for path in sorted(args.raw.glob("*.json")):
        obj = json.loads(path.read_bytes())
        if path.stem == "synthetic-backend":
            summary[path.stem] = dict(status=obj["status"], bf16_native=obj.get("bf16_native"), rows=obj.get("rows"))
            (args.public / path.name).write_text(json.dumps(sanitized(obj), indent=2) + "\n", encoding="utf-8")
            continue
        methods = obj.get("replay", {}).get("methods", {})
        mixed = methods.get("experimental_mixed_width", {})
        canonical = methods.get("canonical_adaptive", {})
        widths = obj.get("widths", [])
        detail = dict(load=obj.get("load_admission"), backend_status=backend_status(obj),
                      error=obj.get("error") or obj.get("replay", {}).get("error"), unsupported=obj.get("unsupported"),
                      replay=obj.get("replay", {}).get("status"),
                      mismatch=mixed.get("parity", {}).get("first_mismatch"),
                      canonical_exact=canonical.get("parity", {}).get("exact"),
                      actual_replay_earliest=obj.get("instrumented_replay", {}).get("earliest"),
                      width_statuses=[r["status"] for r in widths],
                      width_earliest=[r.get("earliest") for r in widths],
                      width_logit_max_abs=[r.get("initial_logits", {}).get("error", {}).get("max_abs") for r in widths],
                      post_crop_max_abs=[r.get("post_crop", {}).get("max_abs") for r in widths],
                      subsequent_max_abs=[r.get("subsequent_logits", {}).get("error", {}).get("max_abs") for r in widths],
                      selected_ops=sorted({op for row in widths for op in row.get("operators", [])}),
                      aligned=distribution(mixed.get("margins", [])))
        primary = path.stem in {f"{stem}-{n}" for stem in ("cuda-fp16-auto", "matrix-auto")
                                for n in (256, 512, 1024)}
        if primary and mixed:
            archive = json.loads((args.archive / f'{obj["length"]}-16-4.json').read_bytes())
            detail["exact_archived_outputs"] = {name: arm["output"] == archive["methods"][name]["output"]
                                                 for name, arm in methods.items()}
            if detail["replay"] == "measured":
                baseline_rows[obj["length"]] = mixed["margins"]
        summary[path.stem] = detail
        if primary and obj["length"] == 256:
            layer_figure(obj, args.public / "layer-query-error.svg")
        public = sanitized(obj)
        (args.public / path.name).write_text(json.dumps(public, separators=(",", ":")) + "\n", encoding="utf-8")
    figure(summary, args.public / "width-error.svg")
    summary["baseline_margin_aggregate"] = distribution([r for rows in baseline_rows.values() for r in rows])
    archive_path = Path("experiments/phase10/qwen25-v2/cells.json")
    summary["archival_margin_audit"] = archival_audit(archive_path, args.archive)
    margin_figure(archive_path, args.public / "archived-margin-perturbation.svg")
    (args.public / "summary.json").write_text(json.dumps(sanitized(summary), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
