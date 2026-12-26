"""Create a public Phase 10.5 bundle without generated token IDs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from benchmarks.phase10_5_protocol import METHODS, ROOT, select_cells


def figures(public, cells):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    primary = [c for c in cells if c["tier"] == "primary"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    colors = {"canonical":"#0072B2","mixed":"#D55E00"}
    for method in METHODS[1:]:
        pairs = [(c,a,b) for c in primary
                 if (a:=c["results"]["cached"])["status"]=="measured"
                 and "parity" in (b:=c["results"][method])]
        contexts = [c["context"] for c,_,_ in pairs]
        color = colors[method]
        axes[0,0].scatter(contexts,[100*sum(r["first_mismatch"] is None for r in b["parity"])/32
                                  for _,_,b in pairs],label=method,color=color,s=18,alpha=.65)
        axes[0,1].scatter(contexts,[a["seconds"]/b["seconds"] for _,a,b in pairs],color=color,s=18,alpha=.65)
        axes[1,0].scatter([b["boundaries"][0]["occupied_ratio"] for _,_,b in pairs],
                          [b["measured"]["peak_allocated_bytes"]/2**20 for _,_,b in pairs],
                          color=color,s=18,alpha=.65)
        axes[1,1].scatter([len(b["widths"])-1 for _,_,b in pairs],[b["seconds"] for _,_,b in pairs],
                          color=color,s=18,alpha=.65)
    axes[0,0].set(xlabel="Input positions per row",ylabel="Exact continuations (%)")
    axes[0,0].legend(frameon=False)
    axes[0,1].set(xlabel="Input positions per row",ylabel="Paired speedup")
    axes[0,1].axhline(1,color="gray",linestyle="--",linewidth=1)
    axes[1,0].set(xlabel="Occupied KV / weights at prefill",ylabel="Peak allocated (MiB)")
    axes[1,0].axvline(1,color="gray",linestyle="--",linewidth=1)
    axes[1,1].set(xlabel="Target decode forwards",ylabel="Batch latency (s)")
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
    with matplotlib.rc_context({"svg.hashsalt":"specforge-phase10-5","svg.fonttype":"none"}):
        fig.savefig(public/"primary-panels.svg",metadata={"Date":None})
    plt.close(fig)


def diagnostic_figures(public, diagnostics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2,2,figsize=(9,6),layout="constrained")
    mixed = [step for name,rows in diagnostics.items() if name.endswith("/mixed") for step in rows]
    if not mixed:
        plt.close(fig)
        return
    for width in sorted({s["width"] for s in mixed if s["step"]}):
        subset = [s for s in mixed if s["step"] and s["width"] == width]
        axes[0,0].scatter([s["aligned_reference_ratio"] for s in subset],
                          [s["max_abs"] for s in subset],label=f"width {width}",s=15,alpha=.65)
    axes[0,0].axvline(1,color="gray",linestyle="--",linewidth=1)
    axes[0,0].legend(frameon=False)
    keys, values = zip(*(tuple(max(s["kv_layer_kv_max"][layer][kv] for s in mixed)
                                for kv in range(2)) for layer in range(len(mixed[0]["kv_layer_kv_max"]))))
    axes[0,1].plot(range(len(keys)),keys,label="key")
    axes[0,1].plot(range(len(values)),values,label="value")
    axes[0,1].legend(frameon=False)
    changed = [(s,c) for s in mixed for c in s["mismatch"]]
    axes[1,0].scatter([c["error"] for _,c in changed],[c["margin"] for _,c in changed],s=18)
    if changed:
        upper = max(c["error"] for _,c in changed)
        axes[1,0].plot([0,upper],[0,2*upper],color="gray",linestyle="--")
    axes[1,1].scatter([s["step"] for s,_ in changed],[s["aligned_reference_ratio"] for s,_ in changed],s=18)
    axes[1,1].axhline(1,color="gray",linestyle="--",linewidth=1)
    axes[0,0].set(xlabel="Aligned reference occupied KV / weight",ylabel="Max full-logit error")
    axes[0,1].set(xlabel="Layer",ylabel="Largest sampled KV error")
    axes[1,0].set(xlabel="Full-logit error at mismatch",ylabel="Cached top-two margin")
    axes[1,1].set(xlabel="First mismatching output index",ylabel="Aligned reference KV / weight")
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
    with matplotlib.rc_context({"svg.hashsalt":"specforge-phase10-5-diag","svg.fonttype":"none"}):
        fig.savefig(public/"numerical-panels.svg",metadata={"Date":None})
    plt.close(fig)


def export(raw, public, *, plot=False):
    public.mkdir(parents=True,exist_ok=True)

    def read(name):
        return json.loads((raw/f"{name}.json").read_bytes())

    def write(name, obj, *, pretty=True):
        (public/f"{name}.json").write_text(
            json.dumps(obj,sort_keys=True,indent=2 if pretty else None,separators=None if pretty else (",",":"))+"\n",
            encoding="utf-8",newline="\n")

    cells = []
    missing = []
    regression = {}
    details = {}
    for n in (128,358,384):
        if (raw/f"regression-{n}.json").exists():
            regression[str(n)] = read(f"regression-{n}")
    seen = set()
    for tier,cohort,batch,n,budget,rep in select_cells():
        name = f"{tier}-{cohort}-{batch}-{n}-{budget}-{rep}"
        if not (raw/f"{name}.json").exists():
            missing.append(name)
            continue
        cell = read(name)
        if cell["id"] != name or cell["id"] in seen:
            raise ValueError(f"duplicate or invalid cell identity: {name}")
        seen.add(name)
        for method, arm in cell["results"].items():
            arm.pop("tokens",None)
            if "diagnostics" in arm:
                diagnostic = arm.pop("diagnostics")
                for step in diagnostic:
                    boundary = cell["results"]["cached"]["boundaries"][step["step"]]
                    step["aligned_reference_ratio"] = boundary["occupied_ratio"]
                    step["aligned_reference_cursor"] = boundary["cursor"]
                    for row in (*step.get("predictors",[]),*step["mismatch"]):
                        row.pop("cached_choice",None)
                        row.pop("candidate_choice",None)
                details[f"{name}/{method}"] = diagnostic
        cells.append(cell)
    primary = [c for c in cells if c["tier"] == "primary"]
    grouped = {}
    for n in (128,256,358,364,365,384):
        grouped[str(n)] = {}
        for method in METHODS[1:]:
            pairs = [(c["results"]["cached"],c["results"][method],c["cohort"]) for c in primary
                     if c["context"] == n and "parity" in c["results"][method]]
            if not pairs:
                continue
            speeds = [a["seconds"]/b["seconds"] for a,b,_ in pairs]
            counts = [sum(r["first_mismatch"] is None for r in b["parity"]) for _,b,_ in pairs]
            failures = sorted({(cohort,r["row"]) for _,b,cohort in pairs for r in b["parity"]
                               if r["first_mismatch"] is not None})
            correct_speeds = [speed for speed,count in zip(speeds,counts) if count==32]
            mismatches = [r["first_mismatch"] for _,b,_ in pairs for r in b["parity"]
                          if r["first_mismatch"] is not None]
            grouped[str(n)][method] = dict(pairs=len(pairs), rows_exact=sum(counts), rows_total=32*len(pairs),
                batches_exact=counts.count(32), median_speedup=median(speeds),
                speedup_range=[min(speeds),max(speeds)],
                correct_only_speedup_median=median(correct_speeds) if correct_speeds else None,
                first_mismatch_indices=mismatches,
                median_matching_prefix=median([16 if r["first_mismatch"] is None else r["first_mismatch"]
                                               for _,b,_ in pairs for r in b["parity"]]),
                median_decode_tokens_s=median(480/(b["seconds"]-b["ttft"]) for _,b,_ in pairs),
                target_decode_forwards_range=[min(len(b["widths"])-1 for _,b,_ in pairs),
                                              max(len(b["widths"])-1 for _,b,_ in pairs)],
                unique_failing_rows=failures,
                median_seconds=median(b["seconds"] for _,b,_ in pairs),
                median_ttft=median(b["ttft"] for _,b,_ in pairs),
                median_aggregate_tokens_s=median(512/b["seconds"] for _,b,_ in pairs),
                median_proposal_seconds=median(b["proposal_seconds"] for _,b,_ in pairs))
    timed = {(c["cohort"],c["context"],c["batch"],c["budget"]):c for c in primary if c["rep"]==0}
    replay_checks = []
    for cell in (c for c in cells if c["tier"]=="diagnostic"):
        key = (cell["cohort"],cell["context"],cell["batch"],cell["budget"])
        reference = timed.get(key)
        if reference is None:
            continue
        for method in METHODS:
            actual = cell["results"][method].get("digest")
            expected = reference["results"][method].get("digest")
            if actual is not None and expected is not None:
                replay_checks.append(dict(cell=cell["id"],method=method,exact=actual==expected))
    write("regression",regression)
    write("cells",cells,pretty=False)
    write("numerical-diagnostics",details,pretty=False)
    followup = {str(n):read(f"width-one-followup-{n}") for n in (128,358,384)
                if (raw/f"width-one-followup-{n}.json").exists()}
    if followup:
        for result in followup.values():
            for predictor in (result.get("diagnostics") or {}).get("aligned",[]):
                boundary = result["cached"]["boundaries"][predictor["step"]]
                predictor["aligned_reference_ratio"] = boundary["occupied_ratio"]
                predictor["aligned_reference_cursor"] = boundary["cursor"]
                for choice in (*predictor["predictors"],*predictor["mismatch"]):
                    choice.pop("cached_choice",None)
                    choice.pop("candidate_choice",None)
        write("width-one-followup",followup,pretty=False)
    if (raw/"matched-inputs.json").exists():
        matched = {p.stem:read(p.stem) for p in sorted(raw.glob("matched-*.json"))}
        write("matched-occupancy",matched)
    write("summary",dict(planned=len(cells)+len(missing),completed=len(cells),missing=missing,
          status_counts={k:sum(a["status"]==k for c in cells for a in c["results"].values())
                         for k in ("measured","rejected")}, reg=grouped,loaded=read("loaded"),instrumented_replay_checks=replay_checks))
    if plot:
        figures(public,cells)
        diagnostic_figures(public,details)
        for figure in public.glob("*-panels.svg"):
            lines = figure.read_text(encoding="utf-8").splitlines()
            figure.write_text("\n".join(line.rstrip() for line in lines)+"\n",encoding="utf-8",newline="\n")
    hashes = {p.name:sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in sorted(public.iterdir())
              if p.is_file() and p.suffix in (".json",".svg") and p.name!="sha256.json"}
    write("sha256",hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,required=True)
    parser.add_argument("--public",type=Path,default=ROOT)
    parser.add_argument("--plot",action="store_true")
    args = parser.parse_args()
    export(args.raw,args.public,plot=args.plot)
