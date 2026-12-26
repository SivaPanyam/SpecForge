"""Verify publication claims and regenerate the manuscript's synthesis figure."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
CACHE = EXP / "phase10/cache-dominated-parity-v1"
CROSS = EXP / "phase10/cache-dominance-feasibility-v1"


def load(path):
    return json.loads(path.read_bytes())


def historical_counts():
    old = load(EXP / "phase7/summary.json")
    fixed = next(a for a in old["methods"].values() if round(a.get("median",0),3)==1.080)
    assert fixed["pairs"] == 40 and [round(x,3) for x in fixed["interval"]] == [1.017,1.422]
    revised = load(EXP / "phase7-v2/performance-summary.json")
    default = revised["methods"]["B10"]
    assert revised["valid_trials"] == 135 and round(default["median"],3) == .975
    assert [round(x,3) for x in default["interval"]] == [.947,.984]
    groups = load(EXP / "phase10/controlled/summary.json")["groups"]
    assert all(r["input"] == 2048 and r["parity"] == 15 for r in groups if r["executions"])
    lengths = load(EXP / "phase10/final-consolidation-v1/summary.json")["lengths"].values()
    assert sum(x["counts"].get("complete",0) for x in lengths) == 60
    assert sum(x["counts"].get("arm_measured",0) for x in lengths) == 180
    measured = [x for x in lengths if x.get("methods")]
    assert sum(x["methods"]["canonical_adaptive"]["exact"] for x in measured) == 60
    assert sum(x["methods"]["experimental_mixed_width"]["exact"] for x in measured) == 45
    assert sum(x.get("margins",{}).get("aligned",0) for x in measured) == 1974
    assert sum(x.get("margins",{}).get("certified",0) for x in measured) == 1942


def counts():
    cells = load(CACHE / "cells.json")
    main = [c for c in cells if c["tier"] == "primary"]
    assert len(cells) == 54 and len(main) == 36
    assert sum(a["status"] == "measured" for c in cells for a in c["results"].values()) == 162
    crossing = load(CROSS / "summary.json")
    for run in (crossing["context-358"], crossing["repeated_crossover"]):
        after = run["after_decode"]["same_domain"]["cuda:0"]
        assert (after["weight"], after["occupied_bytes"]) == (269030016, 269107200)
        assert run["after_decode"]["positions_per_request"] == 365
    assert crossing["context-512"]["status"] == "rejected"
    for method, expected in (("canonical", (36, 1152, .980)), ("mixed", (3, 1071, 1.049))):
        rows = [(c["results"]["cached"], c["results"][method]) for c in main]
        matched = [sum(row["first_mismatch"] is None for row in arm["parity"]) for _, arm in rows]
        assert (matched.count(32), sum(matched), round(median(
            ref["seconds"]/arm["seconds"] for ref, arm in rows), 3)) == expected
        assert all(len(arm["widths"]) == 16 for _, arm in rows)
    assert sum(c["context"] == 384 and c["results"]["cached"]["boundaries"][0]["occupied_ratio"] > 1
               for c in main) == 6
    assert all(c["results"]["cached"]["status"] == "measured"
               for c in cells if c["tier"] == "extended")
    return main, crossing


def verify_matrix():
    with (ROOT / "research/final-claim-matrix.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len({r["id"] for r in rows}) == len(rows)
    for row in rows:
        data = (ROOT / row["artifact"]).read_bytes().replace(b"\r\n", b"\n")
        if sha256(data).hexdigest() != row["sha256_lf"]:
            raise ValueError(f'Frozen claim evidence changed: {row["id"]}')
    print(f"{len(rows)} claim evidence digests verified")
    inventory = ROOT / "research/publication/SHA256SUMS"
    entries = inventory.read_text(encoding="utf-8").splitlines()
    for entry in entries:
        expected, name = entry.split("  ",1)
        path = ROOT / name
        payload = path.read_bytes()
        if path.suffix not in (".pdf",".png"):
            payload = payload.replace(b"\r\n",b"\n")
        if sha256(payload).hexdigest() != expected:
            raise ValueError(f"Publication artifact changed: {name}")
    print(f"{len(entries)} publication inputs verified")


def figure(main, crossing, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    red, blue = "#D55E00", "#0072B2"
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.25), layout="constrained")
    samples = [crossing[f"context-{n}"]["after_decode"] for n in (32, 128, 256, 358, 384)]
    axes[0].scatter([d["positions_per_request"] for d in samples],
                    [d["same_domain"]["cuda:0"]["occupied_ratio"] for d in samples], c=blue)
    axes[0].axhline(1, color="0.4", linestyle="--")
    axes[0].annotate("365", (365, 1), xytext=(-27, -24), textcoords="offset points")
    axes[0].set(xlabel="Occupied positions per row", ylabel="Occupied KV / weights")
    modes = ("canonical", "mixed")
    for idx, (mode, color) in enumerate(zip(modes, (blue, red))):
        pairs = [(c["results"]["cached"], c["results"][mode]) for c in main]
        row_counts = [sum(r["first_mismatch"] is None for r in a["parity"]) for _, a in pairs]
        for offset, value, label in ((-.17, row_counts.count(32)/36, "Whole batches (36)"),
                                     (.17, sum(row_counts)/1152, "Repeated rows (1,152)")):
            axes[1].bar(idx+offset, value, .3, color=color, alpha=1 if offset<0 else .45,
                        label=label if idx==0 else None)
        for reference, arm in pairs:
            axes[2].scatter(idx, reference["seconds"]/arm["seconds"], color=color, alpha=.35, s=16)
        axes[2].scatter(idx, median(r["seconds"]/a["seconds"] for r,a in pairs), color="black", marker="_", s=160)
    for ax in axes[1:]:
        ax.set_xticks((0,1), ("Canonical","Mixed"))
    axes[1].set(ylabel="Exact continuation fraction", ylim=(0,1.13))
    axes[1].legend(loc="lower left", frameon=False, fontsize=8)
    axes[2].set(ylabel="Paired batch speedup")
    axes[2].axhline(1, color="0.4", linestyle="--")
    for ax in axes:
        ax.spines[["right","top"]].set_visible(False)
    fig.savefig(output, metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def supplemental(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    fig, axes = plt.subplots(2,2,figsize=(10,7),layout="constrained")
    blue, red = "#0072B2", "#D55E00"
    def flow(ax, nodes, links):
        ax.set(xlim=(0,1),ylim=(0,1))
        ax.axis("off")
        for label,(x,y) in nodes.items():
            ax.add_patch(FancyBboxPatch((x-.105,y-.06),.21,.12,boxstyle="round,pad=0.01",
                                        facecolor="#E8F2F7",edgecolor=blue))
            ax.text(x,y,label,ha="center",va="center",fontsize=8)
        for a,b in links:
            x,y=nodes[a]
            u,v=nodes[b]
            horizontal = y==v
            ax.annotate("",xy=(u-.12 if horizontal else u,v if horizontal else v+.07 if y>v else v-.07),
                        xytext=(x+.12 if horizontal else x,y if horizontal else y-.07 if y>v else y+.07),
                        arrowprops={"arrowstyle":"->","color":"0.35"})
    flow(axes[0,0],{"Prompt":(.13,.77),"Proposal":(.50,.77),"Controller":(.87,.77),
                    "Shared cache":(.13,.47),"Canonical":(.50,.47),"Mixed width":(.87,.47),
                    "Commit":(.50,.17),"Stream":(.87,.17)},
         [("Prompt","Proposal"),("Proposal","Controller"),("Controller","Mixed width"),
          ("Shared cache","Canonical"),("Canonical","Commit"),("Mixed width","Commit"),("Commit","Stream")])
    axes[0,0].set_title("Inference and verification components")
    ax=axes[0,1]
    for y, blocks in ((1,[(0,1),(1,1),(2,1),(3,1)]),(0,[(0,4)])):
        for start,width in blocks:
            ax.barh(y,width-.08,left=start,color=blue if y else red,height=.48)
    ax.set(yticks=[0,1],yticklabels=["Mixed forward","Canonical"],xticks=[0,1,2,3,4],
           xlabel="Positions scored (schematic)",title="Target-forward geometry")
    diagnostics=load(CACHE/"numerical-diagnostics.json")
    steps=diagnostics["diagnostic-1-32-364-16-0/mixed"]
    ax=axes[1,0]
    ax.plot([x["step"] for x in steps],[x["max_abs"] for x in steps],marker="o",color=blue,markersize=3)
    for x in steps:
        if x["mismatch"]:
            ax.scatter(x["step"],x["max_abs"],color=red,zorder=3)
    ax.annotate("Width-one mismatch", (15,steps[15]["max_abs"]), xytext=(6,.78),
                arrowprops={"arrowstyle":"->"},fontsize=8)
    ax.set(xlabel="Output index",ylabel="Max aligned logit error",title="364-input replay, cohort 1")
    ax=axes[1,1]
    controls=load(CACHE/"matched-occupancy.json")
    samples=[v for k,v in controls.items() if k!="matched-inputs"]
    labels=[f'{c["batch"]} × {c["context"]}' for c in samples]
    for i,c in enumerate(samples):
        arm=c["results"]["cached"]
        required=(arm["admission"]["incremental"]+arm["admission"]["reserve"])/2**30
        free=arm["admission"]["before"]["free_vram_bytes"]/2**30
        ax.scatter(i,required,color=red if arm["status"]=="rejected" else blue,marker="D")
        ax.scatter(i,free,color="0.35",marker="_",s=110)
    ax.set(xticks=range(len(labels)),xticklabels=labels,ylabel="GiB",
           title="Projected admission (diamond) and live free (bar)")
    fig.savefig(output,metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", type=Path)
    parser.add_argument("--supplemental",type=Path)
    args = parser.parse_args()
    historical_counts()
    main, crossing = counts()
    verify_matrix()
    if args.figure:
        figure(main, crossing, args.figure)
    if args.supplemental:
        supplemental(args.supplemental)
    print("Published historical and primary counters reproduced")
