"""Render the Phase 7 research figures from measured, paired records."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from benchmarks.phase7_analysis import summarize

BLUE = "#175889"
TEAL = "#158176"
ORANGE = "#b1541a"
GRAY = "#546475"


def make_figures(directory, output):
    summary, rows, oracle = summarize(directory)
    rows = [row for row in rows if row["valid"] and not row["eos"]]
    if not rows:
        raise ValueError("figures require measured, valid fixed-budget outcomes")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    manifest = json.loads((directory / "manifest.json").read_bytes())
    short = {"B0": "Cached", "B9": "Tree 4", "B10": "Adaptive", "B11": "No hysteresis",
             "B12": "No soft cap", "B14": "Prompt-only"}
    labels = {arm: short.get(arm, name.replace("-", " ").capitalize())
              for arm, name in manifest["methods"].items()}
    methods = [(arm, summary["methods"][arm]) for arm in manifest["methods"]
               if summary["methods"][arm]["pairs"]]
    methods.sort(key=lambda pair: int(pair[0][1:]))
    caption = f"SpecForge · RTX 2050 FP16 · {len(rows)} valid fixed-budget trials"
    output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold", "figure.dpi": 150})

    def draw(name, title, x=None, y=None, size=(7.9, 4.8)):
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        ax.set_title(title, loc="left", pad=12)
        if x:
            ax.set_xlabel(x)
        if y:
            ax.set_ylabel(y)
        ax.grid(axis="x" if not y else "y", alpha=.2)
        ax.set_axisbelow(True)
        fig.supxlabel(caption, x=.04, ha="left", fontsize=8, color=GRAY)
        return fig, ax, output / f"{name}.png"

    def save(fig, ax, path):
        fig.savefig(path, dpi=180, metadata={"Title": ax.get_title()})
        plt.close(fig)

    def bars(key, title, metric, unit):
        fig, ax, path = draw(key, title, unit, size=(7.9, 5.8))
        entries = [f"{labels[arm]} · n={stat['pairs']}" for arm, stat in methods]
        ax.barh(entries, [stat[metric] for _, stat in methods], color=BLUE)
        ax.invert_yaxis()
        save(fig, ax, path)

    bars("01-throughput", "Throughput by method", "tps", "Median committed tokens/s")
    fig, ax, path = draw("02-paired-speedup", "Paired speedup with 95% source-cluster intervals",
                         "Cached latency ÷ method latency (×)", size=(8.7, 6))
    for i, (arm, stat) in enumerate(methods):
        color = GRAY if stat["includes_one"] is not False else TEAL
        if stat["interval"]:
            ax.hlines(i, *stat["interval"], color=color, linewidth=2)
        ax.scatter(stat["median"], i, color=color, s=24, zorder=3)
    ax.set_yticks(range(len(methods)), [f"{labels[a]} · {s['pairs']} pairs, {s['sources']} sources" for a, s in methods])
    ax.invert_yaxis()
    ax.axvline(1, color=ORANGE, ls="--", linewidth=1)
    save(fig, ax, path)

    def stratified(filename, title, dimension, xlabel):
        fig, ax, path = draw(filename, title, xlabel, "Median paired speedup (×)")
        for arm, color in (("B7", BLUE), ("B10", ORANGE), ("B11", TEAL)):
            group = defaultdict(list)
            for row in rows:
                if row["arm"] == arm:
                    group[row[dimension]].append(row["speedup"])
            xs = sorted(group)
            ax.plot(xs, [median(group[x]) for x in xs], marker="o", color=color, label=labels[arm])
        counts = baseline_counts(rows, dimension)
        ax.set_xticks(sorted(counts), [f"{x}\n{counts[x]} pairs/arm" for x in sorted(counts)])
        ax.axhline(1, color=GRAY, ls="--", linewidth=1)
        ax.legend(frameon=False)
        save(fig, ax, path)

    stratified("03-context", "Speedup by input context", "context", "Input tokens")
    stratified("04-budget", "Speedup by output budget", "budget", "Maximum output tokens")
    fig, ax, path = draw("05-retrieval-acceptance", "Accepted retrieval tokens and realized speedup",
                         "Accepted tokens per retrieval round", "Paired speedup (×)")
    for condition, color in (("external", BLUE), ("high", TEAL), ("low", ORANGE)):
        points = [r for r in rows if r["arm"] == "B7" and r["condition"] == condition and r["retrieval_rounds"]]
        ax.scatter([r["accepted"] / r["retrieval_rounds"] for r in points],
                   [r["speedup"] for r in points], label=f"{condition} · n={len(points)}", alpha=.75, color=color)
    ax.axhline(1, color=GRAY, ls="--", linewidth=1)
    ax.legend(frameon=False)
    save(fig, ax, path)

    fig, ax, path = draw("06-neural-costs", "Draft versus target verification cost",
                         "Draft generation (ms/request)", "Target verification (ms/request)")
    for arm in ("B1", "B2", "B3", "B4"):
        group = [r for r in rows if r["arm"] == arm]
        ax.scatter([r["draft_seconds"] * 1000 for r in group], [r["verify_seconds"] * 1000 for r in group],
                   label=f"{labels[arm]} · n={len(group)}", alpha=.7)
    ax.legend(frameon=False)
    save(fig, ax, path)

    fig, ax, path = draw("07-selections", "Default adaptive selections", "Round count")
    selected = sorted(summary["controller"]["selection"].items(), key=lambda x: x[1])
    ax.barh([i[0] for i in selected], [i[1] for i in selected], color=TEAL)
    save(fig, ax, path)

    fig, ax, path = draw("08-predictions", "Adaptive prediction error", "Median absolute error (ms)")
    predictions = [(k, v) for k, v in summary["prediction"].items() if k.startswith("context:")]
    ax.barh([f"{k.split(':')[1]} tokens · n={v['count']}" for k, v in predictions],
            [v["median_absolute_ms"] for _, v in predictions], color=ORANGE)
    save(fig, ax, path)

    bars("09-memory", "Peak allocated CUDA memory by method", "peak_allocated_mib", "Peak allocation (MiB)")
    fig, ax, path = draw("10-ablations", "Adaptive ablations on shared cases", "Median paired speedup (×)")
    common = {r["block"] for r in rows if r["arm"] == "B12"}
    positions = ("B10", "B11", "B12")
    for i, arm in enumerate(positions):
        values = [r["speedup"] for r in rows if r["arm"] == arm and r["block"] in common]
        if values:
            ax.scatter(values, [i] * len(values), color=BLUE, alpha=.4)
            ax.scatter(median(values), i, marker="D", color=ORANGE)
    ax.set_yticks(range(len(positions)), [labels[arm] for arm in positions])
    ax.axvline(1, color=GRAY, ls="--", linewidth=1)
    save(fig, ax, path)

    fig, ax, path = draw("11-oracle-regret", f"Latency regret against the paired oracle · n={len(oracle)}",
                         "Excess latency relative to fastest cached/linear run (%)")
    for i, (arm, stats) in enumerate(summary["oracle"]["regrets"].items()):
        if stats["interval"]:
            ax.hlines(i, *stats["interval"], color=BLUE, linewidth=2)
        ax.scatter(stats["median"], i, color=ORANGE)
    ax.set_yticks(range(len(summary["oracle"]["regrets"])), [labels[arm] for arm in summary["oracle"]["regrets"]])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    save(fig, ax, path)


def baseline_counts(rows, field):
    counts = defaultdict(int)
    for row in rows:
        if row["arm"] == "B7":
            counts[row[field]] += 1
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    make_figures(args.directory, args.output)
