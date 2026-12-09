"""Draw the 2x3 strong-scaling figure (all 4 OpenMP series vs serial merge) for the Deliverable 1 report."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with args.summary.open(newline="") as source:
        rows = [r for r in csv.DictReader(source)
                if r["mode"] == "omp" and r["ordering"] == "degree"]
    if not rows:
        parser.error("no degree-ordered OpenMP rows found in summary CSV")

    manifest_path = Path(__file__).resolve().parents[1] / "datasets/manifest.json"
    manifest_order = [d["name"] for d in json.loads(manifest_path.read_text())] if manifest_path.exists() else []
    present = {Path(r["graph"]).stem for r in rows}
    graphs = [g for g in manifest_order if g in present] or sorted(present)
    if len(graphs) > 6:
        parser.error(f"expected at most 6 graphs for 2x3 report figure, got {len(graphs)}")

    expected_threads = sorted({int(r["threads"]) for r in rows})
    max_p = max(expected_threads)

    series_specs = (
        ("merge", "dynamic", "#2166ac", "o", "-", "merge, dynamic,16"),
        ("merge", "static", "#b44b35", "s", "-", "merge, static"),
        ("binary", "dynamic", "#2166ac", "^", "--", "binary, dynamic,16"),
        ("binary", "static", "#b44b35", "D", "--", "binary, static"),
    )

    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 3.85))
    handles = []

    if max_p >= 64:
        xticks = [p for p in (1, 8, 16, 24, 32, 48, 64) if p <= max_p]
        yticks = [0, 16, 32, 48, 64]
    elif max_p >= 32:
        xticks = [p for p in (1, 8, 16, 24, 32) if p <= max_p]
        yticks = [0, 8, 16, 24, 32]
    else:
        xticks = [p for p in (1, 4, 8, 16, 24) if p <= max_p]
        yticks = [0, 8, 16, 24]

    for idx, ax in enumerate(axes.flat):
        if idx >= len(graphs):
            ax.set_axis_off()
            continue
        graph = graphs[idx]
        for kernel, schedule, color, marker, linestyle, label in series_specs:
            series = sorted((r for r in rows if Path(r["graph"]).stem == graph
                             and r["kernel"] == kernel and r["schedule"] == schedule),
                            key=lambda r: int(r["threads"]))
            threads = [int(r["threads"]) for r in series]
            if threads != expected_threads or any(
                    int(r["chunk"]) != (0 if schedule == "static" else 16)
                    for r in series):
                parser.error(f"incomplete thread series for {graph}, {kernel}, {schedule}")
            median = [float(r["speedup_vs_best_serial"]) for r in series]
            tail = [float(r["best_serial_seconds"]) / float(r["p90_seconds"])
                    for r in series]
            line, = ax.plot(threads, median, color=color, marker=marker,
                            linestyle=linestyle, markersize=2.8, linewidth=1.15,
                            label=label)
            ax.fill_between(threads, tail, median, color=color,
                            alpha=.15 if kernel == "merge" else .09)
            if idx == 0:
                handles.append(line)
        ideal, = ax.plot([1, max_p], [1, max_p], ":", color="0.35", linewidth=1,
                         label="ideal: S(p) = p")
        if idx == 0:
            handles.append(ideal)
        ax.set(title=graph, xlabel="Threads p", ylabel="Speedup vs serial merge",
               xticks=xticks, yticks=yticks,
               xlim=(0.5, max_p + 1.0), ylim=(0, max_p + 2.0))
        ax.grid(alpha=.22)

    if len(graphs) < 6:
        axes.flat[-1].legend(handles=handles, loc="center", frameon=False, fontsize=7.8)
        fig.tight_layout(pad=.5, h_pad=1.0, w_pad=.8)
    else:
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.01),
                   ncol=5, frameon=False, fontsize=7.6)
        fig.tight_layout(rect=(0, 0, 1, 0.94), pad=.5, h_pad=1.0, w_pad=.8)

    args.output.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(args.output / f"merge-scaling.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Report figure written to {args.output}")


if __name__ == "__main__":
    main()
