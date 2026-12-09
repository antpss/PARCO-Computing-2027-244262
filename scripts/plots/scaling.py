"""Generate counting-time and strong-scaling figures from a summary CSV.

Requires matplotlib. Bands extend from the median to p90 runtime (or the
corresponding speedup); they are NOT confidence intervals.
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="new figure directory")
    args = parser.parse_args()
    with args.summary.open(newline="") as source:
        rows = [r for r in csv.DictReader(source) if r["mode"] == "omp"]
    if not rows:
        parser.error("no OpenMP configurations in summary")
    args.output.mkdir(parents=True, exist_ok=False)
    for ordering in sorted({r["ordering"] for r in rows}):
        ordered = [r for r in rows if r["ordering"] == ordering]
        graphs = sorted({r["graph"] for r in ordered})
        styles = sorted({(r["kernel"], r["schedule"], r["chunk"]) for r in ordered})
        for metric in ("runtime", "speedup"):
            cols = min(2, len(graphs))
            fig, axes = plt.subplots(math.ceil(len(graphs)/cols), cols,
                                     figsize=(6.8*cols, 4.2*math.ceil(len(graphs)/cols)), squeeze=False)
            handles = {}
            for ax, graph in zip(axes.flat, graphs):
                subset = [r for r in ordered if r["graph"] == graph]
                max_p = max(int(r["threads"]) for r in subset)
                for index, (kernel, schedule, chunk) in enumerate(styles):
                    series = sorted((r for r in subset if (r["kernel"], r["schedule"], r["chunk"]) == (kernel, schedule, chunk)),
                                    key=lambda r: int(r["threads"]))
                    if not series:
                        continue
                    threads = [int(r["threads"]) for r in series]
                    if len(set(threads)) != len(threads):
                        parser.error("duplicate configurations; use one experiment summary")
                    if metric == "runtime":
                        y = [float(r["median_seconds"]) for r in series]
                        tail = [float(r["p90_seconds"]) for r in series]
                    else:
                        y = [float(r["speedup_vs_matching_serial"]) for r in series]
                        tail = [float(r["matching_serial_seconds"])/float(r["p90_seconds"]) for r in series]
                    label = f"{kernel}, {schedule}" + (f",{chunk}" if chunk != "0" else "")
                    line, = ax.plot(threads, y, marker="o" if kernel == "merge" else "s",
                                    linestyle="-" if kernel == "merge" else "--",
                                    color=f"C{index % 10}", label=label)
                    ax.fill_between(threads, y, tail, color=line.get_color(), alpha=.12)
                    handles[label] = line
                if metric == "speedup":
                    ideal, = ax.plot([1, max_p], [1, max_p], ":", color="black", label="ideal S(p)=p")
                    handles["ideal S(p)=p"] = ideal
                ax.set_title(Path(graph).stem)
                ax.set_xlabel("OpenMP threads p")
                ax.set_ylabel("Counting time (s)" if metric == "runtime" else "Speedup / matching sequential kernel")
                ax.set_xticks(sorted({int(r["threads"]) for r in subset}))
                ax.grid(alpha=.25)
            for ax in list(axes.flat)[len(graphs):]:
                ax.set_visible(False)
            fig.suptitle(f"Strong scaling: {ordering} ordering\nMedians; shaded bands extend to p90 runtime", fontsize=12)
            fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=min(3, len(handles)), fontsize=8)
            legend_height = .025 * math.ceil(len(handles)/3) + .025
            fig.tight_layout(rect=(0, legend_height, 1, .92))
            path = args.output / f"{ordering}-{metric}"
            fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
            fig.savefig(path.with_suffix(".png"), dpi=180, bbox_inches="tight")
            plt.close(fig)
    print(f"Figures written to {args.output}")


if __name__ == "__main__":
    main()
