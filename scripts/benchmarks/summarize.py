"""Recompute median/p90 from raw samples and compare named sequential baselines."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def summarize(directory):
    if not (directory / "COMPLETE").exists():
        raise ValueError("experiment is incomplete; inspect logs before summarizing")
    records = [json.loads(line) for line in (directory / "samples.jsonl").read_text().splitlines()]
    baselines = {}
    best_serial = {}
    for row in records:
        result = row["result"]
        samples = result["count_seconds"]
        if len(samples) < 5 or any(not math.isfinite(t) or t <= 0 for t in samples):
            raise ValueError("need >=5 finite positive counting times")
        result["median_seconds"] = statistics.median(samples)
        result["p90_seconds"] = sorted(samples)[math.ceil(.9*len(samples)) - 1]
        key = (row["graph"], row["input_sha256"], result["ordering"])
        if result["mode"] == "serial":
            kernel_key = (*key, result["kernel"])
            if kernel_key in baselines:
                raise ValueError("duplicate sequential baseline")
            baselines[kernel_key] = result["median_seconds"]
            best_serial[key] = min(best_serial.get(key, math.inf), result["median_seconds"])
    summary = []
    for row in records:
        result = row["result"]
        key = (row["graph"], row["input_sha256"], result["ordering"])
        baseline = baselines[(*key, result["kernel"])]
        speedup = baseline / result["median_seconds"]
        summary.append({
            "graph": row["graph"], "input_sha256": row["input_sha256"],
            **{name: result[name] for name in ("vertices", "edges", "triangles", "mode", "kernel", "ordering", "threads", "schedule", "chunk", "repeat", "warmup", "batch", "read_seconds", "preprocess_seconds", "median_seconds", "p90_seconds")},
            "matching_serial_seconds": baseline,
            "speedup_vs_matching_serial": speedup,
            "efficiency_vs_matching_serial": speedup / result["threads"],
            "best_serial_seconds": best_serial[key],
            "speedup_vs_best_serial": best_serial[key] / result["median_seconds"],
            **result["graph_stats"],
        })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = summarize(args.experiment)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} configurations to {args.output}")


if __name__ == "__main__":
    main()
