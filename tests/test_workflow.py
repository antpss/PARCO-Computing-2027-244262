"""Exercise the real benchmark-to-summary pipeline on a known tiny graph."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
binary = str(Path(sys.argv[1]).resolve())
available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 1
threads = str(min(2, available))
with tempfile.TemporaryDirectory() as directory:
    experiment, summary = Path(directory) / "run", Path(directory) / "summary.csv"
    subprocess.run([sys.executable, str(root / "scripts/benchmarks/run.py"),
                    str(root / "tests/fixtures/two_triangles.edges"), "--binary", binary,
                    "--threads", "1", threads, "--schedules", "static", "dynamic:1",
                    "--repeat", "5", "--batch", "1000", "--output", str(experiment)], check=True,
                   capture_output=True, text=True)
    subprocess.run([sys.executable, str(root / "scripts/benchmarks/summarize.py"),
                    str(experiment), "--output", str(summary)], check=True, capture_output=True)
    rows = list(csv.DictReader(summary.open()))
    assert len(rows) == 2 * (1 + len({1, int(threads)}) * 2)
    assert all(int(row["triangles"]) == 2 for row in rows)
    assert {row["kernel"] for row in rows} == {"merge", "binary"}
    assert all(float(row["p90_seconds"]) >= float(row["median_seconds"]) for row in rows)
    assert all(float(row["speedup_vs_matching_serial"]) == 1 for row in rows if row["mode"] == "serial")
    assert all(abs(float(row["efficiency_vs_matching_serial"]) * int(row["threads"]) -
                   float(row["speedup_vs_matching_serial"])) < 1e-12 for row in rows)
    metadata = json.loads((experiment / "metadata.json").read_text())
    assert len(metadata["binary_sha256"]) == 64
    assert metadata["environment"]["OMP_PLACES"] == "cores"
    for row in map(json.loads, (experiment / "samples.jsonl").read_text().splitlines()):
        assert len(row["input_sha256"]) == 64
        assert len(row["result"]["count_seconds"]) == 5
print("Passed: benchmark samples, configuration metadata, correctness checks and summary pipeline.")
