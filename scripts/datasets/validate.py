"""Check both kernels/orderings on prepared SNAP inputs against published counts.

This is a correctness check, not a performance experiment. On the cluster it
must run inside an allocated compute job, like the counting executable itself.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    checksum = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/triangle_count")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    hostname = platform.node()
    if "hpc3-login" in hostname or (hostname.startswith("hpc3-") and not os.getenv("PBS_JOBID")):
        parser.error("cluster validation requires an allocated compute node")
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    limits = [available]
    for key in ("PBS_NCPUS", "NCPUS"):
        if os.getenv("PBS_JOBID") and os.getenv(key, "").isdigit():
            limits.append(int(os.environ[key]))
    if args.threads < 1 or args.threads > min(limits):
        parser.error("requested threads exceed allowed/allocated CPUs")
    if args.output.exists():
        parser.error("output already exists")
    manifest = json.loads(Path(__file__).with_name("manifest.json").read_text())
    provenance = json.loads((ROOT / "data/provenance.json").read_text())
    binary = args.binary.resolve(strict=True)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    report = {"purpose": "local correctness validation; no performance conclusions",
              "created_utc": datetime.now(timezone.utc).isoformat(), "hostname": hostname,
              "revision": revision.stdout.strip(), "git_status": status.stdout,
              "binary_sha256": sha256(binary), "datasets": []}
    for dataset in manifest:
        name = dataset["name"]
        source = provenance[name]
        graph = ROOT / source["prepared"]
        if sha256(graph) != source["prepared_sha256"]:
            raise SystemExit(f"{name}: input checksum mismatch")
        record = {"name": name, "input_sha256": source["prepared_sha256"],
                  "published": dataset, "configurations": []}
        signature = None
        for ordering, kernel, mode in itertools.product(("degree", "id"), ("merge", "binary"), ("serial", "omp")):
            command = [str(binary), str(graph), "--ordering", ordering, "--kernel", kernel,
                       "--mode", mode, "--threads", str(args.threads if mode == "omp" else 1),
                       "--schedule", "dynamic", "--chunk", "16", "--json"]
            run = subprocess.run(command, capture_output=True, text=True, check=True,
                                 env=dict(os.environ, OMP_DYNAMIC="FALSE", OMP_PROC_BIND="FALSE"))
            result = json.loads(run.stdout)
            observed = (result["vertices"], result["edges"], result["triangles"])
            if result["triangles"] != dataset["published_triangles"] or (signature and signature != observed):
                raise SystemExit(f"{name}: count/graph disagreement for {mode}/{kernel}/{ordering}")
            signature = observed
            record["configurations"].append({"mode": mode, "kernel": kernel, "ordering": ordering,
                                              "actual_threads": result["actual_threads"],
                                              "vertices": result["vertices"], "edges": result["edges"],
                                              "triangles": result["triangles"], "graph_stats": result["graph_stats"]})
        report["datasets"].append(record)
        print(f"{name}: vertices={signature[0]} cleaned_edges={signature[1]} triangles={signature[2]}; all 8 configurations agree", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        output.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
