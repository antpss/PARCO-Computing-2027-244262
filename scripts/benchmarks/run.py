"""Run sequential baselines and an OpenMP sweep; keep every sample and configuration."""
import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def inspect(command):
    try:
        result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=15)
        return {"command": command, "returncode": result.returncode,
                "stdout": result.stdout, "stderr": result.stderr}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"command": command, "error": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graphs", type=Path, nargs="+")
    parser.add_argument("--binary", type=Path, default=ROOT / "build/triangle_count")
    parser.add_argument("--threads", type=int, nargs="+", required=True)
    parser.add_argument("--schedules", nargs="+", default=["static", "dynamic:1", "dynamic:16", "guided:16"])
    parser.add_argument("--orderings", nargs="+", choices=["degree", "id"], default=["degree"])
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--batch", type=int, default=1, help="calls per sample for short kernels")
    parser.add_argument("--binding", choices=["close", "spread", "false"], default="close")
    parser.add_argument("--seed", type=int, default=244262)
    parser.add_argument("--output", type=Path, required=True, help="new directory, never overwritten")
    args = parser.parse_args()
    if args.repeat < 5 or args.warmup < 1 or args.batch < 1:
        parser.error("D1 requires at least five measured calls after warm-up")
    hostname = platform.node()
    if "hpc3-login" in hostname or (hostname.startswith("hpc3-") and not os.getenv("PBS_JOBID")):
        parser.error("run cluster benchmarks inside a PBS compute allocation")
    allowed = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 1))
    limits = [len(allowed)]
    for key in ("PBS_NCPUS", "NCPUS"):
        if os.getenv("PBS_JOBID") and os.getenv(key, "").isdigit():
            limits.append(int(os.environ[key]))
    if any(p < 1 or p > min(limits) for p in args.threads):
        parser.error(f"thread counts must be between 1 and {min(limits)} allocated/allowed CPUs")
    schedules = []
    for item in args.schedules:
        kind, separator, chunk = item.partition(":")
        if kind not in ("static", "dynamic", "guided") or (separator and (not chunk.isdigit() or int(chunk) < 1)):
            parser.error(f"invalid schedule: {item}")
        schedules.append((kind, int(chunk) if separator else (0 if kind == "static" else 1)))
    binary = args.binary.resolve(strict=True)
    graphs = [path.resolve(strict=True) for path in args.graphs]
    if len(set(graphs)) != len(graphs):
        parser.error("duplicate graph paths")
    env = dict(os.environ, OMP_DYNAMIC="FALSE", OMP_PLACES="cores", OMP_PROC_BIND=args.binding)
    revision = inspect(["git", "rev-parse", "HEAD"])
    status = inspect(["git", "status", "--porcelain", "--untracked-files=normal"])
    diff = inspect(["git", "diff", "HEAD", "--binary"])
    build_file = Path(str(binary) + ".build.txt")
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "hostname": hostname,
        "platform": platform.platform(), "python": sys.version, "argv": sys.argv,
        "revision": revision, "git_status": status, "git_diff": diff,
        "binary": str(binary), "binary_sha256": digest(binary),
        "build_command": build_file.read_text() if build_file.exists() else "unknown; record flags before report measurements",
        "allowed_cpus": allowed, "thread_limit": min(limits),
        "environment": {k: v for k, v in env.items() if k.startswith("OMP_") or k in ("PBS_JOBID", "PBS_NCPUS", "NCPUS")},
        "lscpu": inspect(["lscpu"]), "numa": inspect(["numactl", "--hardware"]),
        "compiler": inspect(["gcc", "--version"]), "seed": args.seed,
        "timing_scope": "counting call including OpenMP team entry/exit, scheduling and standard sum reduction",
        "preprocessing_policy": "serial loader/build; OS default allocation; no NUMA redistribution",
        "statistics": "median; p90 nearest rank ceil(0.9*n); samples in execution order",
        "batch": args.batch,
        "graphs": [{"path": str(g), "sha256": digest(g)} for g in graphs],
        "report_ready_revision": revision.get("returncode") == 0 and status.get("returncode") == 0 and not status.get("stdout"),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifest = json.loads((ROOT / "scripts/datasets/manifest.json").read_text())
    published = {entry["name"]: entry for entry in manifest}
    provenance_path = ROOT / "data/provenance.json"
    provenance = json.loads(provenance_path.read_text()) if provenance_path.exists() else {}
    (args.output / "dataset_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    rng = random.Random(args.seed)
    with (args.output / "samples.jsonl").open("x") as output:
        for graph in graphs:
            graph_signature = None
            configurations = []
            for ordering, kernel in itertools.product(args.orderings, ("merge", "binary")):
                configurations.append(("serial", kernel, ordering, 1, "static", 0))
                for threads, (schedule, chunk) in itertools.product(sorted(set(args.threads)), sorted(set(schedules))):
                    configurations.append(("omp", kernel, ordering, threads, schedule, chunk))
            rng.shuffle(configurations)  # Avoid always favoring one kernel with run order.
            expected = None
            graph_hash = digest(graph)
            if graph.stem in provenance and provenance[graph.stem]["prepared_sha256"] == graph_hash:
                expected = published.get(graph.stem, {}).get("published_triangles")
            for mode, kernel, ordering, threads, schedule, chunk in configurations:
                command = [str(binary), str(graph), "--mode", mode, "--kernel", kernel,
                           "--ordering", ordering, "--threads", str(threads), "--schedule", schedule,
                           "--chunk", str(chunk), "--repeat", str(args.repeat), "--warmup", str(args.warmup),
                           "--batch", str(args.batch), "--json"]
                run = subprocess.run(command, text=True, capture_output=True, env=env)
                if run.returncode:
                    (args.output / "failure.json").write_text(json.dumps({"command": command, "stdout": run.stdout, "stderr": run.stderr}, indent=2))
                    raise SystemExit(f"configuration failed; see {args.output / 'failure.json'}")
                result = json.loads(run.stdout)
                signature = (result["vertices"], result["edges"], result["triangles"])
                if expected is not None and result["triangles"] != expected:
                    raise SystemExit(f"triangle count disagreement for {graph}: {result['triangles']} != {expected}")
                if result["actual_threads"] != threads:
                    raise SystemExit("requested/actual team size mismatch")
                expected = result["triangles"]
                if graph_signature is not None and signature != graph_signature:
                    raise SystemExit("graph statistics changed between configurations")
                graph_signature = signature
                output.write(json.dumps({"graph": str(graph), "input_sha256": graph_hash,
                                         "command": command, "stderr": run.stderr, "result": result}) + "\n")
                output.flush()
                print(f"{graph.name} {mode} {kernel} {ordering} P={threads} {schedule},{chunk}: {result['median_seconds']:.6g} s", flush=True)
    if digest(binary) != metadata["binary_sha256"] or any(digest(Path(g["path"])) != g["sha256"] for g in metadata["graphs"]):
        raise SystemExit("binary or input changed during experiment; discard this run")
    (args.output / "COMPLETE").write_text(datetime.now(timezone.utc).isoformat() + "\n")


if __name__ == "__main__":
    main()
