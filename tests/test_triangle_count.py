"""Compare the C program with an independent triple-enumeration oracle."""
import itertools
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile

binary = str(Path(sys.argv[1]).resolve())


env = dict(os.environ, OMP_DYNAMIC="FALSE", OMP_PROC_BIND="FALSE")
available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else 1
thread_counts = [p for p in (1, 2, 4) if p <= available]
parallel_threads = str(thread_counts[-1])


def run_program(path, options=()):
    return subprocess.run([binary, str(path), *options], text=True,
                          capture_output=True, check=True, env=env)


def check(edges, exhaustive=False):
    vertices = {v for edge in edges for v in edge}
    cleaned = {tuple(sorted((u, v))) for u, v in edges if u != v}
    expected = sum(
        (a, b) in cleaned and (a, c) in cleaned and (b, c) in cleaned
        for a, b, c in itertools.combinations(sorted(vertices), 3)
    )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "graph.edges"
        path.write_text("# Test graph\n\n" + "".join(f"{u} {v}\n" for u, v in edges))
        configurations = [()]
        for ordering, kernel in itertools.product(("id", "degree"), ("merge", "binary")):
            base = ("--ordering", ordering, "--kernel", kernel)
            configurations.append(base)
            configurations.append((*base, "--mode", "omp", "--threads", parallel_threads,
                                   "--schedule", "dynamic", "--chunk", "1"))
            if exhaustive:
                for threads, schedule in itertools.product(thread_counts, ("static", "guided")):
                    configurations.append((*base, "--mode", "omp", "--threads", str(threads),
                                           "--schedule", schedule, "--chunk", "2"))
        for options in configurations:
            run = run_program(path, options)
            actual = dict(field.split("=") for field in run.stdout.split())
            assert {k: int(v) for k, v in actual.items()} == {
                "vertices": len(vertices), "edges": len(cleaned), "triangles": expected
            }, (edges, options, run.stdout, expected)
        if exhaustive:
            result = json.loads(run_program(path, (
                "--mode", "omp", "--threads", parallel_threads, "--json",
                "--warmup", "1", "--repeat", "6")).stdout)
            assert result["triangles"] == expected
            assert result["actual_threads"] == int(parallel_threads)
            samples = sorted(result["count_seconds"])
            assert len(samples) == 6 and all(t >= 0 and math.isfinite(t) for t in samples)
            assert result["median_seconds"] == (samples[2] + samples[3]) / 2
            assert result["p90_seconds"] == samples[-1]  # ceil(.9 * 6) = 6
            degrees = [sum(v in e for e in cleaned) for v in vertices]
            assert result["graph_stats"]["degree_max"] == max(degrees, default=0)
            assert result["graph_stats"]["degree_mean"] == (2*len(cleaned)/len(vertices) if vertices else 0)


cases = [
    [], [(0, 0)], [(0, 1), (1, 2)],
    [(0, 1), (1, 2), (0, 2)],
    [(0, 1), (1, 2), (2, 3), (3, 0)],
    [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)],
    list(itertools.combinations(range(4), 2)),
    list(itertools.combinations(range(5), 2)),
    [(7, 10000000000), (10000000000, 2**64-1), (7, 2**64-1),
     (10000000000, 7), (7, 7), (7, 10000000000)],
    [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)],
    [(0, v) for v in range(1, 20)],  # High-degree vertex has smallest ID.
    list(itertools.product(range(5), range(10, 17))),  # No triangles; degree skew.
]
for case in cases:
    check(case, exhaustive=True)

rng = random.Random(244262)
for _ in range(100):
    ids = rng.sample(range(10000), rng.randrange(1, 13))
    edges = [pair for pair in itertools.combinations(ids, 2) if rng.random() < 0.4]
    edges += [(v, u) for u, v in edges[:3]]
    rng.shuffle(edges)
    check(edges)

with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "invalid.edges"
    for content in ["-1 2\n", "1\n", "1 2 3\n", "1x 2\n", "18446744073709551616 2\n"]:
        path.write_text(content)
        run = subprocess.run([binary, str(path)], capture_output=True, text=True)
        assert run.returncode != 0, content
    path.write_text("  # comment\n\n1\t2 # edge\n2 3\n1 3")
    run = subprocess.run([binary, str(path)], capture_output=True, text=True, check=True)
    assert "triangles=1" in run.stdout
    for options in [("--threads", "0"), ("--repeat", "0"), ("--warmup", "-1"),
                    ("--mode", "bad"), ("--ordering", "bad"), ("--kernel", "bad"),
                    ("--schedule", "bad"), ("--chunk", "-1"), ("--threads", "2147483648"),
                    ("--threads", "2"), ("--batch", "0"), ("--repeat",), ("--unknown", "1")]:
        run = subprocess.run([binary, str(path), *options], capture_output=True, text=True)
        assert run.returncode != 0, options
    path.write_text("".join(f"0 {v}\n" for v in range(1, 20)))
    by_id = json.loads(run_program(path, ("--ordering", "id", "--json")).stdout)
    by_degree = json.loads(run_program(path, ("--ordering", "degree", "--json")).stdout)
    assert by_id["graph_stats"]["forward_degree_max"] == 19
    assert by_degree["graph_stats"]["forward_degree_max"] == 1
    run = subprocess.run([binary, str(path), "--mode", "omp", "--threads", "2"],
                         env=dict(env, OMP_THREAD_LIMIT="1"), capture_output=True, text=True)
    assert run.returncode != 0 and "actual OpenMP team" in run.stderr

print("Passed: 12 fixed and 100 seeded random graphs; both orderings/kernels; "
      f"serial/OpenMP ({thread_counts} threads); schedules, timings and invalid inputs.")
