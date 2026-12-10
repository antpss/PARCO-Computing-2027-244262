# Parallel Triangle Counting with OpenMP: Deliverable 1

**Course:** Introduction to Parallel Computing (A.Y. 2026/2027), University of Trento  
**Author:** Antonio Possemato (ID: 244262)

## Build and test

Requires GCC with OpenMP support, `make`, and Python 3.8+ (`matplotlib` only for plotting).

```bash
make              # gcc -Iinclude -O3 -march=native -flto -std=c11 -Wall -Wextra -Wpedantic -fopenmp
make test         # 112 fixed/random correctenss graphs + benchmark/summary pipeline test
make test-asan    # correctness tests with AddressSanitizer and UBSan
make clean
```

## Run

Input files are plain-text edge lists (`u v` per line; blank lines and `#` comments are ignored). Self-loops and duplicate/reversed edges are removed during CSR construction.

```bash
./build/triangle_count tests/fixtures/two_triangles.edges

OMP_PLACES=cores OMP_PROC_BIND=close \
./build/triangle_count data/processed/com-DBLP.edges \
  --mode omp --threads 16 --kernel merge --ordering degree \
  --schedule dynamic --chunk 16 --warmup 2 --repeat 15 --json
```

Defaults: `--mode omp --kernel merge --ordering degree --schedule dynamic --chunk 64 --warmup 1 --repeat 5` (threads default to `omp_get_max_threads()`). Run `./build/triangle_count --help` for all options; batch thread counts and schedules can be changed in `jobs/benchmark.pbs` or via `scripts/benchmarks/run.py`.

## Datasets

Six undirected graphs from [SNAP](https://snap.stanford.edu/data/), listed in `scripts/datasets/manifest.json`. Download and decompress them into `data/raw/` and `data/processed/` (both git-ignored; SHA-256 hashes are tracked in `data/provenance.json`):

```bash
python3 scripts/datasets/fetch.py
```

| Graph | Vertices | Cleaned edges | Triangles |
| --- | ---: | ---: | ---: |
| `ca-HepTh` | 9,877 | 25,973 | 28,339 |
| `ego-Facebook` | 4,039 | 88,234 | 1,612,010 |
| `ca-AstroPh` | 18,772 | 198,050 | 1,351,441 |
| `com-DBLP` | 317,080 | 1,049,866 | 2,224,385 |
| `roadNet-PA` | 1,088,092 | 1,541,898 | 67,150 |
| `com-LiveJournal` | 3,997,962 | 34,681,189 | 177,820,130 |

## Cluster benchmarks (PBS)

From the repository root on the UniTN `hpc3` login node (after `fetch.py`):

```bash
qsub jobs/benchmark.pbs
qstat -u $USER
```

`jobs/benchmark.pbs` requests `select=1:ncpus=64:ompthreads=64:mem=16gb` (`shortCPUQ`, `GCC/13.3.0`), rebuilds and runs `make test` on the compute node, then runs both kernels (`merge`, `binary`), `static` and `dynamic,16` schedules, `OMP_PLACES=cores`, `OMP_PROC_BIND=close`, 2 warm-ups + 15 measured runs across `1, 2, 4, 8, 16, 24, 32, 48, 64` threads.

### Recorded run (`benchmark-740168`)

Run on `hpc3-c04-n05.unitn.it` (4× Intel Xeon Gold 5220 @ 2.20 GHz, 64 physical cores allocated, `GCC 13.3.0`, commit `0c036e7`). Full metrics (median, `p90`, speedup, efficiency, degree statistics, and I/O + CSR preprocessing times) are in `results/summary/benchmark-740168.csv`.
Median counting times for degree-ordered `merge` at 64 threads:

| Graph | Serial merge | Best 64T merge (schedule) | Speedup vs. serial merge |
| --- | ---: | ---: | ---: |
| `ca-HepTh` | 0.474 ms | 0.098 ms (`static`; 0.076 ms @ 48T) | 4.86× (6.25× @ 48T) |
| `ego-Facebook` | 10.499 ms | 0.448 ms (`dynamic,16`) | 23.44× |
| `ca-AstroPh` | 16.152 ms | 0.510 ms (`dynamic,16`) | 31.68× |
| `com-DBLP` | 25.886 ms | 1.665 ms (`dynamic,16`; 1.608 ms @ 48T) | 15.55× (16.10× @ 48T) |
| `roadNet-PA` | 13.078 ms | 0.526 ms (`static`) | 24.89× |
| `com-LiveJournal` | 5,634.853 ms | 140.225 ms (`dynamic,16`) | 40.18× |

## Regenerating summaries and plots

```bash
python3 scripts/benchmarks/summarize.py results/raw/benchmark-740168 \
  --output results/summary/benchmark-740168.csv
python3 scripts/plots/scaling.py results/summary/benchmark-740168.csv \
  --output plots/benchmark-740168
python3 scripts/plots/report.py results/summary/benchmark-740168.csv \
  --output report/figures
```

## Repo layout

```text
include/            triangle_count.h
src/                io.c  graph.c  kernels.c  main.c
tests/              test_triangle_count.py  test_workflow.py  fixtures/
scripts/datasets/   manifest.json  fetch.py  validate.py
scripts/benchmarks/ run.py  summarize.py
scripts/plots/      scaling.py  report.py
jobs/               benchmark.pbs
data/               provenance.json  (raw/ and processed/ git-ignored)
results/            raw/benchmark-740168/  summary/benchmark-740168.csv
plots/              benchmark-740168/
report/             references.bib  figures/  (report PDF)
```


## AI usage

Google Antigravity (VS Code extension) with Gemini 4 Neon (medium thinking effort) was used for:
- SNAP datasets research,
- initial C/OpenMP code drafts and later debugging,
- writing Python utility scripts (dataset fetching, benchmark runner, CSV summary statistics, plotting, and test scripts),
- LaTeX formatting for the final report.

All code, algorithms and implementaion choices, cluster execution, result verification, final review and report writing were done by me.
