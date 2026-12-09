# Parallel Triangle Counting with OpenMP — Deliverable 1

**Course:** Introduction to Parallel Computing (A.Y. 2026/2027), University of Trento  
**Author:** Antonio Possemato (ID: 244262)

Exact triangle counting in simple undirected graphs using rank-oriented Compressed Sparse Row (CSR) storage and shared-memory OpenMP parallelization.

---

## Project Layout

| Path | Purpose |
| --- | --- |
| `include/triangle_count.h` | Shared CSR/options data structures (`Edge`, `Graph`, `Options`) and module API |
| `src/io.c` | Buffered edge-list parser, CLI option validation, and text/JSON statistics writer |
| `src/graph.c` | Vertex compaction, linear-time radix deduplication, `(degree, id)` rank permutation, and $O(n+m)$ transpose-sorted CSR builder |
| `src/kernels.c` | Serial and OpenMP triangle-counting kernels (`merge` and `binary` with suffix slicing, $O(1)$ range pruning, and monotonic lower-bound search) |
| `src/main.c` | OpenMP runtime setup, separated phase timers (`read`, `preprocess`, warm-up + measured `count`), and team-size/determinism checks |
| `tests/` | 112-graph brute-force oracle suite (`test_triangle_count.py`), pipeline integration check (`test_workflow.py`), and `fixtures/` |
| `scripts/datasets/` | `manifest.json`, `fetch.py` (SHA-256 provenance), and `validate.py` (ground-truth checker) |
| `scripts/benchmarks/` | `run.py` (randomized configuration runner with metadata capture) and `summarize.py` (median/p90 CSV aggregator) |
| `scripts/plots/` | `scaling.py` (diagnostic runtime/speedup plots) and `report.py` (2×3 IEEE report scaling figure) |
| `jobs/benchmark.pbs` | Topology-aware 64-core PBS batch script for UniTN `hpc3` (`shortCPUQ`, `GCC/13.3.0`) |
| `results/` | Raw JSONL timing samples + metadata (`results/raw/`) and derived CSV summaries (`results/summary/`) |
| `report/` | IEEEtran LaTeX report (`possemato-244262-D1.tex`), `references.bib`, `figures/`, and compiled PDF |

---

## Build, Test, and Local Usage

Requirements: `gcc` with OpenMP (`-fopenmp`), `make`, and `python3` (3.8+; standard library for tests/benchmarks, `matplotlib` for plotting).

```bash
make              # Optimized release binary (-O3 -march=native -flto -std=c11 -fopenmp) -> build/triangle_count
make test         # Run 112-graph oracle test suite + benchmark-to-summary integration check
make test-asan    # Run oracle test suite under AddressSanitizer + UndefinedBehaviorSanitizer
make clean
```

Quick run on the tracked fixture:

```bash
./build/triangle_count tests/fixtures/two_triangles.edges
# vertices=4 edges=5 triangles=2

./build/triangle_count tests/fixtures/two_triangles.edges \
  --mode omp --threads 2 --ordering degree --kernel merge \
  --schedule dynamic --chunk 16 --warmup 2 --repeat 10 --json
```

---

## Datasets (Stanford SNAP)

Configured in `scripts/datasets/manifest.json` (downloaded into Git-ignored `data/raw/` and decompressed into `data/processed/`, with SHA-256 checksums recorded in `data/provenance.json`):

| Dataset | Topology | Published Vertices | Cleaned Undirected Edges | Exact Triangles |
| --- | --- | ---: | ---: | ---: |
| `ca-HepTh` | Physics collaboration | 9,877 | 25,973 | 28,339 |
| `ego-Facebook` | Social ego-networks | 4,039 | 88,234 | 1,612,010 |
| `ca-AstroPh` | Astrophysics collaboration | 18,772 | 198,050 | 1,351,441 |
| `com-DBLP` | Co-authorship network | 317,080 | 1,049,866 | 2,224,385 |
| `roadNet-PA` | Planar road network ($d_{\max}=9$) | 1,088,092 | 1,541,898 | 67,150 |
| `com-LiveJournal` | Large social network | 3,997,962 | 34,681,189 | 177,820,130 |

Fetch and decompress all six datasets (on a machine/login node with network access):

```bash
python3 scripts/datasets/fetch.py
```

---

## Cluster Benchmark & Reproduction (`hpc3`)

1. **On the cluster login node** (from a clean committed checkout after `python3 scripts/datasets/fetch.py`):
   ```bash
   qsub jobs/benchmark.pbs
   ```
   `jobs/benchmark.pbs` requests `select=1:ncpus=64:ompthreads=64:mem=16gb` (`walltime=03:30:00`) in `shortCPUQ`, loads `GCC/13.3.0`, inspects actual allocated physical cores and NUMA layout, runs `make -B && make test`, and executes 2 warm-ups + 15 measured repetitions across all 6 SNAP datasets, both kernels (`merge`, `binary`), `static` and `dynamic,16` schedules, and thread counts `1, 2, 4, 8, 16, 24, 32, 48, 64` (capped to the allocation's physical cores).

2. **Generate summary CSV and figures locally** (replace `<JOBID>` with the PBS job number):
   ```bash
   python3 scripts/benchmarks/summarize.py results/raw/benchmark-<JOBID> \
     --output results/summary/benchmark-<JOBID>.csv
   python3 scripts/plots/scaling.py results/summary/benchmark-<JOBID>.csv \
     --output plots/benchmark-<JOBID>
   python3 scripts/plots/report.py results/summary/benchmark-<JOBID>.csv \
     --output report/figures
   ```
