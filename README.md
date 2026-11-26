# Parallel Triangle Counting with OpenMP

**Introduction to Parallel Computing 2026/2027**  
**Antonio Possemato**

This project studies exact triangle counting in simple undirected graphs.
The goal of Deliverable 1 is to implement a sequential reference and an OpenMP
parallel version, compare a meaningful alternative, and evaluate performance
through strong-scaling experiments on the UniTN HPC cluster.

## Datasets
Downloaded files belong in `data/raw/`; prepared graphs belong in
`data/processed/`. Small correctness-test inputs belong in `tests/fixtures/`.

## Project structure

```text
.
├── src/                    # Source code
├── include/                # Header files
├── tests/
│   └── fixtures/            # Small graphs with known triangle counts
├── scripts/
│   ├── datasets/           # Download and preprocessing scripts
│   ├── benchmarks/         # Experiment runners
│   └── plots/              # Plotting scripts
├── jobs/                   # PBS job scripts
├── data/
│   ├── raw/                # Original datasets
│   └── processed/          # Prepared graphs
├── results/
│   ├── raw/                # Individual measurements and run metadata
│   └── summary/            # Aggregated statistics
├── plots/                  # Generated figures
├── report/                 # Report source and final PDF
└── README.md
```

## Requirements and execution environments

### Cluster
Benchmarks will run on allocated compute nodes of the UniTN HPC cluster.

- **Scheduler:** PBS.
- **Compiler:** `GCC/13.3.0`, with OpenMP enabled using `-fopenmp`.

## Build, test, and run
[PLACEHOLDER]

## Benchmarks and outputs
- `results/raw/`: individual timings, triangle counts, configurations, and code revision.
- `results/summary/`: aggregated timings and derived metrics.


## Plotting
Plotting scripts will read the recorded measurements and save figures in `plots/`.


## Report
The Deliverable 1 report will be stored in `report/`.

