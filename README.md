# GPU Negative-Cycle Local Search for Multivariate Microaggregation

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.5+](https://img.shields.io/badge/PyTorch-2.5+-ee4c2c.svg)](https://pytorch.org/)

Implementation, standalone offline lower-bound solver, benchmark datasets, regression tests, and empirical results for:

> **GPU Negative-Cycle Local Search for Multivariate Microaggregation**  
> *Reza Mortazavi* (School of Engineering, Damghan University, Damghan, Iran)

---

## Overview

- **Batched GPU Negative-Cycle Search ($L \le 8$):** Models coordinated multi-record exchanges across clusters as negative-cost cycles on a directed replacement graph and screens cycles up to length $L = 8$ in memory-bounded, row-blocked GPU min-plus batches.
- **Exact Four-Cycle Revisit Correction:** Accounts for centroid interaction whenever a four-cycle visits a cluster twice; across all 24 benchmark runs, the cross-term rejects **40,998 of 51,841** revisiting candidates (**79.1%**) as false improvements, while MWIS selects **154** of the **10,843** truly improving candidates (**28.7%** of four-cycle SSE gain).
- **Hybrid CPU--GPU Matheuristic:** Combines GPU cycle screening and small-union exhaustive pairwise splits ($N \le 14$) with capacitated min-cost flow reassignment, persistent-pool column generation with reduced-cost variable fixing, deterministic parallel CPLEX set-partitioning recombination, and exact 1D Hansen--Mukherjee DP re-polishing.
- **Benchmark Performance:** On Tarragona, Census, and EIA ($k \in \{3, \dots, 10\}$), a single deterministic `full` run improves the best published upper bound on **20 of 24** instances at printed two-decimal precision (tying on Census $k=3$ and EIA $k=3$, for **22 of 24** matching or improving; never more than **0.81%** above the best published bound) and reduces information loss by **6.02%–56.02%** relative to same-machine MDAV.
- **Offline Lower Bounds:** A standalone column-generation engine (`lb.py`) combining nested-prefix branch-and-bound pricing with a subset-averaging Lagrangian inequality computes new tolerance-qualified numerical lower bounds for **16 of 18** instances lacking published CG+cuts bounds. Under the strongest available lower bound, **14 of 24** optimality gaps are below **5%** (`0.15%–4.71%`, including **5 below 1%**).
- **End-to-End GPU Acceleration:** On the six timed cases ($k \in \{3, 10\}$, 3600 s cap) against a 24-core Intel i9-13900K, GPU execution yields **1.46×–3.22×** end-to-end speedup on Tarragona/Census and **14.25×** ($k=3$) to **≥13.50×** ($k=10$, CPU capped at 3600 s) on EIA (**18.73×–≥22.21×** in Step B cycle search). Isolated single-pass kernel speedups reach up to **102×** ($n \le 32{,}768$), and `float16` screening measured at $n \le 4{,}096$ maintains **99.77%–100.00%** recall.

---

## Key Figures

### Optimality Gaps and Lower-Bound Improvement ($k \in \{3, \dots, 10\}$)
![Optimality gap trends across Tarragona, Census, and EIA](figures/gap_trend.png)

### Ablation Speedup vs. Information-Loss Trade-Offs (All 24 Instances)
![Ablation trade-off plot comparing full against no_cg, no_pairwise, and no_high_order](figures/tradeoff_plot.png)

### Isolated CPU vs. GPU Kernel Scaling ($n \le 32{,}768$)
![Isolated GPU/CPU kernel speedups on synthetic benchmarks up to n=32,768](figures/scaling_speedup.png)

---

## Benchmark Summary (`full` Configuration)

Comparisons with printed two-decimal published upper bounds use two-decimal precision, while our information loss is reported to four decimals for reproducibility. **Bold** improves the best published upper bound at two-decimal precision (**20 of 24**); `‡` marks a two-decimal tie (`Census k=3` and `EIA k=3`; **22 of 24** matching or improving). Lower-bound sources: `Lit. CG+cuts` = Aloise et al. (2014); `New CG (e)` = standalone nested B&B pricing completed at $\tau = -10^{-4}$; `New CG (l)` = partial-convergence Lagrangian bound; `Analytic floor` = $\max(\text{LB}_{k\text{NN}}, \text{LB}_{\text{IDLB}})$.

| Dataset | $n$ | $d$ | $k$ | MDAV (Ours) | Best Pub. UB | **Proposed Full (IL %)** | Best LB (%) | LB Source | Gap (%) | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **Tarragona** | 834 | 13 | 3 | 16.93 | 14.46 | 14.4683 | 14.436 | Lit. CG+cuts | 0.22% | 23.2 |
|  |  |  | 4 | 19.55 | 17.75 | **17.0816** | 17.043 | New CG (e) | 0.23% | 45.2 |
|  |  |  | 5 | 22.46 | 20.16 | 20.3226 | 20.138 | Lit. CG+cuts | 0.92% | 61.8 |
|  |  |  | 6 | 26.33 | 24.65 | **23.6236** | 23.121 | New CG (e) | 2.17% | 46.2 |
|  |  |  | 7 | 27.52 | 27.52 | **25.8618** | 25.416 | New CG (e) | 1.76% | 48.5 |
|  |  |  | 8 | 29.69 | 29.41 | **27.2845** | 25.138 | New CG (l) | 8.54% | 65.6 |
|  |  |  | 9 | 31.21 | 30.78 | **28.9229** | 20.677 | New CG (l) | 39.88% | 74.6 |
|  |  |  | 10 | 33.19 | 30.31 | **30.1390** | 10.607 | Analytic floor | 184.15% | 66.0 |
| **Census** | 1080 | 13 | 3 | 5.69 | 4.67 | 4.6689‡ | 4.662 | Lit. CG+cuts | 0.15% | 18.0 |
|  |  |  | 4 | 7.49 | 6.78 | **6.0297** | 6.002 | New CG (e) | 0.47% | 37.6 |
|  |  |  | 5 | 9.09 | 7.36 | **7.3126** | 7.222 | Lit. CG+cuts | 1.25% | 82.7 |
|  |  |  | 6 | 10.37 | 9.49 | **8.4347** | 8.182 | New CG (e) | 3.09% | 80.8 |
|  |  |  | 7 | 11.60 | 10.79 | **9.3552** | 9.025 | New CG (e) | 3.66% | 48.7 |
|  |  |  | 8 | 12.39 | 11.92 | **10.2686** | 9.179 | New CG (l) | 11.87% | 79.3 |
|  |  |  | 9 | 13.29 | 12.73 | **10.9075** | 8.786 | New CG (l) | 24.15% | 65.2 |
|  |  |  | 10 | 14.16 | 11.93 | **11.6891** | 7.637 | New CG (l) | 53.05% | 122.5 |
| **EIA** | 4092 | 11 | 3 | 0.48 | 0.35 | 0.3518‡ | 0.344 | Lit. CG+cuts | 2.27% | 200.9 |
|  |  |  | 4 | 0.67 | 0.51 | **0.4839** | 0.470 | New CG (e) | 2.92% | 180.5 |
|  |  |  | 5 | 1.67 | 0.75 | **0.7330** | 0.700 | Lit. CG+cuts | 4.71% | 235.5 |
|  |  |  | 6 | 1.31 | 1.00 | **0.9038** | 0.877 | New CG (e) | 3.06% | 198.3 |
|  |  |  | 7 | 2.17 | 1.67 | **1.4816** | 1.153 | New CG (e) | 28.54% | 374.0 |
|  |  |  | 8 | 2.87 | 1.84 | **1.6016** | 1.413 | New CG (e) | 13.35% | 178.6 |
|  |  |  | 9 | 3.18 | 1.93 | **1.8400** | 0.850 | New CG (l) | 116.52% | 264.3 |
|  |  |  | 10 | 3.84 | 2.05 | **1.9694** | 0.670 | Analytic floor | 193.79% | 267.7 |

Complete JSON/CSV outputs for all 96 ablation runs, 24 joint fast-mode runs ($L \le 4$, no CG/ILP), repeatability checks, multi-start $B$-sensitivity sweeps, CPU vs. GPU benchmarks, kernel scaling measurements, and `float16` accuracy tests are provided in [`results/`](results/).

---

## Repository Structure

```text
├── optimal.py                 # Core GPU negative-cycle matheuristic solver
├── lb.py                      # Standalone offline lower-bound engine (nested B&B CG, k-NN, IDLB)
├── run_experiment.py          # Benchmark driver over datasets x k x ablations
├── verify_partitions.py       # Independent partition auditor (k <= |C| <= 2k-1, exact SSE/IL%)
├── generate_report_script.py  # Helper for formatting run_report.csv outputs
├── modal_app.py               # Optional cloud GPU runner (Modal)
├── requirements.txt           # Python dependencies
├── LICENSE                    # MIT License
│
├── data/                      # Standard CASC benchmark datasets
│   ├── Tarragona.csv          # n=834,  d=13
│   ├── census.csv             # n=1080, d=13
│   └── EIA.csv                # n=4092, d=11
│
├── results/                   # Benchmark JSON and CSV outputs
│   ├── results_deterministic.json       # All 96 ablation runs (3 datasets x 8 k x 4 ablations)
│   ├── valid_bounds.json                # Tolerance-qualified numerical CG + analytic/published bounds
│   ├── fast_joint_24.json               # Joint fast mode (L <= 4, no CG/ILP) across all 24 cases
│   ├── cpu_vs_gpu_tc.json, cpu_vs_gpu_eia.json  # End-to-end 24-core CPU vs. RTX 4070 Ti GPU runs
│   ├── determinism_repeat_check.json    # Same-device repeatability SHA-256 hash verification
│   ├── tarragona_B_sensitivity.json, census_B_sensitivity.json  # Multi-start B in {1, 10, 50}
│   ├── mdav_same_machine_timings.json   # Same-machine MDAV reference timings and IL
│   ├── fp16_accuracy.json               # float16 vs. float32 cycle-screening recall & precision
│   ├── results_scaling.csv              # Isolated CPU-GPU kernel scaling up to n=32,768
│   └── integrated_results.csv           # Flattened 96-row summary table
│
├── figures/                   # Summary figures
│   ├── gap_trend.png
│   ├── tradeoff_plot.png
│   └── scaling_speedup.png
│
└── tests/                     # Unit and regression tests (pytest)
    ├── test_solver_regression.py      # 4-cycle correction, deduplication, persistent RMP, LB guards
    ├── test_pairwise_batch_solver.py  # GPU pairwise batch solver
    ├── test_dp_orderings.py           # Dynamic-programming ordering
    ├── test_dp_bugs.py                # DP indexing regression checks
    ├── test_heuristics.py             # Heuristic comparison
    ├── test_split.py                  # Array partitioning utilities
    └── test_sse.py                    # SSE consistency
```

Ablation modes: `full` ($L \le 8$, all steps active), `no_cg` (Step D column generation and set-partitioning ILP disabled), `no_pairwise` (Step C pairwise refinement disabled), and `no_high_order` (higher-order cycles $L > 4$ and cluster-level fallback disabled).

---

## Quickstart & Usage

### Prerequisites
- **Python 3.10+**, **PyTorch 2.5+** (CUDA-enabled GPU recommended)
- **NumPy**, **SciPy**, **Numba** (`pip install -r requirements.txt`)
- **IBM ILOG CPLEX 22.2** (`cplex` / `docplex`, recommended for incremental warm-started LPs and deterministic parallel set-partitioning ILPs; SciPy/HiGHS is supported as a fallback)

### Setup
```bash
git clone https://github.com/ir1979/Optimal-Microaggregation-Matheuristic.git
cd Optimal-Microaggregation-Matheuristic
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Run a Single Instance
```bash
python optimal.py --csv data/Tarragona.csv --k 5 --ablation full --time_limit 3600 \
    --output_labels_csv labels_tarragona_k5.csv --output_json tarragona_k5.json
```

### Compute Standalone Offline Lower Bounds
```bash
python lb.py --csv data/Tarragona.csv -k 5 --cg-iters 40 --time-limit 600
```

### Run the Full Benchmark Suite & Tests
```bash
# All 3 datasets x k=3..10 x 4 ablations (3600 s per-run cap)
python run_experiment.py --time-limit 3600

# Verify partition feasibility and exact SSE/IL%
python verify_partitions.py --dataset Tarragona --k 5 --labels labels_tarragona_k5.csv

# Run unit and regression tests
pytest tests/
```

---

## Citation

```bibtex
@misc{mortazavi2026gpu,
  title={GPU Negative-Cycle Local Search for Multivariate Microaggregation},
  author={Mortazavi, Reza},
  year={2026},
  howpublished={\url{https://github.com/ir1979/Optimal-Microaggregation-Matheuristic}}
}
```

---

## License

This project is licensed under the [MIT License](LICENSE).
