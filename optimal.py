#!/usr/bin/env python3
"""
Author: Reza Mortazavi

================================================================================
OPTIMAL MICROAGGREGATION MATHEURISTIC FOR MULTIVARIATE DATA (SSE MINIMIZATION)
          optimal — publication-ready version with ablation flags & JSON output
================================================================================

ABBREVIATIONS AND SHORTHAND TERMS USED:

The table below collects the main abbreviations, technical shorthand, and notation used throughout the documentation and implementation.

| Term | Simple meaning | Role in the code |
| --- | --- | --- |
| SSE | Sum of Squared Errors | The primary objective to minimize; it measures cluster compactness. |
| IL | Information Loss | A quality metric reported alongside SSE for comparing partitions. |
| DP | Dynamic Programming | Used for the exact 1D Hansen-Mukherjee refinement step. |
| ILP | Integer Linear Programming | Used for the exact global partitioning model solved with CPLEX/docplex. |
| RMP | Restricted Master Problem | The master LP model inside the column-generation procedure. |
| CG | Column Generation | The global recombination framework that generates and selects promising clusters. |
| GPU | Graphics Processing Unit | Accelerates local-search, cycle detection, and matrix-based computations. |
| CPU | Central Processing Unit | Used for validation, fallback checks, and exact verification. |
| NN | Nearest Neighbor | Drives greedy path construction and local-neighborhood search logic. |
| NPN | Nearest-neighbor path initialization | The initialization heuristic that builds an initial partition from a greedy path. |
| D^2 | Squared-distance matrix | Stores pairwise squared distances used for nearest-neighbor and initialization steps. |
| APSP | All-Pairs Shortest Path | The dense graph-search method used for exact cycle detection over the cluster graph. |
| TSP | Traveling Salesman Problem | The ordering idea behind the greedy nearest-neighbor path used before 1D refinement. |
| SPFA | Shortest Path Faster Algorithm | An optional shortest-path method used for move-graph negative-cycle search. |
| MWIS | Maximum Weight Independent Set | Used to select a set of compatible negative cycles to apply together. |
| CPLEX | IBM CPLEX optimizer | The solver used for ILP/MIP models. |
| LP | Linear Program | The relaxed optimization model used in the master problem or flow-based steps. |
| MIP | Mixed Integer Program | A broader optimization class that includes the ILP model; used in solver contexts. |
| MIP-start | Mixed-integer start | An initial incumbent solution passed to CPLEX to speed up optimization. |
| VRAM | Video Random-Access Memory | The GPU memory budget that limits the size of tensor-based search operations. |
| MDAV | Maximum Distance to Average Vector | A baseline heuristic used for comparison with the proposed method. |
| W | Exchange graph matrix | The cluster-level cost matrix used in cycle-search logic. |
| W_rec | Record-level exchange cost matrix | The point-level cost matrix used for exact record swaps and cycle evaluation. |
| D_gpu / D_cpu | GPU/CPU distance matrices | Precomputed pairwise distance matrices reused throughout the run. |
| k | Minimum cluster size | Enforces the k-anonymity constraint so each cluster has at least k points. |
| kmax | Maximum cluster size | Provides an upper bound on allowed cluster size. |
| L | Cycle length / order | The length of the exchange cycle being searched (for example, 2, 3, 4, or more). |

AIM:
Find an optimal k-partition of n multivariate data points that minimizes the Sum
of Squared Errors (SSE), satisfying the k-anonymity constraint (each cluster size >= k).
This is achieved using a hybrid matheuristic combining GPU local search, Column
Generation (RMP + Local Search Pricing), Exact CPLEX Integer Linear Programming (ILP)
partitioning, and exact 1D Hansen-Mukherjee Dynamic Programming (DP).

MATHEURISTIC ARCHITECTURE:
The optimization runs in rounds. Each round consists of three primary phases:

--------------------------------------------------------------------------------
Phase A: GPU Local Search (Cycle Cancellation & Pairwise Consistency)
--------------------------------------------------------------------------------
- Purpose: Search the local neighborhood of the current partition to find improving
  re-assignments of records.
- Mechanisms:
  1. Low-order cycles (L <= 4): Explicitly evaluated via fast GPU routines.
  2. Pairwise consistency: Runs nearest-neighbor based cluster-pair merges and
     optimal 2-partitioning. Uses 'active_groups' to prune search space (skips pairs
     where both clusters have been unmodified).
  3. Dense Exact Cycle Search (APSP Min-Plus): For L > 4 up to max_dense_cycle_len,
     we construct a dense cluster graph W and iteratively compute All-Pairs Shortest
     Paths (APSP) using GPU-parallelized Min-Plus multiplication.
     - Active-Group Filtering: Starts paths only from clusters in 'active_groups',
       drastically reducing computation.
     - VRAM-Safe Chunking: Columns are processed in chunks of 16, keeping peak
       VRAM allocation under ~700MB to avoid swapping.
     - Path Reconstruction: Predecessor pointers are tracked to build the paths.
       Cycles containing duplicate groups (non-simple cycles) are ignored.
  4. Spatial Move Graph Fallback: If no negative cycles are found, we run move graph
     heuristics on close spatial neighbors.

--------------------------------------------------------------------------------
Phase B: Column Generation & CPLEX ILP Partitioning
--------------------------------------------------------------------------------
- Purpose: Globally recombine existing clusters and new generated columns to form
  an optimal disjoint partition.
- Pricing Subproblem: Solves a local search pricing problem to identify columns
  (subsets of records) with negative reduced costs with respect to the dual values
  of the Restricted Master Problem (RMP).
- ILP Model: Formulates an exact Set Partitioning model (using docplex/CPLEX) with
  strict integer partitioning constraints (Sum of variables = 1.0 per record) to
  guarantee that no clusters overlap and every record is exactly assigned, eliminating
  any illegal k-anonymity violations.

--------------------------------------------------------------------------------
Phase C: Hansen-Mukherjee Dynamic Programming Refinement
--------------------------------------------------------------------------------
- Purpose: Refine the partition by sorting cluster centroids along a 1D space (using
  a Greedy Nearest Neighbor TSP approximation), sorting records along the path, and
  running the exact Hansen-Mukherjee DP. This is guaranteed to find the optimal
  partition preserving the sorted 1D order.

--------------------------------------------------------------------------------
VERIFICATION & ROBUSTNESS:
- CPU Verification: At the start and end of every round, the GPU-computed SSE/IL bounds
  are validated against a strict CPU partition evaluation to catch arithmetic/rounding bugs.
- Resume/Interrupt: Listens for Ctrl+C (KeyboardInterrupt) to gracefully save the current
  best labels to best_labels_*.npy. Upon resuming, verifies shape integrity and minimum
  cluster size constraints (size >= k) before applying the state, restarting from scratch
  if a violation is detected.

================================================================================
PIPELINE MAP (read this to trace main(); the doc above is condensed):
================================================================================
The optimizer runs `max_refine_rounds` ROUNDS.  Each round is an INNER LOOP of six
ordered stages; `continue` re-enters the inner loop after any stage improves the
incumbent, so a round keeps applying stages until none improve (then `break`).

  INIT  Multi-start NPN (greedy NN path on D^2) + exact 1D Hansen-Mukherjee DP
        -> a valid [k,kmax] initial partition.  (once, before the round loop)

  A. FLOW REASSIGNMENT     min-cost network-flow re-optimization of membership
                              (Lloyd-style, GPU/SciPy-CPLEX LP).  phase_A_flow_reassignment
  B. CYCLE CANCELLATION      CORE GPU local search in the exchange graph (W, W_rec).
        - negative cycles = SSE-decreasing record swaps.
        - L=2 (swap), L=3, L=4 by batched GPU kernels; L>4 by dense APSP min-plus.
        - independent negative cycles applied together (exact MWIS for <=100, greedy else);
          W tensors INCREMENTALLY updated via update_W_tensors (changed groups only).
  C. PAIRWISE CONSISTENCY    for every cluster pair, EXACT optimal 2-partition
        (solve_2partition_cached / run_dp_numba).  The strongest *local* move; it
        certifies pairwise-local optimality.  check_pairwise_consistency
  D. SPATIAL MOVE GRAPH     optional exact negative-cycle cancel on a k-NN cluster
        graph (cancel_negative_cycles / SPFA).  OFF unless --enable_move_graph.
  E. COLUMN GENERATION + ILP  GLOBAL corrective step (see "CG/ILP" below).
  F. HANSEN-MUKHERJEE DP    1D polish: order centroids by greedy-NN TSP, sort records
        along that 1D path, run exact DP (ordered_dp_refine).  Guarantees the optimal
        partition that preserves the chosen 1D order.

Monotonicity: every stage is gated by `improved_sse < best_sse - 1e-5`, so SSE is
non-increasing across the whole run -> safe to report the best-so-far at any time
(this is exactly what the per-round JSON checkpoint and the KeyboardInterrupt handler do).

================================================================================
WHAT IS PRECOMPUTED / CACHED / REUSED (the speed logic, in one place):
================================================================================
* D_gpu (n x n squared distances) and D_cpu: computed ONCE in main()
  (squared_cdist via GEMM ||a-b||^2 = ||a||^2+||b||^2-2 a^T b).  Never recomputed.
* X_sq_norms (||x_i||^2): computed once, reused in every W update (avoids a matmul).
* _2PART_CACHE: memoizes exact 2-partition solves keyed by the record subset.
* _static_seed_pool: CG seed columns (local neighbourhoods + KMeans decomposed into
  valid [k,kmax] groups) built ONCE per run, reused each round.
* _centroid_knn: centroid k-NN graph rebuilt via _gpu_centroid_knn when centroids
  change; Step C patches only the changed centroid rows/cols between iterations.
* _w_state: the (W, W_rec, groups, ...) exchange-graph state, carried across STAGES
  inside a round and incrementally updated via update_W_tensors instead of a full
  O(n^2) construct_W_tensors rebuild (Step B).  Step C/D still do full rebuilds.
* Column pool archive + --column-cache: persists the CG pool across runs (fingerprint
  = dataset shape + k) for warm-start.
* --no_resume default: every ablation starts from the SAME fresh init, so the
  component-ablation comparison is fair (no resume-file contamination).

================================================================================
OUTPUT / REPORTING (journal-ready):
================================================================================
* convergence_trace (round, elapsed, sse, il, phase): phase in
  {init, periodic, round_end, final}.  "periodic" samples every --trace_interval
  seconds independent of round count (for the SSE-vs-time figure).
* heur_counts: how many times each of the six stages improved the incumbent ->
  the "which component did the work" table for the paper.
* On timeout/interrupt the best-so-far is still written (partial=True); the final
  record sets converged/partial flags and the optimality gap vs the lower bound.

================================================================================
EFFICIENCY NOTES / OPPORTUNITIES (advisor comments; full review in chat):
================================================================================
Hot spots, rough order of cost:
  (1) CG+ILP (Step E): RMP LP each CG iter + CPLEX MILP over up to --pool-max
      (8000) columns.  Dominates runtime on large n.  Mitigations: warm-start the RMP
      basis & pass the incumbent as a CPLEX MIP-start; rely on the last_ilp_sse guard;
      cap --max_ilp_columns; share the static pool across ablations.
  (2) Exchange-graph rebuilds: construct_W_tensors is O(n^2) and is still called in
      full by Step C (every pairwise improvement) and Step D.  Reuse update_W_tensors on
      the changed groups (as Step B already does).  Persist _w_state ACROSS rounds and
      rebuild the centroid k-NN incrementally (patch changed rows) instead of a full
      O(M^2) rebuild each time a centroid moves.
  (3) Redundant SSE recomputation: partition_sse_from_labels (CPU, O(n*d)) is called
      at round-start, every periodic sample, round-end and verify_sse.  Use the GPU
      sse_on_gpu once per checkpoint and verify on CPU only at round-end.
  (4) I/O: verify_and_save writes the resume .npy on EVERY accepted move (potentially
      hundreds of times/run) and the per-round JSON checkpoint re-dumps the full label
      vector each round.  Write the resume file only at round-end; dump labels to a
      separate small file rather than inside the per-round JSON.
  (5) VRAM scaling: W_rec is (n x n) float32 -> ~4 n^2 bytes (4 GB at n=32k,
      40 GB at n=100k).  Hard scaling ceiling for the exchange graph; for very large n
      use a sparse/blocked W_rec or float16 deltas (watch the 1e-5 improvement gate).
================================================================================
"""

import sys
import argparse
import time
import os
import json
import csv as _csv
import hashlib
import platform
import numpy as np
import torch
import warnings

warnings.filterwarnings("ignore", module="numba")

# Script identity used for cache fingerprinting.  If the column-generation code
# (pricing, sampling) changes, this hash changes and any stale --column-cache
# file is rejected (see load/save of the CG pool).  Prevents reusing columns that
# were generated under a different seed / solver / code version.
CODE_VERSION = "optimal"

# Fixed internal seed used only by libraries that require one (CPLEX, MiniBatchKMeans).
# It is NOT an experiment seed: the algorithm draws no random numbers, so the
# result is identical for every value of this constant.  It matches lb.py.
DETERMINISTIC_SEED = 1405
try:
    with open(os.path.abspath(__file__), "rb") as _fh:
        _CODE_HASH = hashlib.sha256(_fh.read()).hexdigest()[:12]
except Exception:
    _CODE_HASH = "unknown"
from itertools import combinations
from typing import List, Tuple, Dict, Set, Optional
from numba import njit, prange
from scipy.optimize import linprog

# Try to import CPLEX and docplex
HAS_CPLEX = False
try:
    import cplex
    from docplex.mp.model import Model as DocplexModel

    HAS_CPLEX = True
except ImportError:
    pass


# Configure a CPLEX parameter with tolerant fallback handling across solver versions.
def _set_cplex_param(mdl, dotted_path, value, alternate_path=None):
    """
    Set a docplex/CPLEX parameter by dotted path, tolerating CPLEX versions
    where the parameter was renamed or removed. Falls back to alternate_path
    (e.g. mip.strategy.focus -> emphasis.mip) when the primary path is absent.
    """
    if mdl is None:
        return
    for path in (dotted_path, alternate_path):
        if not path:
            continue
        try:
            obj = mdl.parameters
            for part in path.split("."):
                obj = getattr(obj, part)
            obj.set(value)
            return
        except Exception:
            continue


# Global VERBOSE level
VERBOSE_LEVEL = 1

LOG_FILE_HANDLE = None


# Emit a message to stdout and optionally to the log file at the requested verbosity level.
def log_msg(msg, level=1, **kwargs):
    if VERBOSE_LEVEL >= level:
        text = str(msg)
        # Encoding-safe write: on platforms whose stdout (e.g. Windows cmd with
        # codepage cp1252) cannot represent a character such as the Greek Delta,
        # transcode to the stream's encoding with 'replace' so a decorative glyph
        # can never crash the whole run.  Pure-ASCII log strings are unaffected.
        _enc = getattr(sys.stdout, "encoding", None) or "utf-8"
        try:
            sys.stdout.write(text + "\n")
        except UnicodeEncodeError:
            sys.stdout.write(text.encode(_enc, "replace").decode(_enc) + "\n")
        sys.stdout.flush()
        if LOG_FILE_HANDLE is not None:
            try:
                _fenc = getattr(LOG_FILE_HANDLE, "encoding", None) or "utf-8"
                try:
                    LOG_FILE_HANDLE.write(text + "\n")
                except UnicodeEncodeError:
                    LOG_FILE_HANDLE.write(
                        text.encode(_fenc, "replace").decode(_fenc) + "\n"
                    )
                LOG_FILE_HANDLE.flush()
            except Exception:
                pass


# ================================================================================
# MDAV (Maximum Distance to Average Vector) Heuristic & Baseline Lookup
# ================================================================================
MDAV_BENCHMARKS = {
    "Tarragona": {
        3: 16.93,
        4: 19.54,
        5: 22.46,
        6: 26.33,
        7: 27.52,
        8: 29.69,
        9: 31.21,
        10: 33.20,
        11: 34.93,
        12: 36.38,
        13: 36.19,
        14: 36.83,
        15: 38.72,
        16: 39.81,
        17: 40.58,
        18: 41.43,
        19: 42.52,
        20: 43.19,
    },
    "Census": {
        3: 5.69,
        4: 7.51,
        5: 9.03,
        6: 10.40,
        7: 11.50,
        8: 12.48,
        9: 13.47,
        10: 14.16,
        11: 14.85,
        12: 15.18,
        13: 16.12,
        14: 16.78,
        15: 17.22,
        16: 18.05,
        17: 18.35,
        18: 18.97,
        19: 19.45,
        20: 19.75,
    },
    "EIA": {
        3: 0.48,
        4: 0.67,
        5: 1.67,
        6: 1.31,
        7: 2.17,
        8: 2.87,
        9: 3.18,
        10: 3.84,
        11: 3.76,
        12: 3.16,
        13: 3.72,
        14: 4.52,
        15: 4.92,
        16: 5.63,
        17: 5.47,
        18: 5.76,
        19: 6.44,
        20: 7.09,
    },
}


# Run the classic MDAV heuristic to produce an initial k-anonymous partition for comparison.
def run_mdav(X, k):
    """
    Standard MDAV heuristic on dataset X (n x d numpy array).
    Normalizes data (mu=0, std=1) if not already normalized.
    Returns (il_pct, sse, sst, clusters).
    """
    X = np.asarray(X, dtype=float)
    n, d = X.shape

    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0, ddof=0)
    std[std == 0] = 1.0
    if not (np.allclose(mean, 0, atol=1e-3) and np.allclose(std, 1, atol=1e-3)):
        X_norm = (X - mean) / std
    else:
        X_norm = X.copy()

    remaining_indices = list(range(n))
    clusters = []

    while len(remaining_indices) >= 3 * k:
        R_data = X_norm[remaining_indices]
        centroid_R = np.mean(R_data, axis=0)

        dists_to_centroid = np.sum((R_data - centroid_R) ** 2, axis=1)
        r_local_idx = np.argmax(dists_to_centroid)
        r_idx = remaining_indices[r_local_idx]

        dists_to_r = np.sum((R_data - X_norm[r_idx]) ** 2, axis=1)
        nn_local_indices = np.argsort(dists_to_r)[:k]
        cluster_r = [remaining_indices[i] for i in nn_local_indices]
        clusters.append(cluster_r)

        remaining_indices = [i for i in remaining_indices if i not in set(cluster_r)]

        if len(remaining_indices) < 3 * k:
            break

        R_data_sub = X_norm[remaining_indices]
        dists_to_r_sub = np.sum((R_data_sub - X_norm[r_idx]) ** 2, axis=1)
        s_local_idx = np.argmax(dists_to_r_sub)
        s_idx = remaining_indices[s_local_idx]

        dists_to_s = np.sum((R_data_sub - X_norm[s_idx]) ** 2, axis=1)
        nn_s_local_indices = np.argsort(dists_to_s)[:k]
        cluster_s = [remaining_indices[i] for i in nn_s_local_indices]
        clusters.append(cluster_s)

        remaining_indices = [i for i in remaining_indices if i not in set(cluster_s)]

    if 2 * k <= len(remaining_indices) < 3 * k:
        R_data = X_norm[remaining_indices]
        centroid_R = np.mean(R_data, axis=0)

        dists_to_centroid = np.sum((R_data - centroid_R) ** 2, axis=1)
        r_local_idx = np.argmax(dists_to_centroid)
        r_idx = remaining_indices[r_local_idx]

        dists_to_r = np.sum((R_data - X_norm[r_idx]) ** 2, axis=1)
        nn_local_indices = np.argsort(dists_to_r)[:k]
        cluster_r = [remaining_indices[i] for i in nn_local_indices]
        clusters.append(cluster_r)

        remaining_indices = [i for i in remaining_indices if i not in set(cluster_r)]

    if len(remaining_indices) > 0:
        clusters.append(remaining_indices)

    overall_centroid = np.mean(X_norm, axis=0)
    sst = np.sum((X_norm - overall_centroid) ** 2)

    sse = 0.0
    for c in clusters:
        cluster_data = X_norm[c]
        c_centroid = np.mean(cluster_data, axis=0)
        sse += np.sum((cluster_data - c_centroid) ** 2)

    il_pct = (sse / sst) * 100.0 if sst > 0 else 0.0
    return il_pct, sse, sst, clusters


# Return the MDAV baseline score from a lookup table or compute it on demand.
def get_mdav_baseline(dataset_name, k, X=None):
    """
    Get MDAV baseline IL%. Checks precomputed benchmarks first;
    if unknown, computes run_mdav(X, k) dynamically.
    """
    if (
        dataset_name
        and dataset_name in MDAV_BENCHMARKS
        and k in MDAV_BENCHMARKS[dataset_name]
    ):
        return MDAV_BENCHMARKS[dataset_name][k]
    elif X is not None:
        il_pct, _, _, _ = run_mdav(X, k)
        return il_pct
    return None


# Choose a GPU chunk size that stays within a conservative share of available VRAM.
def get_vram_safe_chunk_size(num_starts: int, N: int, device: torch.device) -> int:
    """
    Dynamically computes a VRAM-safe chunk size for min-plus matrix iterations.
    Scales from 2GB laptop GPUs up to 20GB+ cards (e.g. A10/3090); the ceiling below
    only binds when calc_chunk is large, i.e. when there is VRAM to spare.
    Peak memory per chunk is ~ chunk_size * N * N * 4 bytes.
    """
    if device.type != "cuda":
        return max(16, min(num_starts, 256))

    try:
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        free_mb = free_bytes / (1024 * 1024)
    except Exception:
        free_mb = 1000.0  # Conservative default fallback

    # Budget at most 25% of free VRAM for the batch tensor
    budget_bytes = (free_mb * 0.25) * 1024 * 1024
    bytes_per_row = max(1, N * N * 4)  # float32 tensor of shape (1, N, N)

    calc_chunk = int(budget_bytes / bytes_per_row)
    chunk_size = max(1, min(num_starts, min(calc_chunk, 4096)))
    return chunk_size


# Evaluate a candidate cycle exactly on the CPU to avoid GPU launch overhead for small cases.
def evaluate_exact_cycle_cpu(
    W_rec_cpu: np.ndarray, groups_cpu: List[np.ndarray], path: List[int]
) -> Optional[dict]:
    """
    Fast CPU NumPy implementation of exact record-level cycle evaluation.
    Eliminates CUDA kernel launch overhead for small k x k tensor operations.
    """
    L = len(path)
    for g in path:
        if len(groups_cpu[g]) == 0:
            return None

    g0_pts = groups_cpu[path[0]]
    g1_pts = groups_cpu[path[1]]
    C = W_rec_cpu[np.ix_(g0_pts, g1_pts)].copy()

    record_preds = []
    for i in range(1, L - 1):
        gi_pts = groups_cpu[path[i]]
        gi1_pts = groups_cpu[path[i + 1]]
        M_next = W_rec_cpu[np.ix_(gi_pts, gi1_pts)]

        combined = C[:, :, None] + M_next[None, :, :]
        val = combined.min(axis=1)
        idx = combined.argmin(axis=1)
        record_preds.append(idx)
        C = val

    gLast_pts = groups_cpu[path[-1]]
    M_ret = W_rec_cpu[np.ix_(gLast_pts, g0_pts)]
    combined_final = C + M_ret.T

    flat_idx = combined_final.argmin()
    min_val = combined_final.ravel()[flat_idx]

    if min_val < -1e-5:
        n_ret = M_ret.shape[0]
        a = flat_idx // n_ret
        b_last = flat_idx % n_ret

        rec_path = [b_last]
        curr_b = b_last
        for p_idx in reversed(record_preds):
            curr_b = int(p_idx[a, curr_b])
            rec_path.append(curr_b)
        rec_path.append(a)
        rec_path.reverse()

        global_rec_path = [
            int(groups_cpu[path[step]][local_r])
            for step, local_r in enumerate(rec_path)
        ]

        return {
            "cost": float(min_val),
            "cycle_groups": path,
            "global_records": global_rec_path,
            "cycle_records": rec_path,
        }
    return None


# Verify that a partition satisfies the size constraints and matches the expected SSE value.
def strict_verify_partition(X, Xn, labels_t, k, kmax, n, action, iteration, check_sse=True):
    if isinstance(labels_t, np.ndarray):
        labels_np = labels_t
        labels_t = torch.tensor(labels_np, dtype=torch.long, device=X.device)
    else:
        labels_np = labels_t.cpu().numpy()
    if np.any(labels_np < 0):
        log_msg(
            f"!!! BUG DETECTED at Iter {iteration} (after {action}) !!! Negative labels found!",
            level=0,
        )
        sys.exit(1)
    sizes = np.bincount(labels_np)
    sizes = sizes[sizes > 0]
    if np.any(sizes < k):
        log_msg(
            f"!!! BUG DETECTED at Iter {iteration} (after {action}) !!! Cluster size < k found! Sizes: {sizes}",
            level=0,
        )
        sys.exit(1)
    if np.any(sizes > kmax):
        log_msg(
            f"!!! BUG DETECTED at Iter {iteration} (after {action}) !!! Cluster size > kmax found! Sizes: {sizes}",
            level=0,
        )
        sys.exit(1)
    if len(labels_np) != n:
        log_msg(
            f"!!! BUG DETECTED at Iter {iteration} (after {action}) !!! Not all points labeled!",
            level=0,
        )
        sys.exit(1)

    if not check_sse:
        return

    N = int(labels_t.max().item() + 1)
    gpu_sse = sse_on_gpu(X, labels_t, N)
    cpu_sse = partition_sse_from_labels(Xn, labels_np)

    if abs(gpu_sse - cpu_sse) > 1e-3:
        log_msg(
            f"!!! BUG DETECTED at Iter {iteration} (after {action}) !!! GPU SSE ({gpu_sse:.8f}) and CPU SSE ({cpu_sse:.8f}) diverge by {abs(gpu_sse - cpu_sse):.8f}!",
            level=0,
        )
        sys.exit(1)


# ==============================================================================
# EXTRACTED FUNCTIONS
# ==============================================================================
# --- EXTRACTED FROM optimal38.py ---


# Compute the squared Euclidean distance matrix efficiently using the identity ||a-b||^2 = ||a||^2 + ||b||^2 - 2a^Tb.
def squared_cdist(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Fast squared Euclidean distance using GEMM:
    ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a^T b
    """
    A2 = (A * A).sum(dim=1, keepdim=True)
    B2 = (B * B).sum(dim=1).unsqueeze(0)
    D = A2 + B2 - 2.0 * (A @ B.T)
    return D.clamp_min_(0.0)


# Standardize each column to zero mean and unit variance before distance-based optimization.
def zscore_normalize(X: np.ndarray) -> np.ndarray:
    mu = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std_adj = np.where(std == 0, 1.0, std)
    return (X - mu) / std_adj


# Compute the total sum of squares around the global mean for the normalized dataset.
def compute_sst(X: np.ndarray) -> float:
    mu = np.mean(X, axis=0)

    N, Dim = X.shape

    # if mu=0 and std=1 return N*Dim
    if np.allclose(mu, 0) and np.allclose(np.std(X, axis=0, ddof=0), 1):
        return float(N * Dim)

    return float(np.sum((X - mu) ** 2))


# Convert a label vector into a list of cluster index tuples.
def labels_to_clusters(labels: np.ndarray) -> List[Tuple[int, ...]]:
    clusters = []
    for label in np.unique(labels):
        if label < 0:
            continue
        idx = np.where(labels == label)[0]
        if idx.size == 0:
            continue
        clusters.append(tuple(sorted(idx.tolist())))
    return clusters


# Measure the SSE contribution of a single cluster.
def cluster_sse(X: np.ndarray, cluster: Tuple[int, ...]) -> float:
    if len(cluster) == 0:
        return 0.0
    pts = X[np.array(cluster, dtype=int), :]
    mu = np.mean(pts, axis=0)
    return float(np.sum((pts - mu) ** 2))


# Compute the full partition SSE directly from a label vector without relying on the GPU.
def partition_sse_from_labels(X: np.ndarray, labels: np.ndarray) -> float:
    n, d = X.shape
    if n == 0:
        return 0.0
    num_clusters = int(labels.max()) + 1 if labels.size > 0 else 0
    if num_clusters == 0:
        return 0.0

    counts = np.bincount(labels, minlength=num_clusters)
    sums = np.zeros((num_clusters, d), dtype=np.float64)
    np.add.at(sums, labels, X)

    valid = counts > 0
    sq_sums = np.sum(sums[valid] ** 2, axis=1) / counts[valid]
    total_sq = np.sum(X.astype(np.float64) ** 2)
    sse = total_sq - np.sum(sq_sums)
    return float(max(0.0, sse))


# Compute partition SSE entirely on the GPU for fast validation and checkpointing.
def sse_on_gpu(X_t: torch.Tensor, labels_t: torch.Tensor, N: int) -> float:
    """Compute partition SSE entirely on GPU — no CPU transfer."""
    n, d = X_t.shape
    counts = torch.zeros(N, device=X_t.device, dtype=torch.float32)
    sums = torch.zeros(N, d, device=X_t.device, dtype=X_t.dtype)
    ones = torch.ones(n, device=X_t.device, dtype=X_t.dtype)
    counts.scatter_add_(0, labels_t, ones)
    sums.scatter_add_(0, labels_t[:, None].expand(-1, d), X_t)
    means = sums / counts[:, None]
    means[counts == 0] = 0
    dev = X_t - means[labels_t]
    return float((dev**2).sum())


# Update the exchange-graph tensors incrementally for the subset of clusters that changed.
def update_W_tensors(
    X: torch.Tensor,
    W: torch.Tensor,
    W_rec: torch.Tensor,
    groups: List[torch.Tensor],
    labels_t: torch.Tensor,
    mu_t: torch.Tensor,
    n_t: torch.Tensor,
    changed_groups: Set[int],
    X_sq_norms: torch.Tensor = None,
    D_gpu: torch.Tensor = None,
    dist_b_to_own_mu: torch.Tensor = None,
):
    """
    Update W, and W_rec efficiently for the specified changed groups.
    """
    if not changed_groups:
        return

    changed = sorted(changed_groups)
    N = len(groups)

    for g in changed:
        idx = groups[g]
        if idx.numel() == 0:
            mu_t[g] = 0.0
            n_t[g] = 0.0
            continue
        pts = X[idx]
        mu_t[g] = pts.mean(dim=0)
        n_t[g] = float(idx.numel())

    changed_pts_list = [groups[g] for g in changed if groups[g].numel() > 0]
    if changed_pts_list:
        changed_points = torch.cat(changed_pts_list)
        if dist_b_to_own_mu is not None:
            dist_b_to_own_mu[changed_points] = (
                (X[changed_points] - mu_t[labels_t[changed_points]]) ** 2
            ).sum(dim=1)
        else:
            dist_b_to_own_mu = ((X - mu_t[labels_t]) ** 2).sum(dim=1)

        pts_c = X[changed_points]

        # Calculate/lookup A2 and B2 for A=pts_c, B=mu_t
        if X_sq_norms is not None:
            A2 = X_sq_norms[changed_points].unsqueeze(1)
        else:
            A2 = (pts_c * pts_c).sum(dim=1, keepdim=True)

        B2 = (mu_t * mu_t).sum(dim=1).unsqueeze(0)
        dist_a_to_mu = (A2 + B2 - 2.0 * (pts_c @ mu_t.T)).clamp_min_(0.0)

        if D_gpu is not None:
            dist_ab = D_gpu[changed_points, :]
        else:
            dist_ab = squared_cdist(pts_c, X)

        safe_n_t = n_t.clone()
        safe_n_t[safe_n_t == 0] = 1.0
        inv_n_all = 1.0 / safe_n_t[labels_t]

        # W_rec row updates (swapping out changed points to any other group)
        term1 = dist_a_to_mu[:, labels_t]
        term2 = dist_b_to_own_mu.unsqueeze(0)
        term3 = inv_n_all.unsqueeze(0) * dist_ab
        cost_all = term1 - term2 - term3
        W_rec[changed_points[:, None], torch.arange(X.shape[0], device=X.device)] = (
            cost_all
        )

        # W_rec column updates (swapping any point into the changed points' groups)
        labels_c = labels_t[changed_points]

        # Calculate term1_rev with precomputed norms
        if X_sq_norms is not None:
            A2_rev = X_sq_norms.unsqueeze(1)
        else:
            A2_rev = (X * X).sum(dim=1, keepdim=True)

        B_mu = mu_t[labels_c]
        B2_rev = (B_mu * B_mu).sum(dim=1).unsqueeze(0)
        term1_rev = (A2_rev + B2_rev - 2.0 * (X @ B_mu.T)).clamp_min_(0.0)

        term2_rev = dist_b_to_own_mu[changed_points].unsqueeze(0)
        term3_rev = (1.0 / safe_n_t[labels_c]).unsqueeze(0) * dist_ab.T
        cost_rev_all = term1_rev - term2_rev - term3_rev
        W_rec[torch.arange(X.shape[0], device=X.device)[:, None], changed_points] = (
            cost_rev_all
        )

    mask_same_group = labels_t.unsqueeze(1) == labels_t.unsqueeze(0)
    W_rec[mask_same_group] = float("inf")

    # Populate W for the changed groups using vectorized scatter_reduce
    for i in changed:
        W[i, :] = float("inf")
        W[:, i] = float("inf")

        idx_i = groups[i]
        if idx_i.numel() == 0:
            continue

        min_over_a = W_rec[idx_i, :].min(dim=0).values
        min_over_b = W_rec[:, idx_i].min(dim=1).values

        w_row = torch.full((N,), float("inf"), device=X.device, dtype=X.dtype)
        w_row = w_row.scatter_reduce(
            0, labels_t, min_over_a, reduce="amin", include_self=False
        )
        W[i, :] = w_row
        W[i, i] = float("inf")

        w_col = torch.full((N,), float("inf"), device=X.device, dtype=X.dtype)
        w_col = w_col.scatter_reduce(
            0, labels_t, min_over_b, reduce="amin", include_self=False
        )
        W[:, i] = w_col
        W[i, i] = float("inf")


# Build the cluster-level and record-level exchange-graph tensors from the current partition.
def construct_W_tensors(
    X: torch.Tensor,
    labels: torch.Tensor,
    N: int,
    X_sq_norms: torch.Tensor = None,
    D_gpu: torch.Tensor = None,
    dist_b_to_own_mu: torch.Tensor = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    List[torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """
    Constructs W, W_rec, groups, mu_t, n_t and optionally initializes dist_b_to_own_mu.
    Uses sorting and bincount for efficient group indexing on GPU.
    """
    device = X.device

    # Efficient Group Indexing: single argsort and split on GPU
    sort_idx = torch.argsort(labels, stable=True)
    counts = torch.bincount(labels, minlength=N)
    groups = list(torch.split(sort_idx, counts.tolist()))

    W = torch.full((N, N), float("inf"), device=device)
    W_rec = torch.full((X.shape[0], X.shape[0]), float("inf"), device=device)
    mu_t = torch.zeros((N, X.shape[1]), device=device, dtype=X.dtype)
    n_pts = [len(g) for g in groups]
    n_t = torch.tensor(n_pts, device=device, dtype=X.dtype)

    if dist_b_to_own_mu is None:
        dist_b_to_own_mu = torch.zeros(X.shape[0], device=device, dtype=X.dtype)

    update_W_tensors(
        X,
        W,
        W_rec,
        groups,
        labels,
        mu_t,
        n_t,
        set(range(N)),
        X_sq_norms,
        D_gpu,
        dist_b_to_own_mu,
    )
    return W, W_rec, groups, mu_t, n_t, dist_b_to_own_mu


# Evaluate a candidate cycle exactly from the record-level exchange graph.
def evaluate_exact_cycle(
    W_rec: torch.Tensor, groups: List[torch.Tensor], path: List[int]
) -> Optional[dict]:
    L = len(path)
    for g in path:
        if len(groups[g]) == 0:
            return None

    C = W_rec[groups[path[0]]][:, groups[path[1]]].clone()
    record_preds = []
    for i in range(1, L - 1):
        M_next = W_rec[groups[path[i]]][:, groups[path[i + 1]]]
        combined = C.unsqueeze(2) + M_next.unsqueeze(0)
        val, idx = combined.min(dim=1)
        record_preds.append(idx)
        C = val
    M_ret = W_rec[groups[path[-1]]][:, groups[path[0]]]
    combined_final = C + M_ret.T

    flat_idx = combined_final.argmin().item()
    min_val = combined_final.view(-1)[flat_idx].item()
    if min_val < -1e-5:
        a = flat_idx // M_ret.shape[0]
        b_last = flat_idx % M_ret.shape[0]
        rec_path = [b_last]
        curr_b = b_last
        record_preds_cpu = [p.cpu().numpy() for p in record_preds]
        for p_idx in reversed(record_preds_cpu):
            curr_b = int(p_idx[a, curr_b])
            rec_path.append(curr_b)
        rec_path.append(a)
        rec_path.reverse()
        return {"cost": min_val, "cycle_groups": path, "cycle_records": rec_path}
    return None


# Search for improving two-point swap cycles in a batched form.
def detect_swaps_batched(
    W_rec: torch.Tensor,
    labels_t: torch.Tensor,
    groups: List[torch.Tensor],
    active_groups: Set[int] = None,
) -> List[dict]:
    if active_groups is None or len(active_groups) == len(groups):
        swap_cost = W_rec + W_rec.T
        mask = swap_cost < -1e-5
        i_idx, j_idx = torch.nonzero(mask, as_tuple=True)
        valid = i_idx < j_idx
        i_idx = i_idx[valid]
        j_idx = j_idx[valid]
        costs = swap_cost[i_idx, j_idx]
    else:
        if not active_groups:
            return []
        active_pts_list = [groups[g] for g in sorted(active_groups) if len(groups[g]) > 0]
        if not active_pts_list:
            return []
        active_pts = torch.cat(active_pts_list)

        swap_cost_active = W_rec[active_pts, :] + W_rec[:, active_pts].T
        mask = swap_cost_active < -1e-5
        u_rel_idx, v_idx = torch.nonzero(mask, as_tuple=True)

        u_idx = active_pts[u_rel_idx]
        valid = u_idx < v_idx
        u_idx = u_idx[valid]
        v_idx = v_idx[valid]

        costs = swap_cost_active[u_rel_idx[valid], v_idx]
        i_idx = u_idx
        j_idx = v_idx

    sorted_costs, sort_idx = torch.sort(costs)

    cycles = []
    labels_cpu = labels_t.cpu().numpy()

    i_cpu = i_idx[sort_idx].cpu().numpy()
    j_cpu = j_idx[sort_idx].cpu().numpy()
    costs_cpu = sorted_costs.cpu().numpy()

    for c, u, v in zip(costs_cpu, i_cpu, j_cpu):
        cycles.append(
            {
                "cost": float(c),
                "global_records": [int(u), int(v)],
                "groups": [int(labels_cpu[u]), int(labels_cpu[v])],
                "type": "L=2",
            }
        )
    return cycles


# Search for improving three-point exchange cycles in a batched form.
def detect_3cycles_batched(
    W_rec: torch.Tensor,
    labels_t: torch.Tensor,
    groups: List[torch.Tensor],
    active_groups: Set[int] = None,
) -> List[dict]:
    N_rec = W_rec.shape[0]

    if active_groups is not None and len(active_groups) < len(groups):
        if not active_groups:
            return []
        active_pts_list = [groups[g] for g in sorted(active_groups) if len(groups[g]) > 0]
        if not active_pts_list:
            return []
        search_points = torch.cat(active_pts_list)
    else:
        search_points = torch.arange(N_rec, device=W_rec.device)

    if W_rec.device.type == "cuda":
        try:
            free_bytes, _ = torch.cuda.mem_get_info(W_rec.device)
            budget_bytes = free_bytes * 0.20
            bytes_per_row = max(1, N_rec * N_rec * 4)
            calc_chunk = int(budget_bytes / bytes_per_row)
            CHUNK = max(1, min(2048, calc_chunk))
        except Exception:
            CHUNK = max(1, min(2048, 64000000 // (N_rec * N_rec)))
    else:
        CHUNK = max(1, min(256, 64000000 // (N_rec * N_rec)))

    labels_cpu = labels_t.cpu().numpy()

    u_list, v_list, w_list, c_list = [], [], [], []

    for i in range(0, len(search_points), CHUNK):
        end = min(i + CHUNK, len(search_points))
        u_chunk = search_points[i:end]

        chunk = W_rec[u_chunk].unsqueeze(2) + W_rec.unsqueeze(0)
        val, idx = chunk.min(dim=1)

        combined_final = val + W_rec[:, u_chunk].T
        mask = combined_final < -1e-5
        u_rel_idx, w_idx = torch.nonzero(mask, as_tuple=True)

        if u_rel_idx.numel() == 0:
            continue

        costs = combined_final[u_rel_idx, w_idx]
        v_idx = idx[u_rel_idx, w_idx]

        u_list.append(u_chunk[u_rel_idx].cpu().numpy())
        w_list.append(w_idx.cpu().numpy())
        v_list.append(v_idx.cpu().numpy())
        c_list.append(costs.cpu().numpy())

    if not u_list:
        return []

    u_all = np.concatenate(u_list)
    v_all = np.concatenate(v_list)
    w_all = np.concatenate(w_list)
    c_all = np.concatenate(c_list)

    recs = np.stack([u_all, v_all, w_all], axis=1)  # (M, 3)
    min_idx = np.argmin(recs, axis=1)

    row_idx = np.arange(len(u_all))
    canon_recs = np.stack(
        [
            recs[row_idx, min_idx],
            recs[row_idx, (min_idx + 1) % 3],
            recs[row_idx, (min_idx + 2) % 3],
        ],
        axis=1,
    )

    sort_inds = np.argsort(c_all)
    canon_recs = canon_recs[sort_inds]
    c_all = c_all[sort_inds]

    _, unique_idx = np.unique(canon_recs, axis=0, return_index=True)
    sorted_unique_idx = np.sort(unique_idx)

    unique_cycles = []
    for idx in sorted_unique_idx:
        u, v, w = canon_recs[idx]
        cst = c_all[idx]
        unique_cycles.append(
            {
                "cost": float(cst),
                "global_records": [int(u), int(v), int(w)],
                "groups": [int(labels_cpu[u]), int(labels_cpu[v]), int(labels_cpu[w])],
                "type": "L=3",
            }
        )
    return unique_cycles


# Search for improving four-point exchange cycles using a batched GPU implementation.
def detect_4cycles_batched(
    W_rec: torch.Tensor,
    labels_t: torch.Tensor,
    features: torch.Tensor,
    chunk_size: int = 2048,
) -> List[dict]:
    N_rec = W_rec.shape[0]

    if W_rec.device.type == "cuda":
        try:
            free_bytes, _ = torch.cuda.mem_get_info(W_rec.device)
            budget_bytes = free_bytes * 0.20
            CHUNK = max(1, int(budget_bytes / max(1, N_rec * N_rec * 4)))
        except Exception:
            CHUNK = max(1, 64000000 // (N_rec * N_rec))
    else:
        CHUNK = max(1, 64000000 // (N_rec * N_rec))
    CHUNK = min(CHUNK, chunk_size)

    W2 = torch.empty((N_rec, N_rec), device=W_rec.device, dtype=W_rec.dtype)
    P2 = torch.empty((N_rec, N_rec), device=W_rec.device, dtype=torch.int32)

    for i in range(0, N_rec, CHUNK):
        end = min(i + CHUNK, N_rec)
        chunk = W_rec[i:end].unsqueeze(2) + W_rec.unsqueeze(0)
        val, idx = chunk.min(dim=1)
        W2[i:end] = val
        P2[i:end] = idx

    W_graph_matrix = W2 + W2.T
    mask = W_graph_matrix < -1e-5

    i_idx, k_idx = torch.nonzero(mask, as_tuple=True)
    valid_mask = i_idx < k_idx
    i_idx = i_idx[valid_mask]
    k_idx = k_idx[valid_mask]

    if i_idx.numel() == 0:
        return []

    j_idx = P2[i_idx, k_idx]
    l_idx = P2[k_idx, i_idx]

    W_graph = W_graph_matrix[i_idx, k_idx]

    candidates = torch.stack([i_idx, j_idx, k_idx, l_idx], dim=1)

    g1 = labels_t[candidates[:, 0]]
    g2 = labels_t[candidates[:, 1]]
    g3 = labels_t[candidates[:, 2]]
    g4 = labels_t[candidates[:, 3]]

    dup_1_3_mask = g1 == g3
    dup_2_4_mask = g2 == g4
    has_duplicate = dup_1_3_mask | dup_2_4_mask

    delta_SSE_true = W_graph.clone()

    if has_duplicate.any():
        dup_idx = has_duplicate.nonzero(as_tuple=True)[0]
        n_t_cache = torch.bincount(labels_t).float()

        A = candidates[dup_idx, 0]
        B = candidates[dup_idx, 1]
        C = candidates[dup_idx, 2]
        D = candidates[dup_idx, 3]

        grp1 = g1[dup_idx]
        grp2 = g2[dup_idx]

        mask13 = dup_1_3_mask[dup_idx]
        mask24 = dup_2_4_mask[dup_idx]

        feat_A = features[A]
        feat_B = features[B]
        feat_C = features[C]
        feat_D = features[D]

        if mask13.any():
            dot13 = ((feat_A - feat_D) * (feat_C - feat_B)).sum(dim=1)
            term13 = -(2.0 / n_t_cache[grp1]) * dot13
            term13 = term13 * mask13.float()
            delta_SSE_true[dup_idx] += term13

        if mask24.any():
            dot24 = ((feat_B - feat_A) * (feat_D - feat_C)).sum(dim=1)
            term24 = -(2.0 / n_t_cache[grp2]) * dot24
            term24 = term24 * mask24.float()
            delta_SSE_true[dup_idx] += term24

    final_valid_mask = delta_SSE_true < -1e-5
    valid_candidates = candidates[final_valid_mask]
    valid_costs = delta_SSE_true[final_valid_mask]
    valid_has_dup = has_duplicate[final_valid_mask]

    valid_4cycles = []
    seen_cycles = set()

    cand_cpu = valid_candidates.cpu().numpy()
    costs_cpu = valid_costs.cpu().numpy()
    labels_cpu = labels_t.cpu().numpy()
    dup_cpu = valid_has_dup.cpu().numpy()

    for i in range(len(cand_cpu)):
        path = [int(p) for p in cand_cpu[i]]
        cost = costs_cpu[i]
        is_dup = dup_cpu[i]

        if len(set(path)) < 4:
            continue

        gp = [int(labels_cpu[p]) for p in path]

        # Canonical directed record-cycle key (unique min record rotation)
        min_r_idx = path.index(min(path))
        canon_path = path[min_r_idx:] + path[:min_r_idx]
        canon_gp = tuple(gp[min_r_idx:] + gp[:min_r_idx])
        canon_rec = tuple(canon_path)

        if canon_rec not in seen_cycles:
            seen_cycles.add(canon_rec)

            if is_dup:
                log_msg(
                    f"      [L=4 Exact Match] Found valid improving cycle with duplicate groups! True Delta SSE: {cost:.8f}, Groups: {canon_gp}, Records: {canon_rec}",
                    level=2,
                )

            valid_4cycles.append(
                {
                    "type": "L=4",
                    "cost": float(cost),
                    "groups": sorted(set(canon_gp)),
                    "global_records": canon_path,
                    "is_revisit": bool(is_dup),
                }
            )

    return valid_4cycles


# Run the record-level negative-cycle search for cycles up to the requested length.
def detect_record_cycles_up_to_L(
    W_rec: torch.Tensor,
    labels_t: torch.Tensor,
    groups: List[torch.Tensor],
    max_record_L: int = 8,
    active_groups: Set[int] = None,
    X_cpu: np.ndarray = None,
    stats_out: dict = None,
) -> List[dict]:
    """
    Unified GPU Record-Level Negative Cycle Screening for lengths L = 2 .. max_record_L.
    Computes min-plus powers W_k and predecessor matrices P_k on the N x N record graph,
    then screens cycle matrix additions (W_k1 + W_k2^T < -1e-5) for each L.
    For L = 4, supports both cluster-simple 4-cycles (4 distinct clusters) and
    alternating-revisit 4-cycles (4 distinct records with C(u)=C(w) or C(v)=C(z))
    by applying the exact cross-term correction before acceptance into the MWIS pool.
    """
    N_rec = W_rec.shape[0]
    device = W_rec.device

    if active_groups is not None and len(active_groups) < len(groups):
        if not active_groups:
            return []
        active_pts_list = [groups[g] for g in sorted(active_groups) if len(groups[g]) > 0]
        if not active_pts_list:
            return []
        search_points = torch.cat(active_pts_list)
    else:
        search_points = torch.arange(N_rec, device=device)

    if device.type == "cuda":
        try:
            free_bytes, _ = torch.cuda.mem_get_info(device)
            budget_bytes = free_bytes * 0.15
            bytes_per_row = max(1, N_rec * N_rec * 4)
            calc_chunk = int(budget_bytes / bytes_per_row)
            CHUNK = max(1, min(2048, calc_chunk))
        except Exception:
            CHUNK = max(1, min(2048, 64000000 // (N_rec * N_rec)))
    else:
        CHUNK = max(1, min(256, 64000000 // (N_rec * N_rec)))

    K_max = max(1, (max_record_L + 1) // 2)
    W_dict = {1: W_rec}
    P_dict = {}

    for k in range(2, K_max + 1):
        W_prev = W_dict[k - 1]
        W_k = torch.empty((N_rec, N_rec), device=device, dtype=W_rec.dtype)
        P_k = torch.empty((N_rec, N_rec), device=device, dtype=torch.int32)
        for i in range(0, N_rec, CHUNK):
            end = min(i + CHUNK, N_rec)
            chunk = W_prev[i:end].unsqueeze(2) + W_rec.unsqueeze(0)
            val, idx = chunk.min(dim=1)
            W_k[i:end] = val
            P_k[i:end] = idx
        W_dict[k] = W_k
        P_dict[k] = P_k

    labels_cpu = labels_t.cpu().numpy()
    all_found_cycles = []

    P_dict_cpu = {k: P_dict[k].cpu().numpy() for k in P_dict}

    for L in range(2, max_record_L + 1):
        k1 = (L + 1) // 2
        k2 = L // 2

        W_k1 = W_dict[k1]
        W_k2 = W_dict[k2]

        W_cycle_matrix = W_k1[search_points, :] + W_k2[:, search_points].T
        mask = W_cycle_matrix < -1e-5

        u_rel_idx, x_idx = torch.nonzero(mask, as_tuple=True)
        num_candidates = u_rel_idx.numel()

        if num_candidates == 0:
            log_msg(
                f"      [Record GPU Cycle L={L}] Candidates evaluated: 0 | Filtered non-simple: 0 (0.0%) | Valid cycles: 0",
                level=2,
            )
            continue

        u_idx_gpu = search_points[u_rel_idx]
        costs_gpu = W_cycle_matrix[u_rel_idx, x_idx]

        sorted_costs, sort_order = torch.sort(costs_gpu, stable=True)
        u_sorted = u_idx_gpu[sort_order].cpu().numpy()
        x_sorted = x_idx[sort_order].cpu().numpy()
        costs_cpu = sorted_costs.cpu().numpy()

        num_filtered = 0
        num_valid = 0
        best_by_canon = {}

        if stats_out is not None:
            stats_out["candidates_by_L"][L] = (
                stats_out["candidates_by_L"].get(L, 0) + int(num_candidates)
            )

        for i in range(len(costs_cpu)):
            u_val = int(u_sorted[i])
            x_val = int(x_sorted[i])
            cst = float(costs_cpu[i])

            # Backtrack k1-hop path from u_val to x_val
            path1 = [0] * (k1 + 1)
            path1[k1] = x_val
            curr = x_val
            for step in range(k1, 1, -1):
                curr = int(P_dict_cpu[step][u_val, curr])
                path1[step - 1] = curr
            path1[0] = u_val

            # Backtrack k2-hop path from x_val to u_val
            path2 = [0] * (k2 + 1)
            path2[k2] = u_val
            curr = u_val
            for step in range(k2, 1, -1):
                curr = int(P_dict_cpu[step][x_val, curr])
                path2[step - 1] = curr
            path2[0] = x_val

            full_path = path1[:-1] + path2[:-1]

            # Must involve L distinct records so simultaneous reassignment is well-defined
            if len(set(full_path)) < L:
                num_filtered += 1
                continue

            # Canonicalize directed record cycle by its unique minimum record ID
            # before revisit evaluation and deduplication so:
            #  (1) cyclic rotations of the SAME directed record cycle are counted once,
            #  (2) distinct record cycles sharing the same cluster sequence are preserved,
            #  (3) reverse-direction directed cycles remain distinct moves.
            min_r_i = full_path.index(min(full_path))
            canon_path = [int(p) for p in (full_path[min_r_i:] + full_path[:min_r_i])]
            canon_rec = tuple(canon_path)
            if canon_rec in best_by_canon:
                continue

            gp = [int(labels_cpu[p]) for p in canon_path]
            # Adjacent records in the cycle must belong to distinct clusters
            if any(gp[idx] == gp[(idx + 1) % L] for idx in range(L)):
                num_filtered += 1
                continue

            is_revisit = False
            true_cost = cst
            if len(set(gp)) < L:
                if L == 4 and X_cpu is not None and (gp[0] == gp[2] or gp[1] == gp[3]):
                    # Exact cross-term correction for alternating cluster revisits in L=4
                    A, B, C, D = canon_path
                    corr = 0.0
                    if gp[0] == gp[2]:
                        m1 = int(len(groups[gp[0]]))
                        if m1 > 0:
                            corr -= (2.0 / m1) * float(
                                np.dot(X_cpu[A] - X_cpu[D], X_cpu[C] - X_cpu[B])
                            )
                    if gp[1] == gp[3]:
                        m2 = int(len(groups[gp[1]]))
                        if m2 > 0:
                            corr -= (2.0 / m2) * float(
                                np.dot(X_cpu[B] - X_cpu[A], X_cpu[D] - X_cpu[C])
                            )
                    true_cost = cst + corr
                    if stats_out is not None:
                        stats_out["revisit_4_evaluated"] += 1
                    if true_cost >= -1e-5:
                        num_filtered += 1
                        if stats_out is not None:
                            stats_out["revisit_4_rejected_by_corr"] += 1
                        best_by_canon[canon_rec] = None
                        continue
                    is_revisit = True
                    if stats_out is not None:
                        stats_out["revisit_4_accepted_to_mwis"] += 1
                else:
                    num_filtered += 1
                    best_by_canon[canon_rec] = None
                    continue

            best_by_canon[canon_rec] = {
                "type": f"L={L}",
                "cost": float(true_cost),
                "groups": sorted(set(gp)),
                "global_records": canon_path,
                "is_revisit": is_revisit,
            }

        l_cycles = sorted(
            (v for v in best_by_canon.values() if v is not None),
            key=lambda x: (x["cost"], tuple(x["global_records"])),
        )
        num_valid = len(l_cycles)
        if stats_out is not None:
            stats_out["valid_by_L"][L] = (
                stats_out["valid_by_L"].get(L, 0) + int(num_valid)
            )

        pct_filt = (
            (num_filtered / num_candidates * 100.0) if num_candidates > 0 else 0.0
        )
        best_cost_str = f"{l_cycles[0]['cost']:.8f}" if l_cycles else "N/A"
        log_msg(
            f"      [Record GPU Cycle L={L}] Candidates evaluated: {num_candidates} | Filtered non-simple: {num_filtered} ({pct_filt:.1f}%) | Valid cycles: {num_valid} | Best cost: {best_cost_str}",
            level=1 if num_valid > 0 else 2,
        )

        if l_cycles:
            all_found_cycles.extend(l_cycles)

    return all_found_cycles


# Search for improving five-point exchange cycles in the record graph.
def detect_5cycles_batched(
    W_rec: torch.Tensor,
    labels_t: torch.Tensor,
    groups: List[torch.Tensor],
    active_groups: Set[int] = None,
) -> List[dict]:
    return [
        c
        for c in detect_record_cycles_up_to_L(
            W_rec, labels_t, groups, max_record_L=5, active_groups=active_groups
        )
        if c["type"] == "L=5"
    ]


# Evaluate a candidate cycle exactly on the GPU using sliced tensor operations.
def evaluate_exact_cycle_gpu_sliced(
    W_rec: torch.Tensor, groups: List[torch.Tensor], path: List[int]
) -> Optional[dict]:
    L = len(path)
    groups_cpu = [g.cpu().numpy() for g in groups]
    for g in path:
        if len(groups_cpu[g]) == 0:
            return None
    sub_mats = []
    for step in range(L):
        g_from = groups[path[step]]
        g_to = groups[path[(step + 1) % L]]
        sub_mats.append(W_rec[g_from[:, None], g_to].cpu().numpy())

    C = sub_mats[0].copy()
    record_preds = []
    for i in range(1, L - 1):
        M_next = sub_mats[i]
        combined = C[:, :, None] + M_next[None, :, :]
        val = combined.min(axis=1)
        idx = combined.argmin(axis=1)
        record_preds.append(idx)
        C = val

    M_ret = sub_mats[-1]
    combined_final = C + M_ret.T
    flat_idx = combined_final.argmin()
    min_val = combined_final.ravel()[flat_idx]

    if min_val < -1e-5:
        n_ret = M_ret.shape[0]
        a = flat_idx // n_ret
        b_last = flat_idx % n_ret
        rec_path = [b_last]
        curr_b = b_last
        for p_idx in reversed(record_preds):
            curr_b = int(p_idx[a, curr_b])
            rec_path.append(curr_b)
        rec_path.append(a)
        rec_path.reverse()
        global_rec_path = [
            int(groups_cpu[path[step]][local_r])
            for step, local_r in enumerate(rec_path)
        ]
        return {
            "cost": float(min_val),
            "cycle_groups": path,
            "global_records": global_rec_path,
            "cycle_records": rec_path,
        }
    return None


# Search dense cluster-graph cycles using APSP-style min-plus updates.
def find_dense_negative_cycles(
    W: torch.Tensor,
    W_rec: torch.Tensor,
    groups: List[torch.Tensor],
    max_L: int,
    active_groups: Set[int] = None,
    max_cycles_per_length: int = 50,
    min_L: int = 2,
) -> List[dict]:
    """
    GPU-Optimized: Finds exact negative cycles on the dense cluster graph W from min_L up to max_L
    using All-Pairs Shortest Path Min-Plus iteration with on-demand GPU submatrix slicing.
    """
    N = W.shape[0]
    device = W.device

    start_nodes = sorted(active_groups) if active_groups is not None else list(range(N))
    num_starts = len(start_nodes)
    if num_starts == 0:
        return []

    start_nodes_t = torch.tensor(start_nodes, dtype=torch.long, device=device)
    D = W[start_nodes_t, :].clone()

    preds_cpu = []
    found_cycles = []
    seen_paths = set()

    W_t_sliced = W.T[start_nodes_t, :]
    chunk_size = get_vram_safe_chunk_size(num_starts, N, device)

    for L in range(2, max_L + 1):
        if L % 10 == 0 or L == max_L:
            log_msg(
                f"        [APSP Dense L={L}/{max_L}] VRAM ChunkSize={chunk_size}...",
                level=2,
            )

        if L > 2:
            D_new = torch.empty_like(D)
            pred = torch.empty((num_starts, N), dtype=torch.long, device=device)

            for start in range(0, num_starts, chunk_size):
                end = min(num_starts, start + chunk_size)
                combined = D[start:end].unsqueeze(2) + W.unsqueeze(0)
                val, idx = combined.min(dim=1)
                D_new[start:end] = val
                pred[start:end] = idx

            D = D_new
            preds_cpu.append(pred.cpu().numpy())  # CPU transfer once per step L

        if L < min_L:
            continue

        cycle_costs = D + W_t_sliced
        mask = cycle_costs < -1e-5

        if mask.any():
            nz = torch.nonzero(mask, as_tuple=False)
            costs = cycle_costs[mask]
            order = torch.argsort(costs, stable=True)

            num_found_for_L = 0
            candidate_limit = max(500, max_cycles_per_length * 10)
            nz_cpu = nz[order[:candidate_limit]].cpu().numpy()

            for i_idx, w in nz_cpu:
                if num_found_for_L >= max_cycles_per_length:
                    break

                u = start_nodes[i_idx]
                curr = int(w)
                path = [curr]

                # Fast CPU-only backtracking (zero CUDA sync overhead)
                for pred_arr in reversed(preds_cpu):
                    curr = int(pred_arr[i_idx, curr])
                    path.append(curr)
                path.append(u)
                path.reverse()

                if len(set(path)) == len(path):
                    min_idx = path.index(min(path))
                    canon_path = path[min_idx:] + path[:min_idx]
                    t_path = tuple(canon_path)

                    if t_path not in seen_paths:
                        seen_paths.add(t_path)
                        res = evaluate_exact_cycle_gpu_sliced(W_rec, groups, canon_path)
                        if res is not None:
                            found_cycles.append(
                                {
                                    "type": f"L={L}",
                                    "cost": res["cost"],
                                    "groups": res["cycle_groups"],
                                    "cycle_groups": res["cycle_groups"],
                                    "cycle_records": res["cycle_records"],
                                }
                            )
                            num_found_for_L += 1

    return found_cycles


# Dispatch the batched cycle search over the available local-search strategies.
def find_negative_cycles_batched(
    W: torch.Tensor,
    W_rec: torch.Tensor,
    max_L: int,
    labels_t: torch.Tensor,
    groups: List[torch.Tensor],
    active_groups: set = None,
    features: torch.Tensor = None,
    max_dense_L: int = 50,
    max_record_dense_L: int = 8,
) -> List[dict]:
    rec_cycles = detect_record_cycles_up_to_L(
        W_rec,
        labels_t,
        groups,
        max_record_L=min(max_L, max_record_dense_L),
        active_groups=active_groups,
    )
    if rec_cycles:
        rec_cycles.sort(key=lambda x: x["cost"])
        return rec_cycles

    if max_L > max_record_dense_L:
        log_msg(
            f"      [Cycle Search] No L<={max_record_dense_L} record cycles. Searching for L={max_record_dense_L + 1}..{max_dense_L} (Dense Cluster APSP)...",
            level=2,
        )
        higher_cycles = find_dense_negative_cycles(
            W,
            W_rec,
            groups,
            max_L=max_dense_L,
            active_groups=active_groups,
            min_L=max_record_dense_L + 1,
        )
        if higher_cycles:
            higher_cycles.sort(key=lambda x: x["cost"])
            log_msg(
                f"      [Cycle Search] Found {len(higher_cycles)} negative cycles of length L>{max_record_dense_L}. Best exchange cost: {higher_cycles[0]['cost']:.8f}",
                level=1,
            )
            return higher_cycles
        else:
            log_msg(
                f"      [Cycle Search] Found 0 negative cycles of length L>{max_record_dense_L}.",
                level=2,
            )

    return []


# Build a greedy nearest-neighbor path over the distance matrix to seed the initialization.
def greedy_nn_path(D_cpu, start_node):
    n = D_cpu.shape[0]
    visited = np.zeros(n, dtype=bool)
    path = np.zeros(n, dtype=np.int32)
    path[0] = start_node
    visited[start_node] = True
    curr = start_node

    for i in range(1, n):
        best_j = -1
        best_dist = np.inf
        row = D_cpu[curr]
        for j in range(n):
            if not visited[j]:
                dist = row[j]
                if dist < best_dist:
                    best_dist = dist
                    best_j = j
        curr = best_j
        path[i] = curr
        visited[curr] = True
    return path


# Solve the exact 1D dynamic program used by the Hansen-Mukherjee refinement step.
def run_dp_numba(n, k, cum_norm, cum_coord):
    INF = np.inf
    dp = np.full(n + 1, INF)
    dp[0] = 0.0
    pred = np.full(n + 1, -1, dtype=np.int32)

    for i in range(1, n + 1):
        lo = max(0, i - (2 * k - 1))
        hi = i - k
        for j in range(lo, hi + 1):
            sz = i - j
            norm_sum = cum_norm[i] - cum_norm[j]
            coord_sum = cum_coord[i] - cum_coord[j]
            dot_val = np.dot(coord_sum, coord_sum)
            val = dp[j] + (norm_sum - dot_val / sz)
            if val < dp[i]:
                dp[i] = val
                pred[i] = j

    return dp, pred


# Create an initial partition using the multi-start nearest-neighbor path heuristic.
def npn_partition_indices(Xn, D_full, indices, k, kmax):
    """Partition a set of record indices into valid microaggregation groups, each of
    size in [k, kmax], using the NPN order (greedy nearest-neighbour path) followed by
    the exact 1D DP (the same machinery as the multi-start initialisation in main()).

    This is used to turn an arbitrary record set -- e.g. a KMeans cluster whose size may
    violate the k-anonymity bounds -- into one or more size-feasible microaggregation
    columns, so that the columns fed to the pricing / exact-ILP phase are all valid.

    Returns a list of sorted tuples of indices (empty if the set is too small to form
    even a single valid group).
    """
    indices = np.asarray(indices, dtype=np.int32)
    m = int(indices.size)
    if m < k:
        return []
    if m <= kmax:
        return [tuple(sorted(indices.tolist()))]
    # Squared-distance submatrix for this subset (D_full is the full n x n matrix).
    D_sub = D_full[np.ix_(indices, indices)]
    start = int(np.argmin(np.sum(D_sub, axis=1)))
    order = greedy_nn_path(D_sub, start)
    ordered = indices[order]
    Xo = Xn[ordered]
    cum_norm = np.zeros(m + 1)
    cum_coord = np.zeros((m + 1, Xn.shape[1]))
    cum_norm[1:] = np.cumsum(np.sum(Xo**2, axis=1))
    cum_coord[1:] = np.cumsum(Xo, axis=0)
    dp, pred = run_dp_numba(m, k, cum_norm, cum_coord)
    groups = []
    curr = m
    while curr > 0:
        prev = int(pred[curr])
        if prev < 0:
            break
        groups.append(ordered[prev:curr])
        curr = prev
    out = []
    for g in groups:
        if k <= int(g.size) <= kmax:
            out.append(tuple(sorted(g.tolist())))
    return out


# Order the clusters along a 1D path using a greedy nearest-neighbor traversal.
def get_gnn_ordering(
    Xn,
    group_records,
    centroids,
    num_groups,
    start_group_idx,
    mean_X,
    start_from_farthest=False,
):
    visited_groups = np.zeros(num_groups, dtype=bool)
    ordered_indices = []
    curr_group_idx = start_group_idx
    ref_pt = mean_X
    first_group = True

    for _ in range(num_groups):
        visited_groups[curr_group_idx] = True
        l, idx = group_records[curr_group_idx]
        num_recs = len(idx)
        visited_recs = np.zeros(num_recs, dtype=bool)
        local_order = []

        # First cluster: enter at its record farthest from the global centre.
        # Later clusters: enter at the record nearest to the previous cluster's
        # last record (the NPN continuation rule).
        dists_to_ref = np.sum((Xn[idx] - ref_pt) ** 2, axis=1)
        if first_group and start_from_farthest:
            curr_rec_local = int(np.argmax(dists_to_ref))
        else:
            curr_rec_local = int(np.argmin(dists_to_ref))
        first_group = False
        local_order.append(idx[curr_rec_local])
        visited_recs[curr_rec_local] = True

        for _ in range(1, num_recs):
            last_rec_val = Xn[idx[curr_rec_local]]
            dists = np.sum((Xn[idx] - last_rec_val) ** 2, axis=1)
            dists[visited_recs] = float("inf")
            curr_rec_local = np.argmin(dists)
            local_order.append(idx[curr_rec_local])
            visited_recs[curr_rec_local] = True

        ordered_indices.extend(local_order)
        ref_pt = Xn[local_order[-1]]

        if not all(visited_groups):
            dists_groups = np.sum((centroids - ref_pt) ** 2, axis=1)
            dists_groups[visited_groups] = float("inf")
            curr_group_idx = np.argmin(dists_groups)

    return np.array(ordered_indices)


# Refine a partition by ordering clusters along a path and solving the 1D dynamic program exactly.
def ordered_dp_refine(
    Xn: np.ndarray,
    labels: np.ndarray,
    k: int,
    swaps: int = 0,
    Xn_sq_norms: np.ndarray = None,
    rng_seed: int = 42,
    dp_max_starts: int = 32,
) -> np.ndarray:
    """
    Optimal 1D DP on a group-sorted order preserving multi-dimensional SSE.  [Step F]

    Groups are ordered along a single GNN path that starts at the record farthest
    from the global data centre.  The exact DP (run_dp_numba, O(n*kmax)) is then
    solved on that order.  The procedure is deterministic: no random restarts, so
    the result depends only on the input partition.  Complexity O(n*kmax) is cheap
    relative to CG/ILP; this is a safe, exact polish that never hurts and often
    certifies local optimality.
    """
    n = Xn.shape[0]
    d = Xn.shape[1]

    # --- Build group-preserving NPN (Nearest Point Next) order ---
    unique_labels = np.unique(labels)
    unique_labels = unique_labels[unique_labels >= 0]
    num_groups = len(unique_labels)
    if num_groups == 0:
        return labels

    # Sort indices by labels to build group_records and centroids in O(n log n)
    sort_idx = np.argsort(labels, kind="mergesort")
    sorted_labels = labels[sort_idx]
    valid = sorted_labels >= 0
    sort_idx = sort_idx[valid]
    sorted_labels = sorted_labels[valid]

    # Split the sorted indices
    change_idx = np.flatnonzero(np.diff(sorted_labels)) + 1
    split_groups = np.split(sort_idx, change_idx)

    centroids = np.zeros((num_groups, d))
    group_records = []
    for grp in split_groups:
        if len(grp) == 0:
            continue
        # grp holds original record indices, so the group label must be read
        # from labels (not from the label-sorted array).
        gi = len(group_records)
        centroids[gi] = Xn[grp].mean(axis=0)
        group_records.append((int(labels[grp[0]]), grp))

    # Deterministic multi-start over cluster starts.  Up to `dp_max_starts`
    # clusters are used as path starts, in descending order of centroid distance
    # from the global data centre, and each start is tried with both entry rules
    # (farthest record or record nearest the centre).  After entering the first
    # cluster, the path follows the NPN rule: visit every record of the current
    # cluster, then jump to the nearest record of the nearest unvisited cluster.
    # The DP is run on every order and the best partition is kept.  This is fully
    # deterministic (no random restarts) and at least as strong as the former
    # random multi-start, while remaining cheap relative to the CPLEX phases:
    # O(min(M, dp_max_starts) * n * k) work.
    mean_X = np.mean(Xn, axis=0)
    centroid_d2 = np.sum((centroids - mean_X) ** 2, axis=1)
    starts_to_try = [
        (int(gi), bool(ff))
        for gi in np.argsort(-centroid_d2, kind="mergesort")
        for ff in (True, False)
    ]
    if dp_max_starts and dp_max_starts > 0:
        starts_to_try = starts_to_try[: 2 * dp_max_starts]

    best_sse = np.inf
    best_new_labels = None
    best_ordered_indices = None

    if Xn_sq_norms is None:
        Xn_sq_norms = np.sum(Xn * Xn, axis=1)

    for start_group_idx, start_from_farthest in starts_to_try:
        ordered_indices = get_gnn_ordering(
            Xn,
            group_records,
            centroids,
            num_groups,
            start_group_idx,
            mean_X,
            start_from_farthest=start_from_farthest,
        )

        if swaps > 0:
            # Seeded: the perturbation must be reproducible for a given rng_seed.
            rng = np.random.default_rng(rng_seed)
            for _ in range(swaps):
                i, j = rng.integers(n, size=2)
                ordered_indices[i], ordered_indices[j] = (
                    ordered_indices[j],
                    ordered_indices[i],
                )

        cum_norm = np.zeros(n + 1)
        cum_coord = np.zeros((n + 1, d))
        sq_norms = Xn_sq_norms[ordered_indices]
        cum_norm[1:] = np.cumsum(sq_norms)
        Xn_ordered = Xn[ordered_indices]
        cum_coord[1:] = np.cumsum(Xn_ordered, axis=0)

        dp, pred = run_dp_numba(n, k, cum_norm, cum_coord)

        if dp[n] < best_sse:
            best_sse = dp[n]
            # Backtrack
            new_labels = np.full(n, -1, dtype=int)
            label = 0
            i = n
            while i > 0:
                j = pred[i]
                new_labels[ordered_indices[j:i]] = label
                label += 1
                i = j
            best_new_labels = new_labels
            best_ordered_indices = ordered_indices

    old_sse = partition_sse_from_labels(Xn, labels)
    if best_new_labels is not None and best_sse < old_sse - 1e-12:
        return best_new_labels
    return labels


# Apply an improving cycle to the partition and update the affected structures.
def apply_cycle_and_update(
    labels_t: torch.Tensor, groups: List[torch.Tensor], res: dict
) -> Set[int]:
    if "global_records" in res:
        records = res["global_records"]
    else:
        cycle_groups = res["cycle_groups"]
        cycle_records = res["cycle_records"]
        L = len(cycle_groups)
        records = []
        for i in range(L):
            g = cycle_groups[i]
            local_r = cycle_records[i]
            records.append(groups[g][local_r].item())

    old_labels = labels_t[records].clone()
    new_labels = old_labels.clone()
    new_labels[:-1] = old_labels[1:]
    new_labels[-1] = old_labels[0]

    labels_t[records] = new_labels
    changed = set(old_labels.cpu().tolist())

    for g in changed:
        groups[g] = torch.nonzero(labels_t == g, as_tuple=False).flatten()

    return changed


# Solve the exact 1D two-partition problem for a pair of clusters.
def optimal_2partition_1d(
    X: torch.Tensor, k: int, kmax: int = None
) -> Tuple[Optional[torch.Tensor], float]:
    """1D centroid projection fallback for N > 14"""
    if kmax is None:
        kmax = 2 * k - 1
    N = X.shape[0]
    if N < 2 * k:
        return None, float("inf")

    Dim = X.shape[1]
    X_mean = X.mean(dim=0)
    X_c = X - X_mean
    SST = (X_c**2).sum()

    v = torch.ones(Dim, device=X.device, dtype=X.dtype)
    for _ in range(10):
        v = torch.matmul(X_c.T, torch.matmul(X_c, v))
        v_norm = torch.norm(v)
        if v_norm > 1e-8:
            v = v / v_norm

    proj = torch.matmul(X_c, v)
    sort_idx = torch.argsort(proj, stable=True)

    best_obj_t = torch.tensor(-1.0, device=X.device)
    best_split_t = torch.zeros(1, dtype=torch.long, device=X.device)

    start_split = max(k, N - kmax)
    end_split = min(kmax, N - k)

    for split in range(start_split, end_split + 1):
        left_idx = sort_idx[:split]
        S_A = X_c[left_idx].sum(dim=0)
        norm_SA = (S_A**2).sum()
        obj = norm_SA * N / (split * (N - split))
        improved = obj > best_obj_t
        if improved.item():
            best_obj_t = obj
            best_split_t.fill_(split)

    if best_obj_t.item() <= 0.0:
        return None, float("inf")

    best_split = best_split_t.item()
    mask = torch.zeros(N, dtype=torch.bool, device=X.device)
    mask[sort_idx[:best_split]] = True
    min_sse = SST - best_obj_t
    return mask, min_sse.item()


# ---------------------------------------------------------------------------
# GPU-accelerated exact 2-partition + result memoization
# ---------------------------------------------------------------------------
# Cached integer combination index tensors (data-independent: depend only on
# (N, r)). Built once and reused for every 2-partition of that size. This is the
# dominant speedup for the small-cluster (N <= 14) exhaustive case: instead of a
# Python itertools loop per pair, all valid splits are scored in one batched GPU
# tensor operation. The result is EXACT (identical objective search space).
_COMBO_INDEX_CACHE = {}


# Generate index combinations used by the exhaustive pairwise partition solver.
def _combination_indices(N, r, device):
    key = (N, r)
    t = _COMBO_INDEX_CACHE.get(key)
    if t is None:
        import itertools

        idx = list(itertools.combinations(range(N), r))
        t = torch.tensor(idx, dtype=torch.long, device=device)
        _COMBO_INDEX_CACHE[key] = t
        return t
    if t.device != device:
        return t.to(device)
    return t


# Result cache for the full 2-partition solver, keyed by the actual record set so
# identical combined point sets (which recur across iterations, rounds and runs on
# the same dataset) are never re-solved. 100% quality-preserving: the solver is a
# pure function of the data subset. Bounded by _2PART_CACHE_MAX.
_2PART_CACHE = {}
_2PART_CACHE_MAX = 400000


# Cache a solved two-partition result for reuse across repeated calls.
def _2part_cache_put(key, result):
    """Insert into _2PART_CACHE with FIFO eviction (oldest 20%) once at capacity."""
    if len(_2PART_CACHE) >= _2PART_CACHE_MAX:
        for k in list(_2PART_CACHE.keys())[: _2PART_CACHE_MAX // 5]:
            del _2PART_CACHE[k]
    _2PART_CACHE[key] = result


# Solve the two-partition subproblem exhaustively for small subsets.
def optimal_2partition_exhaustive(
    X: torch.Tensor, k: int, kmax: int = None
) -> Tuple[Optional[torch.Tensor], float]:
    """
    Finds the exact optimal 2-partition of X into sets of size >= k and <= kmax.
    X: (N, d) tensor. Returns: (boolean mask of size N for set A, min_sse).

    For N <= 14 the search is done exactly by enumerating all valid splits in a
    single batched GPU operation (using cached combination indices). For larger N
    the 1D projection heuristic is used (already GPU). Results are identical to the
    prior exhaustive CPU implementation, but the small-N case is now GPU-leveraged.
    """
    if kmax is None:
        kmax = 2 * k - 1
    N, d = X.shape
    if N < 2 * k or N > 2 * kmax:
        return None, float("inf")

    if N > 14:
        return optimal_2partition_1d(X, k, kmax)

    X_c = X - X.mean(dim=0)
    SST = (X_c**2).sum()
    device = X.device

    best_obj_t = torch.tensor(-1.0, device=device)
    best_idx_t = torch.zeros(1, dtype=torch.long, device=device)
    best_r_t = torch.zeros(1, dtype=torch.long, device=device)

    start_r = max(k, N - kmax)
    end_r = min(kmax, N // 2)

    for r in range(start_r, end_r + 1):
        comb = _combination_indices(N, r, device)
        if comb.numel() == 0:
            continue
        S_A = X_c[comb].sum(dim=1)
        norm_SA = (S_A**2).sum(dim=1)
        obj = norm_SA * N / (r * (N - r))
        max_val, max_idx = obj.max(dim=0)
        improved = max_val > best_obj_t
        if improved.item():
            best_obj_t = max_val
            best_idx_t = max_idx
            best_r_t.fill_(r)

    if best_obj_t.item() <= 0.0:
        return None, float("inf")

    best_r = best_r_t.item()
    comb = _combination_indices(N, best_r, device)
    sel = comb[best_idx_t]
    mask = torch.zeros(N, dtype=torch.bool, device=device)
    mask[sel] = True
    min_sse = SST - best_obj_t
    return mask, min_sse.item()


# Reuse cached two-partition solutions when the same subset is encountered again.
def solve_2partition_cached(X: torch.Tensor, record_indices, k: int, kmax: int):
    if isinstance(record_indices, torch.Tensor):
        key_indices = (
            tuple(record_indices.cpu().tolist())
            if record_indices.is_cuda
            else tuple(record_indices.tolist())
        )
    else:
        key_indices = tuple(record_indices)
    key = (id(X), key_indices, k, kmax)
    cached = _2PART_CACHE.get(key)
    if cached is not None:
        return cached
    dev = X.device
    if isinstance(record_indices, torch.Tensor):
        X_combined = X[record_indices]
    else:
        X_combined = X[torch.tensor(record_indices, dtype=torch.long, device=dev)]
    mask, min_sse = optimal_2partition_exhaustive(X_combined, k, kmax)
    if mask is None:
        result = (None, min_sse)
    else:
        pos = tuple(torch.nonzero(mask, as_tuple=False).flatten().tolist())
        result = (pos, min_sse)
    _2part_cache_put(key, result)
    return result


# Solve many two-partition subproblems in a batched fashion for efficiency.
def solve_2partition_batch(
    X: torch.Tensor, records_list: List[torch.Tensor], k: int, kmax: int
):
    """
    Batched 2-partition solver (Option A: Lossless).
    Groups candidate record pairs by N_comb and solves all uncached pairs of the same
    N_comb in single batched GPU kernel launches. Returns a list of (pos, min_sse) matching records_list.
    Cache-key indices are built with a single GPU->CPU sync (one torch.cat).
    """
    n_items = len(records_list)
    results = [None] * n_items
    uncached_indices = []
    uncached_keys = []

    dev = X.device
    if n_items > 0:
        lens = [recs.numel() for recs in records_list]
        flat = torch.cat(records_list).cpu().tolist()  # single sync for all keys
        off = 0
        for idx in range(n_items):
            n = lens[idx]
            key_indices = tuple(flat[off : off + n])
            off += n
            key = (id(X), key_indices, k, kmax)
            cached = _2PART_CACHE.get(key)
            if cached is not None:
                results[idx] = cached
            else:
                uncached_indices.append(idx)
                uncached_keys.append(key)
    else:
        return results

    if not uncached_indices:
        return results

    # Group uncached by N_comb
    by_n = {}
    for pos_in_uncached, orig_idx in enumerate(uncached_indices):
        n_comb = len(records_list[orig_idx])
        by_n.setdefault(n_comb, []).append((orig_idx, pos_in_uncached))

    for n_comb, item_list in by_n.items():
        if n_comb <= 14:
            # Batched exhaustive small-N GPU solver
            B = len(item_list)
            batch_recs = torch.stack(
                [records_list[orig_idx] for orig_idx, _ in item_list]
            )  # (B, n_comb)
            X_batch = X[batch_recs]  # (B, n_comb, d)
            X_c = X_batch - X_batch.mean(dim=1, keepdim=True)
            SST = (X_c**2).sum(dim=(1, 2))  # (B,)

            best_obj = torch.full((B,), -1.0, device=dev, dtype=X.dtype)
            best_r = torch.zeros(B, dtype=torch.long, device=dev)
            best_comb_idx = torch.zeros(B, dtype=torch.long, device=dev)

            start_r = max(k, n_comb - kmax)
            end_r = min(kmax, n_comb // 2)

            for r in range(start_r, end_r + 1):
                comb = _combination_indices(n_comb, r, dev)  # (C, r)
                if comb.numel() == 0:
                    continue
                # X_c: (B, N, d) -> X_c[:, comb]: (B, C, r, d)
                S_A = X_c[:, comb].sum(dim=2)  # (B, C, d)
                norm_SA = (S_A**2).sum(dim=2)  # (B, C)
                obj = norm_SA * n_comb / (r * (n_comb - r))  # (B, C)
                max_val, max_idx = obj.max(dim=1)  # (B,), (B,)

                improved = max_val > best_obj
                best_obj = torch.where(improved, max_val, best_obj)
                best_r.masked_fill_(improved, r)
                best_comb_idx = torch.where(improved, max_idx, best_comb_idx)

            # Batch-extract positions: one .tolist() per (unique best_r) instead of
            # one .item()/.tolist() per solved item.
            best_obj_l = best_obj.tolist()
            best_r_l = best_r.tolist()
            best_comb_idx_l = best_comb_idx.tolist()
            SST_l = SST.tolist()

            solved_pos = {}  # b_idx -> tuple of positions
            for r in sorted(set(best_r_l)):
                idxs = [
                    bi for bi in range(B) if best_r_l[bi] == r and best_obj_l[bi] > 0.0
                ]
                if not idxs:
                    continue
                comb = _combination_indices(n_comb, r, dev)  # (C, r)
                sel_all = comb[
                    torch.tensor([best_comb_idx_l[bi] for bi in idxs], device=dev)
                ]  # (cnt, r)
                sel_l = sel_all.tolist()
                for bi, row in zip(idxs, sel_l):
                    solved_pos[bi] = tuple(sorted(row))

            for b_idx, (orig_idx, pos_in_uncached) in enumerate(item_list):
                b_obj = best_obj_l[b_idx]
                if b_obj <= 0.0:
                    res = (None, float("inf"))
                else:
                    res = (solved_pos[b_idx], SST_l[b_idx] - b_obj)
                key = uncached_keys[pos_in_uncached]
                _2part_cache_put(key, res)
                results[orig_idx] = res
        else:
            # Batched 1D heuristic solver for N > 14 (mirrors optimal_2partition_1d)
            B = len(item_list)
            batch_recs = torch.stack(
                [records_list[orig_idx] for orig_idx, _ in item_list]
            )  # (B, n_comb)
            X_batch = X[batch_recs]  # (B, Nn, d)
            Nn = X_batch.shape[1]
            Dim = X_batch.shape[2]

            X_c = X_batch - X_batch.mean(dim=1, keepdim=True)
            SST = (X_c**2).sum(dim=(1, 2))  # (B,)
            Xc_T = X_c.transpose(1, 2)  # (B, d, Nn)

            v = torch.ones(B, Dim, device=dev, dtype=X.dtype)
            for _ in range(10):
                xv = torch.bmm(X_c, v.unsqueeze(2)).squeeze(2)  # (B, Nn)
                v_new = torch.bmm(Xc_T, xv.unsqueeze(2)).squeeze(2)  # (B, d)
                v_norm = torch.norm(v_new, dim=1, keepdim=True)
                v = torch.where(v_norm > 1e-8, v_new / v_norm.clamp_min(1e-12), v)

            proj = torch.bmm(X_c, v.unsqueeze(2)).squeeze(2)  # (B, Nn)
            sort_idx = torch.argsort(proj, dim=1, stable=True)  # (B, Nn)

            X_sorted = torch.gather(
                X_c, 1, sort_idx.unsqueeze(-1).expand(-1, -1, Dim)
            )  # (B, Nn, d)
            cum = torch.cumsum(X_sorted, dim=1)  # (B, Nn, d)
            norm_SA = (cum**2).sum(dim=2)  # (B, Nn), col s-1 => norm of first s
            splits = torch.arange(1, Nn, device=dev, dtype=X.dtype).view(1, -1)
            obj = norm_SA[:, : Nn - 1] * Nn / (splits * (Nn - splits))  # (B, Nn-1)

            start_split = max(k, Nn - kmax)
            end_split = min(kmax, Nn - k)
            valid = (splits >= start_split) & (splits <= end_split)
            obj = obj.masked_fill(~valid, -1.0)

            best_obj, best_idx = obj.max(dim=1)  # first-max == sequential tie-break
            best_split = best_idx + 1

            best_obj_l = best_obj.tolist()
            best_split_l = best_split.tolist()
            SST_l = SST.tolist()
            sort_idx_l = sort_idx.cpu().tolist()

            for b_idx, (orig_idx, pos_in_uncached) in enumerate(item_list):
                b_obj = best_obj_l[b_idx]
                if b_obj <= 0.0:
                    res = (None, float("inf"))
                else:
                    b_split = int(best_split_l[b_idx])
                    sel = sort_idx_l[b_idx][:b_split]
                    res = (tuple(sorted(sel)), SST_l[b_idx] - b_obj)
                key = uncached_keys[pos_in_uncached]
                _2part_cache_put(key, res)
                results[orig_idx] = res

    return results


# Build a boolean mask for a set of selected positions.
def _mask_from_positions(pos, n, device):
    if not pos:
        return torch.zeros(n, dtype=torch.bool, device=device)
    if len(pos) == n:
        return torch.ones(n, dtype=torch.bool, device=device)
    if pos[-1] - pos[0] == len(pos) - 1:
        mask = torch.zeros(n, dtype=torch.bool, device=device)
        mask[pos[0] : pos[-1] + 1] = True
        return mask
    mask = torch.zeros(n, dtype=torch.bool, device=device)
    mask[torch.tensor(pos, dtype=torch.long, device=device)] = True
    return mask


# Build a centroid k-nearest-neighbor graph for pairwise consistency search.
def _gpu_centroid_knn(mu_t: torch.Tensor, max_nbrs: int) -> np.ndarray:
    """
    GPU centroid k-NN: nearest centroids by squared Euclidean distance (== Euclidean
    distance ordering) using the cached squared_cdist primitive + torch.topk. Returns a
    numpy int array of neighbor indices (self excluded), matching the sklearn interface
    used elsewhere. Exact (distance-monotonic): identical neighbors to sklearn, no CPU
    transfer and no sklearn fit. Device-agnostic (runs on CUDA when mu_t is on GPU).
    """
    M = mu_t.shape[0]
    if M <= 1:
        return np.arange(M, dtype=np.int64).reshape(M, 1)
    k = min(int(max_nbrs), max(1, M - 1))
    cent_dist = squared_cdist(mu_t, mu_t)
    cent_dist.fill_diagonal_(float("inf"))
    _, idx = torch.topk(cent_dist, k, dim=1, largest=False, sorted=True)
    return idx.cpu().numpy().astype(np.int64)


# Check whether each cluster pair can be improved by an optimal two-partition move.
def check_pairwise_consistency(
    X: torch.Tensor,
    labels_t: torch.Tensor,
    groups: List[torch.Tensor],
    k: int,
    limit: int = 50,
    active_groups: Set[int] = None,
    neighbor_indices: np.ndarray = None,
    kmax: int = None,
    centroids: torch.Tensor = None,
    X_sq_norms: torch.Tensor = None,
) -> Set[int]:
    """
    Iterates through spatially close cluster pairs and tests optimal 2-partitioning.
    Returns set of modified group indices.

    `centroids` (optional, on the same device as X) lets the caller reuse the
    centroids already held in mu_t instead of recomputing them via a GPU
    scatter_add on every call.
    """
    if kmax is None:
        kmax = 2 * k - 1

    M = len(groups)
    if M < 2:
        return set()

    if centroids is None:
        n_pts, d_pts = X.shape
        counts = torch.zeros(M, device=X.device, dtype=torch.float32)
        sums = torch.zeros(M, d_pts, device=X.device, dtype=X.dtype)
        ones = torch.ones(n_pts, device=X.device, dtype=X.dtype)
        counts.scatter_add_(0, labels_t, ones)
        sums.scatter_add_(0, labels_t[:, None].expand(-1, d_pts), X)
        centroids = sums / counts[:, None]
        centroids[counts == 0] = 0.0

    if neighbor_indices is None:
        indices = _gpu_centroid_knn(centroids, min(limit, M))
    else:
        indices = neighbor_indices[:, : min(limit, neighbor_indices.shape[1])]

    changed_in_batch = set()
    pairs_evaluated = 0
    improved_pairs = 0
    sse_delta_total = 0.0

    # ── Vectorized centered per-group SSE (avoids float32 catastrophic cancellation) ──
    pt_sq_err = ((X - centroids[labels_t]) ** 2).sum(dim=1)
    sse_t = torch.zeros(M, device=X.device, dtype=X.dtype)
    sse_t.scatter_add_(0, labels_t, pt_sq_err)
    group_lens = [len(g) for g in groups]
    sse_vec = sse_t.clamp_min(0.0).cpu().numpy()
    sse_values = {i: float(sse_vec[i]) for i in range(M)}

    def _curr_sse(gid):
        return sse_values[gid]

    groups_to_check = (
        sorted(active_groups)
        if (active_groups is not None and len(active_groups) < M)
        else range(M)
    )

    checked = set()

    for i in groups_to_check:
        if i in changed_in_batch:
            continue
        pts_i = groups[i]
        ni = group_lens[i]

        # Collect candidate pairs for cluster i
        cand_j_list = []
        cand_records_list = []
        cand_ni_nj_list = []
        cand_curr_sse_list = []

        for j in indices[i]:
            j = int(j)
            if j == i or j in changed_in_batch:
                continue
            a, b = (i, j) if i < j else (j, i)
            pair_key = a * M + b
            if pair_key in checked:
                continue
            checked.add(pair_key)

            pts_j = groups[j]
            nj = group_lens[j]
            n_comb = ni + nj
            if n_comb < 2 * k or n_comb > 2 * kmax:
                continue

            combined_records = torch.cat([pts_i, pts_j])
            curr_sse = _curr_sse(i) + _curr_sse(j)

            cand_j_list.append(j)
            cand_records_list.append(combined_records)
            cand_ni_nj_list.append((ni, nj, n_comb))
            cand_curr_sse_list.append(curr_sse)

        if not cand_records_list:
            continue

        # Solve all candidate pairs for group i in a single batched GPU launch
        batch_results = solve_2partition_batch(X, cand_records_list, k, kmax)

        # Process results in original order (Option A: Lossless)
        for idx_cand, (pos, min_sse) in enumerate(batch_results):
            j = cand_j_list[idx_cand]
            if j in changed_in_batch:
                continue

            pairs_evaluated += 1
            if pairs_evaluated % 1000 == 0:
                log_msg(
                    f"      [Pairwise Consistency] Evaluated {pairs_evaluated} pairs...",
                    level=2,
                )

            if pos is None:
                continue

            ni, nj, n_comb = cand_ni_nj_list[idx_cand]
            curr_sse = cand_curr_sse_list[idx_cand]

            # ── Pure-Python same-partition check (no GPU ops) ──
            if len(pos) == ni and pos[0] == 0 and pos[-1] == ni - 1:
                continue
            if len(pos) == nj and pos[0] == ni and pos[-1] == n_comb - 1:
                continue

            if n_comb <= 14 and min_sse >= curr_sse - 1e-5:
                continue

            # ── Build mask and recompute exact SSE ──
            combined_records = cand_records_list[idx_cand]
            mask_A = _mask_from_positions(pos, n_comb, X.device)
            mask_B = ~mask_A
            pts_A = combined_records[mask_A]
            pts_B = combined_records[mask_B]

            new_c_A = X[pts_A].mean(dim=0)
            new_c_B = X[pts_B].mean(dim=0)
            new_sse = ((X[pts_A] - new_c_A) ** 2).sum() + (
                (X[pts_B] - new_c_B) ** 2
            ).sum()

            if new_sse < curr_sse - 1e-5:
                labels_t[pts_A] = i
                labels_t[pts_B] = j

                pts_A, _ = torch.sort(pts_A)
                pts_B, _ = torch.sort(pts_B)
                groups[i] = pts_A
                groups[j] = pts_B
                group_lens[i] = len(pts_A)
                group_lens[j] = len(pts_B)

                changed_in_batch.add(i)
                changed_in_batch.add(j)
                improved_pairs += 1
                sse_delta_total += curr_sse - new_sse.item()

                break

    if improved_pairs > 0:
        log_msg(
            f"      [Pairwise Consistency] Evaluated {pairs_evaluated} pairs | Re-partitioned {improved_pairs} cluster pairs (dSSE=-{sse_delta_total:.8f}, level=2)"
        )
        return changed_in_batch

    return set()


# Construct the cluster move graph used by the optional spatial move-graph refinement.
def build_move_graph(
    Xn,
    labels,
    k,
    kmax,
    centroids,
    sizes,
    groups_np,
    edge_cache,
    changed_groups,
    num_nbrs=15,
    neighbor_indices=None,
):
    """
    Builds or updates the directed move graph with changed-cluster optimization and spatial neighbor pruning.
    Returns:
        nodes: list of node tuples (G_i, A_i, sum_i, size_i, sq_sum_i)
        adj: adjacency list for the move graph
    """
    N = len(groups_np)
    Xn_sq_norms = np.sum(Xn**2, axis=1)

    # 1. Generate nodes for all groups
    nodes = []
    nodes_by_group = [[] for _ in range(N)]
    for g in range(N):
        pts = groups_np[g]
        sz = len(pts)
        if sz == 0:
            continue
        # Single nodes
        for p in pts:
            nodes_by_group[g].append(len(nodes))
            nodes.append((g, (p,), Xn[p], 1, Xn_sq_norms[p]))
        # Pair nodes
        if sz >= 2:
            for p1, p2 in combinations(pts, 2):
                nodes_by_group[g].append(len(nodes))
                nodes.append(
                    (g, (p1, p2), Xn[p1] + Xn[p2], 2, Xn_sq_norms[p1] + Xn_sq_norms[p2])
                )

    num_nodes = len(nodes)

    # 2. Clean cache entries involving changed groups
    keys_to_remove = [
        key
        for key in edge_cache
        if key[0][0] in changed_groups or key[1][0] in changed_groups
    ]
    for key in keys_to_remove:
        del edge_cache[key]

    # 3. Find spatial neighbors for each group to restrict edges
    num_nbrs_clamped = min(num_nbrs, N)
    if neighbor_indices is None or changed_groups != set(range(N)):
        centroids_t = torch.tensor(
            centroids,
            dtype=torch.float32,
            device=Xn.device if hasattr(Xn, "device") else "cpu",
        )
        neighbor_indices = _gpu_centroid_knn(centroids_t, num_nbrs_clamped)
    else:
        neighbor_indices = neighbor_indices[:, :num_nbrs_clamped]

    # Precompute metadata for all nodes using vectorized numpy operations
    node_group = np.array([node[0] for node in nodes], dtype=int)
    node_size = np.array([node[3] for node in nodes], dtype=int)
    node_sum = np.array([node[2] for node in nodes])
    node_sq_sum = np.array([node[4] for node in nodes])

    # 4. Build adjacency list
    adj = [[] for _ in range(num_nodes)]
    for u_idx in range(num_nodes):
        u_node = nodes[u_idx]
        G_u, A_u, sum_u, size_u, sq_sum_u = u_node
        u_content = (G_u, A_u)

        # Only evaluate edges to nodes in neighboring clusters of G_u
        target_groups = neighbor_indices[G_u]
        candidate_v_indices = []
        for G_v in target_groups:
            if G_v != G_u:
                candidate_v_indices.extend(nodes_by_group[G_v])

        if not candidate_v_indices:
            continue

        candidate_v_indices = np.array(candidate_v_indices, dtype=int)

        # Split candidate_v_indices into cached and query
        query_v_indices = []
        cached_weights = []
        cached_v_indices = []

        for v_idx in candidate_v_indices:
            v_node = nodes[v_idx]
            v_content = (v_node[0], v_node[1])
            key = (u_content, v_content)
            if key in edge_cache:
                cached_v_indices.append(v_idx)
                cached_weights.append(edge_cache[key])
            else:
                query_v_indices.append(v_idx)

        # For cached ones, add to adj list if weight < inf
        for v_idx, w in zip(cached_v_indices, cached_weights):
            if w < float("inf"):
                adj[u_idx].append((v_idx, w))

        # For query ones, compute in a vectorized manner
        if query_v_indices:
            query_v_indices = np.array(query_v_indices, dtype=int)
            v_G = node_group[query_v_indices]
            v_sum = node_sum[query_v_indices]
            v_size = node_size[query_v_indices]
            v_n = sizes[v_G]

            m_gain = size_u - v_size
            n_v_new = v_n + m_gain

            valid_mask = (n_v_new >= k) & (n_v_new <= kmax)

            # 1. Handle invalid ones: set cache to inf
            invalid_indices = query_v_indices[~valid_mask]
            for v_val in invalid_indices:
                v_node = nodes[v_val]
                edge_cache[(u_content, (v_node[0], v_node[1]))] = float("inf")

            # 2. Handle valid ones: compute exact SSE change weights, set cache, and add to adj
            valid_indices = query_v_indices[valid_mask]
            if len(valid_indices) > 0:
                v_G_valid = v_G[valid_mask]
                v_n_valid = v_n[valid_mask]
                n_v_new_valid = n_v_new[valid_mask]

                # Vectorized exact weight calculation
                v_sq_sum = node_sq_sum[valid_indices]
                mu_target = centroids[v_G_valid]

                sum_u_dist = (
                    sq_sum_u
                    - 2.0 * np.dot(mu_target, sum_u)
                    + size_u * np.sum(mu_target**2, axis=1)
                )
                sum_v_dist = (
                    v_sq_sum
                    - 2.0 * np.sum(mu_target * v_sum[valid_mask], axis=1)
                    + v_size[valid_mask] * np.sum(mu_target**2, axis=1)
                )

                S_net = sum_u - v_sum[valid_mask]
                m_diff = size_u - v_size[valid_mask]
                centroid_term = (
                    np.sum((S_net - m_diff[:, None] * mu_target) ** 2, axis=1)
                    / n_v_new_valid
                )

                weights = sum_u_dist - sum_v_dist - centroid_term

                for idx_in_valid, v_val in enumerate(valid_indices):
                    w = float(weights[idx_in_valid])
                    v_node = nodes[v_val]
                    edge_cache[(u_content, (v_node[0], v_node[1]))] = w
                    if w < float("inf"):
                        adj[u_idx].append((v_val, w))

    return nodes, adj


@njit
def run_spfa_numba(num_nodes, head, dests, weights):
    dist = np.zeros(num_nodes, dtype=np.float64)
    parent = np.full(num_nodes, -1, dtype=np.int32)
    in_queue = np.zeros(num_nodes, dtype=np.bool_)
    count = np.zeros(num_nodes, dtype=np.int32)

    queue = np.empty(num_nodes, dtype=np.int32)
    head_q = 0
    tail_q = 0
    q_size = 0

    for i in range(num_nodes):
        queue[tail_q] = i
        tail_q = (tail_q + 1) % num_nodes
        in_queue[i] = True
        q_size += 1

    cycle_nodes = np.empty(num_nodes + 1, dtype=np.int32)

    while q_size > 0:
        u = queue[head_q]
        head_q = (head_q + 1) % num_nodes
        q_size -= 1
        in_queue[u] = False

        start_idx = head[u]
        end_idx = head[u + 1]
        for idx in range(start_idx, end_idx):
            v = dests[idx]
            w = weights[idx]
            if dist[u] + w < dist[v] - 1e-8:
                dist[v] = dist[u] + w
                parent[v] = u
                if not in_queue[v]:
                    queue[tail_q] = v
                    tail_q = (tail_q + 1) % num_nodes
                    q_size += 1
                    in_queue[v] = True
                    count[v] += 1
                    if count[v] > num_nodes:
                        curr = v
                        for _ in range(num_nodes):
                            if parent[curr] != -1:
                                curr = parent[curr]

                        visited = np.zeros(num_nodes, dtype=np.bool_)
                        path_idx = 0
                        while not visited[curr]:
                            visited[curr] = True
                            cycle_nodes[path_idx] = curr
                            path_idx += 1
                            curr = parent[curr]
                            if curr == -1:
                                break

                        loop_start = curr
                        loop_start_idx = -1
                        for p in range(path_idx):
                            if cycle_nodes[p] == loop_start:
                                loop_start_idx = p
                                break
                        if loop_start_idx != -1:
                            ret_len = path_idx - loop_start_idx
                            ret = np.empty(ret_len, dtype=np.int32)
                            idx_ret = 0
                            for p in range(loop_start_idx, path_idx):
                                ret[idx_ret] = cycle_nodes[p]
                                idx_ret += 1
                            return ret[::-1]
                        break
    return np.empty(0, dtype=np.int32)


# Detect whether the current move graph contains a negative cycle.
def detect_negative_cycle(nodes, adj):
    """
    Detects negative cycles in the move graph using SPFA, falls back to backtracking DFS
    to guarantee a simple cycle of distinct clusters.
    """
    num_nodes = len(nodes)

    # Convert adj to CSR format for Numba compatibility
    head = np.zeros(num_nodes + 1, dtype=np.int32)
    for u in range(num_nodes):
        head[u + 1] = head[u] + len(adj[u])

    total_edges = head[-1]
    dests = np.empty(total_edges, dtype=np.int32)
    weights = np.empty(total_edges, dtype=np.float64)

    edge_idx = np.zeros(num_nodes, dtype=np.int32)
    for u in range(num_nodes):
        start = head[u]
        for v, w in adj[u]:
            offset = start + edge_idx[u]
            dests[offset] = v
            weights[offset] = w
            edge_idx[u] += 1

    spfa_cycle_np = run_spfa_numba(num_nodes, head, dests, weights)
    if len(spfa_cycle_np) == 0:
        return None

    spfa_cycle = list(spfa_cycle_np)
    clusters = [nodes[n_idx][0] for n_idx in spfa_cycle]
    if len(clusters) == len(set(clusters)):
        return spfa_cycle

    visited_clusters = {}
    path = []

    def dfs(u, current_cost, start_node):
        path.append(u)
        visited_clusters[nodes[u][0]] = u

        for v, w in adj[u]:
            cluster_v = nodes[v][0]
            if cluster_v in visited_clusters:
                if v == start_node:
                    if current_cost + w < -1e-8:
                        return list(path)
            else:
                res = dfs(v, current_cost + w, start_node)
                if res is not None:
                    return res

        path.pop()
        del visited_clusters[nodes[u][0]]
        return None

    for start_node in spfa_cycle:
        visited_clusters.clear()
        path.clear()
        res = dfs(start_node, 0.0, start_node)
        if res is not None:
            return res

    visited_clusters = {}
    path = []

    def dfs_global(u, current_cost, start_node):
        path.append(u)
        visited_clusters[nodes[u][0]] = u

        for v, w in adj[u]:
            cluster_v = nodes[v][0]
            if cluster_v in visited_clusters:
                if v == start_node:
                    if current_cost + w < -1e-8:
                        return list(path)
            else:
                if len(path) < 10:
                    res = dfs_global(v, current_cost + w, start_node)
                    if res is not None:
                        return res

        path.pop()
        del visited_clusters[nodes[u][0]]
        return None

    for start_node in range(num_nodes):
        visited_clusters.clear()
        path.clear()
        res = dfs_global(start_node, 0.0, start_node)
        if res is not None:
            return res

    return None


# Apply a discovered negative cycle to the labels of the move graph.
def apply_cycle(labels, cycle, nodes):
    """
    Applies the point transfers represented by the cycle.
    """
    L = len(cycle)
    new_labels = labels.copy()
    for i in range(L):
        curr_node_idx = cycle[i]
        next_node_idx = cycle[(i + 1) % L]
        G_next = nodes[next_node_idx][0]
        A_curr = nodes[curr_node_idx][1]
        new_labels[list(A_curr)] = G_next
    return new_labels


# Cancel negative cycles in the move graph to improve the partition.
def cancel_negative_cycles(
    Xn, labels, k, kmax, num_nbrs=15, neighbor_indices=None, changed_groups=None
):
    """
    Repeatedly builds the move graph, detects negative cycles, and applies them
    until no further improving cycles are found.
    Handles both NumPy arrays and PyTorch tensors.
    """
    is_torch = isinstance(labels, torch.Tensor)
    if is_torch:
        device = labels.device
        labels_np = labels.detach().cpu().numpy()
    else:
        labels_np = labels

    n = Xn.shape[0]
    N = int(labels_np.max() + 1)

    edge_cache = {}
    if changed_groups is None:
        changed_groups = set(range(N))
    else:
        changed_groups = set(changed_groups)

    curr_labels = labels_np.copy()
    curr_sse = partition_sse_from_labels(Xn, curr_labels)

    iter_cnt = 0
    while True:
        iter_cnt += 1
        if VERBOSE_LEVEL >= 2:
            log_msg(f"      [Move Graph] Iter {iter_cnt}: Building graph...", level=2)

        # Sort indices by labels to build groups_np in O(n log n)
        sort_idx = np.argsort(curr_labels)
        sorted_labels = curr_labels[sort_idx]
        change_idx = np.flatnonzero(np.diff(sorted_labels)) + 1
        split_groups = np.split(sort_idx, change_idx)

        # Efficient Group Indexing: np.bincount + np.split with cumulative sums
        counts = np.bincount(curr_labels, minlength=N)
        splits = np.cumsum(counts)[:-1]
        groups_np = np.split(sort_idx, splits)

        # Vectorized sizes and centroids computation
        sizes = np.bincount(curr_labels, minlength=N)
        centroids = np.zeros((N, Xn.shape[1]))
        np.add.at(centroids, curr_labels, Xn)
        safe_sizes = np.where(sizes == 0, 1, sizes)[:, None]
        centroids /= safe_sizes

        nodes, adj = build_move_graph(
            Xn,
            curr_labels,
            k,
            kmax,
            centroids,
            sizes,
            groups_np,
            edge_cache,
            changed_groups,
            num_nbrs=num_nbrs,
            neighbor_indices=neighbor_indices,
        )

        if VERBOSE_LEVEL >= 2:
            log_msg(
                f"      [Move Graph] Iter {iter_cnt}: Graph built ({len(nodes)} nodes). Detecting cycles...",
                level=2,
            )

        cycle = detect_negative_cycle(nodes, adj)
        if cycle is None:
            if VERBOSE_LEVEL >= 2:
                log_msg(f"      [Move Graph] Converged.", level=2)
            break

        new_labels = apply_cycle(curr_labels, cycle, nodes)
        new_sse = partition_sse_from_labels(Xn, new_labels)

        if new_sse < curr_sse - 1e-8:
            curr_labels = new_labels
            curr_sse = new_sse
            changed_groups = {nodes[node_idx][0] for node_idx in cycle}
            if VERBOSE_LEVEL >= 2:
                log_msg(
                    f"      [Move Graph] Iter {iter_cnt}: Applied cycle of length {len(cycle)}. dSSE={curr_sse - new_sse:.8f}",
                    level=2,
                )
        else:
            break

    if is_torch:
        return torch.tensor(curr_labels, dtype=torch.long, device=device), curr_sse
    else:
        return curr_labels, curr_sse


# --- EXTRACTED FROM lb08.py ---


# Initialize lightweight SSE helper data for fast local-group evaluations.
def init_fast_sse(X):
    global _X, _row_norms_sq
    _X = X
    _row_norms_sq = np.sum(X**2, axis=1)


# Compute the SSE for a single candidate group using precomputed helper data.
def fast_group_sse(indices):
    """Calculates the Sum of Squared Errors for a group of indices in X (vectorized)."""
    if len(indices) == 0:
        return 0.0
    sum_vectors = np.sum(_X[indices], axis=0)
    sum_sq_norms = np.sum(_row_norms_sq[indices])
    return sum_sq_norms - np.sum(sum_vectors**2) / len(indices)


# Form small local groups around selected records to seed pricing or local search.
def get_optimized_local_groups(X, dist, k, m_factor=3, records=None):
    """
    For each record, finds an optimized neighborhood group of size k using local search.
    'm_factor' controls the size of the initial neighborhood considered.
    Ties in nearest neighbors are handled deterministically.

    If `records` is given (a sequence of record indices), groups are generated only
    for those records. This is used to cap the number of local-neighborhood columns
    fed to the MILP (one column is produced per record, so for large n this is the
    dominant source of columns); sampling records both shrinks the MILP and speeds
    up the generation itself.
    """
    n, d = X.shape
    m = min(n - 1, m_factor * k)

    if records is None:
        records = range(n)

    candidate_groups = []

    for i in records:
        sorted_neighbors = np.lexsort((np.arange(n), dist[i]))
        sorted_neighbors = sorted_neighbors[sorted_neighbors != i]

        G = [i] + list(sorted_neighbors[: k - 1])
        G = list(dict.fromkeys(G))

        current_sse = fast_group_sse(G)

        improved = True
        while improved:
            improved = False
            selected_without_i = [idx for idx in G if idx != i]
            unselected_candidates = [
                idx for idx in sorted_neighbors[:m] if idx not in G
            ]

            best_sse = current_sse
            best_G = G

            for record_to_remove in selected_without_i:
                for record_to_add in unselected_candidates:
                    G_new = [idx for idx in G if idx != record_to_remove] + [
                        record_to_add
                    ]
                    new_sse = fast_group_sse(G_new)

                    if new_sse < best_sse:
                        best_sse = new_sse
                        best_G = G_new
                        improved = True

            G = best_G
            current_sse = best_sse

        candidate_groups.append({"anchor": i, "indices": sorted(G), "sse": current_sse})

    return candidate_groups


@njit
def fast_group_sse_numba_inline(X, G, g_size):
    if g_size == 0:
        return 0.0
    d = X.shape[1]
    sum_val = 0.0
    for j in range(d):
        col_sum = 0.0
        for i in range(g_size):
            col_sum += X[G[i], j]
        mean = col_sum / g_size
        for i in range(g_size):
            diff = X[G[i], j] - mean
            sum_val += diff * diff
    return sum_val


def build_pricing_neighbors(dist: np.ndarray, neighbor_limit: int) -> np.ndarray:
    """Precompute deterministic tie-broken nearest neighbors once for CG pricing."""
    n = dist.shape[0]
    m = min(int(neighbor_limit), max(1, n - 1))
    nbrs = np.empty((n, m), dtype=np.int32)
    idx_tie = np.arange(n, dtype=np.int32)
    for i in range(n):
        order = np.lexsort((idx_tie, dist[i]))
        cnt = 0
        for j in order:
            if j != i:
                nbrs[i, cnt] = j
                cnt += 1
                if cnt == m:
                    break
    return nbrs


@njit(parallel=True)
def run_pricing_numba(X, nbr_table, lambdas, k):
    n = X.shape[0]
    neighbor_limit = nbr_table.shape[1]
    groups_out = np.full((n, 2 * k), -1, dtype=np.int32)
    rc_out = np.zeros(n, dtype=np.float64)
    sse_out = np.zeros(n, dtype=np.float64)

    for i in prange(n):
        N_i = nbr_table[i]

        G = np.empty(2 * k, dtype=np.int32)
        G[0] = i
        for j in range(k - 1):
            G[j + 1] = N_i[j]
        g_size = k

        current_rc = fast_group_sse_numba_inline(X, G, g_size)
        for j in range(g_size):
            current_rc -= lambdas[G[j]]

        improved = True
        max_iters = 100
        iter_count = 0
        while improved and iter_count < max_iters:
            iter_count += 1
            improved = False
            best_rc = current_rc

            best_g_size = g_size
            best_G = G.copy()

            # 1. Try Swap
            for r_idx in range(1, g_size):
                to_remove = G[r_idx]
                for a_idx in range(neighbor_limit):
                    to_add = N_i[a_idx]
                    in_G = False
                    for p in range(g_size):
                        if G[p] == to_add:
                            in_G = True
                            break
                    if in_G:
                        continue

                    old_val = G[r_idx]
                    G[r_idx] = to_add
                    rc_new = fast_group_sse_numba_inline(X, G, g_size)
                    for p in range(g_size):
                        rc_new -= lambdas[G[p]]
                    G[r_idx] = old_val

                    if rc_new < best_rc:
                        best_rc = rc_new
                        best_G = G.copy()
                        best_G[r_idx] = to_add
                        best_g_size = g_size
                        improved = True

            # 2. Try Add (up to 2k-1)
            if g_size < 2 * k - 1:
                for a_idx in range(neighbor_limit):
                    to_add = N_i[a_idx]
                    in_G = False
                    for p in range(g_size):
                        if G[p] == to_add:
                            in_G = True
                            break
                    if in_G:
                        continue

                    G[g_size] = to_add
                    rc_new = fast_group_sse_numba_inline(X, G, g_size + 1)
                    for p in range(g_size + 1):
                        rc_new -= lambdas[G[p]]

                    if rc_new < best_rc:
                        best_rc = rc_new
                        best_G = G.copy()
                        best_G[g_size] = to_add
                        best_g_size = g_size + 1
                        improved = True

            # 3. Try Remove (down to k)
            if g_size > k:
                for r_idx in range(1, g_size):
                    temp_G = np.empty(2 * k, dtype=np.int32)
                    temp_idx = 0
                    for p in range(g_size):
                        if p != r_idx:
                            temp_G[temp_idx] = G[p]
                            temp_idx += 1

                    rc_new = fast_group_sse_numba_inline(X, temp_G, g_size - 1)
                    for p in range(g_size - 1):
                        rc_new -= lambdas[temp_G[p]]

                    if rc_new < best_rc:
                        best_rc = rc_new
                        best_G = temp_G
                        best_g_size = g_size - 1
                        improved = True

            if improved:
                G = best_G
                g_size = best_g_size
                current_rc = best_rc

        if current_rc < -1e-4:
            rc_out[i] = current_rc
            sse_out[i] = fast_group_sse_numba_inline(X, G, g_size)
            for j in range(g_size):
                groups_out[i, j] = G[j]

    return groups_out, rc_out, sse_out


# Solve the pricing problem using a local search over nearby candidate groups.
def solve_pricing_local_search(
    X, dist, lambdas, k, neighbor_limit=30, nbr_table=None
):
    """
    PRICING subproblem for Column Generation (Step E).  [CPU / Numba]

    Searches for new columns g with negative reduced cost:
      RC_g = SSE_g - sum_{j in g} lambda_j
    Uses a parallelized Numba local search (run_pricing_numba) over a precomputed
    deterministic k-NN table for each record to minimize reduced cost.
    """
    if nbr_table is None:
        nbr_table = build_pricing_neighbors(dist, neighbor_limit)
    groups_out, rc_out, sse_out = run_pricing_numba(X, nbr_table, lambdas, k)

    new_columns = []
    min_rc_found = 0.0
    for i in range(X.shape[0]):
        if rc_out[i] < -1e-4:
            row = groups_out[i]
            g = list(row[row != -1])
            new_columns.append({"anchor": i, "indices": sorted(g), "sse": sse_out[i]})
            min_rc_found = min(min_rc_found, rc_out[i])

    return new_columns, min_rc_found


# Solve the restricted master problem using CPLEX to obtain dual values for pricing.
def solve_rmp_cplex(pool, n):
    """Solves the Restricted Master Problem (LP relaxation) using CPLEX."""
    mdl = DocplexModel(name="RMP")
    mdl.parameters.mip.display = 0
    _set_cplex_param(mdl, "threads", 1)
    _set_cplex_param(mdl, "parallel", 1, alternate_path="parallelmode")
    _set_cplex_param(mdl, "randomseed", DETERMINISTIC_SEED)
    num_groups = len(pool)
    y = mdl.continuous_var_list(num_groups, lb=0.0, ub=1.0, name="y")

    mdl.minimize(mdl.sum(pool[j]["sse"] * y[j] for j in range(num_groups)))

    rec_to_groups = [[] for _ in range(n)]
    for j, g in enumerate(pool):
        for idx in g["indices"]:
            rec_to_groups[idx].append(j)

    constraints = []
    for i in range(n):
        c_i = mdl.add_constraint(
            mdl.sum(y[j] for j in rec_to_groups[i]) >= 1.0, f"cover_{i}"
        )
        constraints.append(c_i)

    sol = mdl.solve()
    if sol:
        rmp_obj = sol.get_objective_value()
        lambdas = np.array([mdl.dual_values(constraints)[i] for i in range(n)])
        return rmp_obj, lambdas


# Persist a CPLEX-based RMP solver across repeated column-generation iterations.
class _PersistentRMPCPLEX:
    """Persistent warm-started CPLEX set-covering LP (y_j >= 0).

    Uses the raw CPLEX Python API for true incremental column addition and
    dual-simplex warm-start re-solves across column-generation iterations.
    """

    def __init__(self, n):
        import cplex

        self.n = int(n)
        self.cpx = cplex.Cplex()
        self.cpx.set_log_stream(None)
        self.cpx.set_error_stream(None)
        self.cpx.set_warning_stream(None)
        self.cpx.set_results_stream(None)
        self.cpx.parameters.threads.set(1)
        self.cpx.parameters.parallel.set(1)
        self.cpx.parameters.randomseed.set(DETERMINISTIC_SEED)
        self.cpx.parameters.simplex.tolerances.feasibility.set(1e-9)
        self.cpx.parameters.simplex.tolerances.optimality.set(1e-9)
        self.cpx.objective.set_sense(self.cpx.objective.sense.minimize)
        self.cpx.linear_constraints.add(
            rhs=[1.0] * self.n,
            senses=["G"] * self.n,
        )
        self.col_count = 0
        self.y = []  # tracks number of columns added for caller compatibility

    def add_columns(self, pool, indices):
        """Append the columns at `indices` (into `pool`) as new RMP variables."""
        idx_list = list(indices)
        if not idx_list:
            return
        objs = [float(pool[j]["sse"]) for j in idx_list]
        lbs = [0.0] * len(idx_list)
        cols = [
            [[int(i) for i in pool[j]["indices"]], [1.0] * len(pool[j]["indices"])]
            for j in idx_list
        ]
        self.cpx.variables.add(obj=objs, lb=lbs, columns=cols)
        self.col_count += len(idx_list)
        self.y.extend([None] * len(idx_list))

    def solve(self):
        self.cpx.solve()
        status = self.cpx.solution.get_status()
        if status != self.cpx.solution.status.optimal:
            raise RuntimeError(
                f"RMP CPLEX solve failed: status={status} ({self.cpx.solution.get_status_string()})"
            )
        rmp_obj = float(self.cpx.solution.get_objective_value())
        lambdas = np.maximum(
            0.0, np.array(self.cpx.solution.get_dual_values(), dtype=np.float64)
        )
        primal = np.array(self.cpx.solution.get_values(), dtype=np.float64)
        return rmp_obj, lambdas, primal


# Persist a SciPy-based RMP solver as a fallback when CPLEX is unavailable.
class _PersistentRMPSciPy:
    """Persistent RMP solver using SciPy/HiGHS with incremental column construction and basis reuse."""

    def __init__(self, n: int):
        self.n = n
        self.col_count = 0
        self.rows = []
        self.cols = []
        self.c_list = []

    def add_columns(self, pool: List[dict], start_idx: int):
        for j in range(start_idx, len(pool)):
            g = pool[j]
            self.c_list.append(float(g["sse"]))
            for idx in g["indices"]:
                self.rows.append(int(idx))
                self.cols.append(j)
        self.col_count = len(pool)

    def solve(self):
        from scipy.sparse import csc_matrix

        num_groups = self.col_count
        c = np.array(self.c_list, dtype=float)
        A_ub = csc_matrix(
            (np.full(len(self.rows), -1.0), (self.rows, self.cols)),
            shape=(self.n, num_groups),
        )
        b_ub = -np.ones(self.n)
        bounds = [(0.0, 1.0)] * num_groups
        res = linprog(
            c,
            A_ub=A_ub,
            b_ub=b_ub,
            bounds=bounds,
            method="highs",
            options={"presolve": True},
        )
        if not res.success:
            raise RuntimeError("RMP SciPy/HiGHS solve failed: " + str(res.message))
        rmp_obj = float(res.fun)
        lambdas = np.maximum(0.0, -np.asarray(res.ineqlin.marginals, dtype=float))
        primal = np.asarray(res.x, dtype=float)
        return rmp_obj, lambdas, primal


# Solve the RMP with either CPLEX or SciPy depending on the available solver.
def solve_rmp(pool, n, use_cplex):
    """RMP (restricted master problem) LP solver with duals for column-generation pricing.

    Uses CPLEX when requested and available; otherwise falls back to SciPy/HiGHS,
    which returns duals via ``res.ineqlin.marginals``. The LP optimum is unique, so
    the bound/partition quality is identical across backends.

    Returns: (rmp_obj, lambdas, primal_vars) where primal_vars is the column
    activity vector (y_j) indicating which columns are active in the RMP solution.
    """
    if use_cplex and HAS_CPLEX:
        return solve_rmp_cplex(pool, n)
    num_groups = len(pool)
    c = np.array([float(g["sse"]) for g in pool])
    # Build A_ub (record x column, -1 where record in column) as a SPARSE CSC matrix.
    # Each column covers only ~k of n records, so the matrix is ~k/n dense (e.g.
    # 9000x9000 with 0.03% fill). A dense n x num_groups array would be ~650 MB
    # allocated on EVERY CG iteration (default 'auto' solver path) -- a major
    # bottleneck. The sparse form is identical mathematically and far faster in HiGHS.
    from scipy.sparse import csc_matrix

    rows = []
    cols = []
    for j, g in enumerate(pool):
        for idx in g["indices"]:
            rows.append(int(idx))
            cols.append(j)
    A_ub = csc_matrix((np.full(len(rows), -1.0), (rows, cols)), shape=(n, num_groups))
    b_ub = -np.ones(n)
    bounds = [(0.0, 1.0)] * num_groups
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError("RMP SciPy/HiGHS solve failed: " + str(res.message))
    rmp_obj = float(res.fun)
    lambdas = np.maximum(0.0, -np.asarray(res.ineqlin.marginals, dtype=float))
    primal = np.asarray(res.x, dtype=float)  # column activities y_j
    return rmp_obj, lambdas, primal


# ==============================================================================
# OPTIMAL39 SPECIFIC ILP SOLVER
# ==============================================================================
def _map_cplex_status(raw_status, ilp_time_limit=0):
    """Map a raw CPLEX/docplex solve-status string to one of the journal
    categories we report:
        optimal | feasible_time_limited | infeasible | unknown | aborted
    The free (non-CPLEX) backends never reach here; they return the
    sentinels 'skipped' / 'not_invoked' instead.
    """
    s = (str(raw_status) or "unknown").lower()
    if "optimal" in s:
        return "optimal"
    if "abort" in s:
        return "aborted"
    if "infeas" in s or "unbound" in s:
        return "infeasible"
    # A feasible solution that is NOT reported optimal (e.g. "time out, feasible
    # solution") or any run under a non-zero ILP time limit that did not prove
    # optimality counts as time-limited feasible.
    if ("time" in s or "limit" in s) or (
        "feasible" in s and ilp_time_limit and ilp_time_limit > 0
    ):
        return "feasible_time_limited"
    if "feasible" in s:
        return "feasible_time_limited"
    return "unknown"


# Solve the ILP with a supplied incumbent solution to accelerate convergence.
def solve_ilp_cplex_with_solution(
    pool, n, upper_bound_sse=None, current_labels=None, ilp_time_limit=0
):
    """
    Solves the EXACT set-partitioning ILP over the generated column pool using CPLEX.
    Returns both the optimal SSE and the list of selected clusters.  [Step E]

    This is the GLOBAL corrective step and the dominant CPU cost on large pools
    (up to --pool-max = 8000 columns).  Accelerations already applied:
    - MIP warm start (MIPSTART) from the current best partition (current_labels),
      so CPLEX re-optimizes from the incumbent instead of from scratch.
    - Aggressive CPLEX parameters (presolve, mipgap=1e-9 for an EXACT result;
      a loose gap would change the answer and break reproducibility).
    - upper_bound_sse cutoff = incumbent SSE (prunes any branching exploring
      partitions no better than what we already have).
    - Only invoked when the partition changed since the last ILP (last_ilp_sse guard).

    Practical levers (see efficiency note (1)): warm-start the RMP LP basis too,
    cap --max_ilp_columns, and share the static column pool across ablations.
    """
    if not HAS_CPLEX:
        raise RuntimeError("CPLEX / docplex is not available.")

    num_groups = len(pool)

    # -----------------------------------------------------------
    # Phase 1: Subset-dominance pruning intentionally omitted.
    # For set partitioning (sum_j a_ij y_j == 1), a smaller subset A subset B
    # always has SSE(A) <= SSE(B) yet NEVER dominates B because the remaining
    # records B \ A still must be covered. Exact LP reduced-cost variable fixing
    # is instead applied by the caller prior to this ILP solve.
    # -----------------------------------------------------------
    old_to_new = {}

    # -----------------------------------------------------------
    # Phase 2: Upper-bound pruning (EXACT — can never remove a column
    # that belongs to an improving partition). Any column with
    # sse_j >= upper_bound_sse cannot participate in a partition whose
    # total SSE beats the incumbent: total = sse_j + (other non-negative
    # cluster SSEs) >= sse_j >= upper_bound_sse. So such columns are
    # dropped. The current-partition (protected) columns are always
    # retained so the model stays feasible. This is the dominant
    # size-reduction step for large CG pools (thousands of local/KMeans/
    # CG columns have SSE far above `best_sse`).
    # -----------------------------------------------------------
    if upper_bound_sse is not None:
        prot = set()
        if current_labels is not None:
            _cc = {}
            for _rec, _lbl in enumerate(current_labels):
                _cc.setdefault(int(_lbl), set()).add(_rec)
            _cur = {frozenset(s) for s in _cc.values() if s}
            for j in range(num_groups):
                if frozenset(pool[j]["indices"]) in _cur:
                    prot.add(j)
        # Add a tolerance so an incumbent column whose stored SSE is marginally
        # above `upper_bound_sse` (GPU/CPU float drift) is never wrongly pruned.
        cutoff = float(upper_bound_sse) + max(1e-3, abs(upper_bound_sse) * 1e-6)
        keep2 = [j for j in range(num_groups) if j in prot or pool[j]["sse"] < cutoff]
        if keep2:
            # Safety: only apply if every record is still covered by a surviving
            # column; otherwise the set-partitioning model would be infeasible.
            covered = np.zeros(n, dtype=bool)
            for j in keep2:
                for idx in pool[j]["indices"]:
                    covered[int(idx)] = True
            if covered.all():
                pool = [pool[j] for j in keep2]
                num_groups = len(pool)

    # -----------------------------------------------------------
    # Preflight feasibility check (diagnostics for "integer infeasible").
    # The incumbent partition is always in the pool, so the model should be
    # feasible; if it is not, the cause is an uncovered record, which this
    # surfaces explicitly instead of a bare "infeasible" status.
    # -----------------------------------------------------------
    _cov = np.zeros(n, dtype=bool)
    for j in range(num_groups):
        for idx in pool[j]["indices"]:
            _cov[int(idx)] = True
    if not _cov.all():
        log_msg(
            f"  [ILP preflight] WARNING: pool covers only {int(_cov.sum())}/{n} records "
            f"({int((~_cov).sum())} uncovered) -> ILP will be infeasible.",
            level=1,
        )
    else:
        log_msg(
            f"  [ILP preflight] pool covers all {n} records ({num_groups} cols).",
            level=2,
        )

    mdl = DocplexModel(name="ILP")

    mdl.parameters.mip.display = 0
    if ilp_time_limit and ilp_time_limit > 0:
        # Safety valve: bound worst-case per-round ILP cost. 0 = unlimited
        # (default, preserves exact behaviour). With uppercutoff set, CPLEX still
        # returns the best improving solution found within the budget.
        mdl.parameters.timelimit = float(ilp_time_limit)
    if upper_bound_sse is not None:
        # IMPORTANT: set the cutoff slightly ABOVE the incumbent value.
        # CPLEX discards any feasible solution whose objective is strictly worse (greater)
        # than the cutoff. The incumbent partition has objective == upper_bound_sse, but
        # the pool stores per-column SSE on the CPU while `upper_bound_sse` is the GPU SSE,
        # so the incumbent's recomputed objective can land marginally above the cutoff
        # (float drift visible in the logs, e.g. GPU 1645.503813 vs CPU 1645.503784). Adding
        # a tolerance keeps the incumbent feasible and prevents a spurious "integer infeasible"
        # when the incumbent is optimal over the pool. Strict improvement is still enforced by
        # the caller (ilp_sse < best_sse - 1e-5).
        mdl.parameters.mip.tolerances.uppercutoff = float(upper_bound_sse) + max(
            1e-3, abs(upper_bound_sse) * 1e-6
        )

    # -----------------------------------------------------------
    # CPLEX parameter tuning for set-partitioning problems
    # -----------------------------------------------------------
    # Balanced MIP emphasis so CPLEX actively runs primal heuristics alongside
    # branch-and-cut to find strictly improving partitions within the tick cap.
    _set_cplex_param(mdl, "mip.strategy.focus", 0, alternate_path="emphasis.mip")
    # Aggressive heuristics to find incumbents early
    _set_cplex_param(mdl, "mip.heuristics.frequency", 10)
    _set_cplex_param(mdl, "mip.heuristics.fence", 0.5)
    # DFS dive strategy — often faster for set partitioning
    _set_cplex_param(mdl, "mip.strategy.dive", 1)
    # EXACT gap: we must return the true optimum (uppercutoff = best_sse), not a
    # 0.1%-suboptimal partition. A loose gap would change the result.
    _set_cplex_param(mdl, "mip.tolerances.mipgap", 1e-9)
    _set_cplex_param(mdl, "mip.tolerances.absmipgap", 1e-6)
    # Strong preprocessing
    _set_cplex_param(mdl, "preprocessing.presolve", 1)
    _set_cplex_param(mdl, "preprocessing.aggregator", 1)
    # Deterministic parallel CPLEX configuration: 8 threads in deterministic parallel
    # mode (parallel=1), fixed seed, and deterministic tick budget (bit-reproducible).
    _set_cplex_param(mdl, "threads", 8)
    _set_cplex_param(mdl, "parallel", 1, alternate_path="parallelmode")
    _set_cplex_param(mdl, "randomseed", DETERMINISTIC_SEED)
    _set_cplex_param(mdl, "dettimelimit", 15000.0)

    y = mdl.binary_var_list(num_groups, name="y")

    mdl.minimize(mdl.sum(pool[j]["sse"] * y[j] for j in range(num_groups)))

    # Pre-build lookup for speed
    rec_to_groups = [[] for _ in range(n)]
    for j, g in enumerate(pool):
        for idx in g["indices"]:
            rec_to_groups[int(idx)].append(j)

    # Constraints: each record covered exactly 1 time (Exact Partitioning)
    for i in range(n):
        mdl.add_constraint(mdl.sum(y[j] for j in rec_to_groups[i]) == 1.0, f"cover_{i}")

    # -----------------------------------------------------------
    # MIP warm start from the current best partition.
    # The pool is seeded with the current partition's own clusters (see Step E in
    # main), so every current cluster is *exactly* one column in `pool`. Mapping
    # each cluster to its column gives a guaranteed-valid incumbent whose objective
    # equals `upper_bound_sse`. CPLEX then begins with that incumbent and can prune
    # aggressively via `uppercutoff`. This is a pure hint: CPLEX still proves global
    # optimality (exact mipgap), so the returned result is unchanged.
    # -----------------------------------------------------------
    if current_labels is not None:
        try:
            from collections import defaultdict

            label_clusters = defaultdict(set)
            for rec, lbl in enumerate(current_labels):
                label_clusters[int(lbl)].add(rec)
            cur_sets = {frozenset(s) for s in label_clusters.values() if s}

            # Map each current cluster (as a record set) to its exact pool column.
            col_of_set = {frozenset(pool[j]["indices"]): j for j in range(num_groups)}
            hint_vars = []
            matched = 0
            for cs in sorted(cur_sets, key=lambda s: tuple(sorted(s))):
                j = col_of_set.get(cs)
                if j is None:
                    # A current cluster is missing from the pool -> the hint would
                    # be incomplete, so skip the warm start rather than risk an
                    # invalid partial assignment.
                    hint_vars = []
                    matched = 0
                    break
                hint_vars.append(y[j])
                matched += 1

            if matched == len(cur_sets) and matched > 0:
                mdl.add_mip_start("warm", hint_vars, [1.0] * len(hint_vars))
        except Exception:
            pass  # warm start is best-effort; the solver works without it

    sol = mdl.solve()
    if sol:
        obj = sol.get_objective_value()
        status = getattr(sol, "solve_status", None) or getattr(
            mdl, "solve_details", None
        )
        status = getattr(status, "status", str(status))
        # Canonical journal status + achieved MIP gap (None if not reported).
        mapped_status = _map_cplex_status(status, ilp_time_limit)
        gap = None
        try:
            _sd = getattr(mdl, "solve_details", None)
            if _sd is not None and getattr(_sd, "gap", None) is not None:
                gap = float(_sd.gap)
        except Exception:
            gap = None
        nsel = sum(1 for j in range(num_groups) if sol.get_value(y[j]) > 0.5)
        log_msg(
            f"      [CPLEX ILP] Solved: status={mapped_status} (raw='{status}'), "
            f"objective={obj:.8f}, mip_gap={gap}, columns selected={nsel}/{num_groups}",
            level=2,
        )
        selected_indices = [j for j in range(num_groups) if sol.get_value(y[j]) > 0.5]
        # NOTE: after dominance pruning, `pool` and the binary vars `y` both use the
        # PRUNED (newly re-indexed) ordering, so selected_indices already index `pool`
        # correctly. Do NOT remap them back to old positions here -- that would select
        # the wrong columns and leave records uncovered (-> negative labels).
        selected_clusters = [pool[j]["indices"] for j in selected_indices]
        return sol.get_objective_value(), selected_clusters, mapped_status, gap
    else:
        solve_status = (
            mdl.solve_details.status if hasattr(mdl, "solve_details") else "unknown"
        )
        mapped_status = _map_cplex_status(solve_status, ilp_time_limit)
        log_msg(
            f"      [CPLEX ILP] No solution found (status={mapped_status}, raw='{solve_status}').",
            level=1,
        )
        return None, None, mapped_status, None


# Solve the ILP with PuLP as a fallback when CPLEX is not available.
def _solve_ilp_pulp(pool, n, upper_bound_sse=None, time_limit=120):
    """Exact set-partitioning ILP over the column pool using the free PuLP+CBC backend.

    NOTE: CBC is a weak MIP solver and cannot handle the large column pools produced
    by column generation (often thousands of columns). A wall-clock ``time_limit`` is
    therefore enforced; if CBC does not reach optimality within it, the function
    returns (None, None) so the caller keeps its current best partition instead of
    hanging. For exact ILP over large pools use --solver cplex.
    """
    import pulp

    num_groups = len(pool)
    prob = pulp.LpProblem("ILP", pulp.LpMinimize)
    y = [
        pulp.LpVariable(f"y{j}", lowBound=0, upBound=1, cat=pulp.LpInteger)
        for j in range(num_groups)
    ]
    prob += pulp.lpSum(pool[j]["sse"] * y[j] for j in range(num_groups))
    rec_to_groups = [[] for _ in range(n)]
    for j, g in enumerate(pool):
        for idx in g["indices"]:
            rec_to_groups[int(idx)].append(j)
    for i in range(n):
        prob += pulp.lpSum(y[j] for j in rec_to_groups[i]) == 1
    if upper_bound_sse is not None:
        prob += pulp.lpSum(pool[j]["sse"] * y[j] for j in range(num_groups)) <= float(
            upper_bound_sse
        )
    prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit))
    status = pulp.value(prob.status)
    # CBC status: 1 = Optimal; anything else is treated as a non-CPLEX
    # skip (the free backend cannot reliably prove optimality on large pools).
    if status != 1:  # not Optimal
        return None, None, "skipped", None
    selected = [
        j for j in range(num_groups) if y[j].value() is not None and y[j].value() > 0.5
    ]
    if not selected:
        return None, None, "skipped", None
    sse = float(pulp.value(prob.objective))
    return sse, [pool[j]["indices"] for j in selected], "optimal", None


# Choose the appropriate ILP solver and return the best partition found.
def solve_ilp(
    pool,
    n,
    upper_bound_sse=None,
    use_cplex=False,
    free_ilp_max_pool=800,
    free_ilp_time_limit=120,
    current_labels=None,
    ilp_time_limit=0,
):
    """Exact ILP over the column pool. CPLEX when requested/available, else a free MIP backend.

    The free backend (PuLP/CBC) is only safe for *small* column pools: CBC cannot solve
    the thousands-of-columns pools produced by column generation in reasonable time, so
    when the pool exceeds ``free_ilp_max_pool`` we skip the exact ILP (returning None) and
    the caller keeps its current best partition. This mirrors optimal43's behaviour of
    skipping the exact-ILP phase whenever a commercial solver is not available.
    """
    if use_cplex and HAS_CPLEX:
        return solve_ilp_cplex_with_solution(
            pool,
            n,
            upper_bound_sse=upper_bound_sse,
            current_labels=current_labels,
            ilp_time_limit=ilp_time_limit,
        )
    if len(pool) > free_ilp_max_pool:
        log_msg(
            f"      [ILP] Free backend skipped: pool too large ({len(pool)} cols > "
            f"{free_ilp_max_pool}); exact ILP over large pools requires --solver cplex.",
            level=1,
        )
        return None, None, "skipped", None
    try:
        return _solve_ilp_pulp(pool, n, upper_bound_sse, time_limit=free_ilp_time_limit)
    except ImportError:
        log_msg(
            "      [ILP] Free MIP backend (pulp) not installed; skipping ILP over pool. "
            "Install 'pulp' to enable, or use --solver cplex.",
            level=1,
        )
        return None, None, "skipped", None


# Reassign cluster memberships with a flow-based LP using CPLEX when available.
def _flow_reassign_cplex(
    X: np.ndarray,
    labels: np.ndarray,
    k: int,
    kmax: int,
    max_iters: int = 50,
    tol: float = 1e-7,
    sparsify_top_m: int = 30,
    device: str = "cuda",
):
    """
    Globally reassigns records to clusters using a Min-Cost Flow formulation
    to exactly optimize SSE with respect to fixed centroids, subject to k-anonymity bounds.
    CPLEX backend. Returns (new_labels, new_sse).
    """
    if not HAS_CPLEX:
        log_msg("      [Flow Reassign] CPLEX is not available. Skipping.", level=2)
        return labels.copy(), partition_sse_from_labels(X, labels)

    n, d = X.shape
    unique_groups = np.unique(labels)
    unique_groups = unique_groups[unique_groups >= 0]
    G = len(unique_groups)

    group_ids = unique_groups.tolist()

    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    X_t = torch.tensor(X, dtype=torch.float32, device=dev)
    X_sq_norms = (X_t * X_t).sum(dim=1, keepdim=True)

    current_labels = labels.copy()
    sse_prev = partition_sse_from_labels(X, current_labels)
    best_labels = current_labels.copy()

    for it in range(1, max_iters + 1):
        # 1. Compute group means of current_labels
        centroids = np.zeros((G, d))
        for g_idx, g_id in enumerate(group_ids):
            pts = X[current_labels == g_id]
            if len(pts) > 0:
                centroids[g_idx] = np.mean(pts, axis=0)

        # 2. Compute distances and sparsify
        C_t = torch.tensor(centroids, dtype=torch.float32, device=dev)
        C_sq_norms = (C_t * C_t).sum(dim=1).unsqueeze(0)
        dist_sq = X_sq_norms + C_sq_norms - 2.0 * (X_t @ C_t.T)
        dist_sq = dist_sq.clamp_min_(0.0)

        m = min(G, sparsify_top_m)
        _, top_m_indices = torch.topk(dist_sq, k=m, dim=1, largest=False)
        top_m_indices_cpu = top_m_indices.cpu().numpy()
        dist_sq_cpu = dist_sq.cpu().numpy()

        # Build LP model
        mdl = DocplexModel(name=f"FlowReassignment_It{it}")
        mdl.parameters.mip.display = 0
        try:
            mdl.parameters.lpmethod = 3  # Network simplex
        except Exception:
            pass
        _set_cplex_param(mdl, "threads", 1)
        _set_cplex_param(mdl, "parallel", 1, alternate_path="parallelmode")
        _set_cplex_param(mdl, "randomseed", 1405)

        z = {}
        current_g_idx_map = {g_id: idx for idx, g_id in enumerate(group_ids)}

        vars_by_i = [[] for _ in range(n)]
        vars_by_g = [[] for _ in range(G)]

        for i in range(n):
            incumbent_g_id = current_labels[i]
            incumbent_g_idx = current_g_idx_map[incumbent_g_id]

            arcs_for_i = set(top_m_indices_cpu[i])
            arcs_for_i.add(incumbent_g_idx)

            for g_idx in sorted(arcs_for_i):
                var = mdl.continuous_var(lb=0.0, ub=1.0, name=f"z_{i}_{g_idx}")
                z[(i, g_idx)] = var
                vars_by_i[i].append(var)
                vars_by_g[g_idx].append(var)

        mdl.minimize(
            mdl.sum(dist_sq_cpu[i, g_idx] * var for (i, g_idx), var in z.items())
        )

        for i in range(n):
            mdl.add_constraint(mdl.sum(vars_by_i[i]) == 1.0)

        for g_idx in range(G):
            if len(vars_by_g[g_idx]) > 0:
                mdl.add_constraint(mdl.sum(vars_by_g[g_idx]) >= k)
                mdl.add_constraint(mdl.sum(vars_by_g[g_idx]) <= kmax)

        sol = mdl.solve()
        if not sol:
            log_msg(
                "      [Flow Reassign] Restricted LP infeasible! (Should not happen)",
                level=2,
            )
            break

        candidate_labels = current_labels.copy()
        integrality_violation = False

        # recover labels
        for i in range(n):
            best_val = -1.0
            best_g_idx = -1
            arcs_for_i = set(top_m_indices_cpu[i])
            arcs_for_i.add(current_g_idx_map[current_labels[i]])
            for g_idx in sorted(arcs_for_i):
                val = sol.get_value(z[(i, g_idx)])
                if abs(val - round(val)) > 1e-6:
                    integrality_violation = True
                if val > best_val:
                    best_val = val
                    best_g_idx = g_idx
            candidate_labels[i] = group_ids[best_g_idx]

        if integrality_violation:
            log_msg(
                "      [Flow Reassign] Warning: Integrality violated! Using rounded max solution.",
                level=2,
            )

        sizes = np.bincount(candidate_labels, minlength=max(group_ids) + 1)
        if (sizes[group_ids] < k).any() or (sizes[group_ids] > kmax).any():
            log_msg(
                "      [Flow Reassign] LP solution violates size bounds! Aborting.",
                level=2,
            )
            break

        sse_new = partition_sse_from_labels(X, candidate_labels)

        if sse_new < sse_prev - tol:
            current_labels = candidate_labels.copy()
            best_labels = current_labels.copy()
            sse_prev = sse_new
        else:
            break

    return best_labels, sse_prev


# Reassign cluster memberships with a SciPy-based flow LP as a fallback path.
def _flow_reassign_scipy(
    X: np.ndarray,
    labels: np.ndarray,
    k: int,
    kmax: int,
    max_iters: int = 50,
    tol: float = 1e-7,
    sparsify_top_m: int = 30,
):
    """CPLEX-free min-cost flow reassignment via a capacitated assignment LP (SciPy/HiGHS).

    Solves the same transportation LP as the CPLEX backend (each record assigned to exactly
    one of its incumbent + top-m nearest centroids; each cluster constrained to [k, kmax]
    records) but with SciPy's LP solver instead of Docplex. Returns (new_labels, new_sse).
    """
    from scipy.sparse import lil_matrix

    n, d = X.shape
    unique_groups = np.unique(labels)
    unique_groups = unique_groups[unique_groups >= 0]
    G = len(unique_groups)
    group_ids = unique_groups.tolist()

    current_labels = labels.copy()
    sse_prev = partition_sse_from_labels(X, current_labels)
    best_labels = current_labels.copy()

    X_sq = (X**2).sum(axis=1, keepdims=True)

    for it in range(1, max_iters + 1):
        centroids = np.zeros((G, d))
        for gi, g_id in enumerate(group_ids):
            pts = X[current_labels == g_id]
            if len(pts) > 0:
                centroids[gi] = np.mean(pts, axis=0)
        C_sq = X_sq + (centroids**2).sum(axis=1) - 2.0 * (X @ centroids.T)
        C_sq = np.maximum(C_sq, 0.0)

        arcs = []
        for i in range(n):
            inc = (
                group_ids.index(int(current_labels[i]))
                if int(current_labels[i]) in group_ids
                else 0
            )
            order = np.argsort(C_sq[i])
            cand = set(order[:sparsify_top_m].tolist())
            cand.add(inc)
            arcs.append(sorted(cand))

        var_of = {}
        c = []
        for i in range(n):
            for g_idx in arcs[i]:
                var_of[(i, g_idx)] = len(c)
                c.append(float(C_sq[i, g_idx]))
        nvars = len(c)

        A_eq = lil_matrix((n, nvars))
        for i in range(n):
            for g_idx in arcs[i]:
                A_eq[i, var_of[(i, g_idx)]] = 1.0
        b_eq = np.ones(n)

        A_ub = lil_matrix((2 * G, nvars))
        b_ub = np.empty(2 * G)
        for gi in range(G):
            row_lo = gi
            row_hi = G + gi
            for i in range(n):
                if gi in arcs[i]:
                    A_ub[row_lo, var_of[(i, gi)]] = -1.0
                    A_ub[row_hi, var_of[(i, gi)]] = 1.0
            b_ub[row_lo] = -float(k)
            b_ub[row_hi] = float(kmax)

        res = linprog(
            c,
            A_eq=A_eq.tocsr(),
            b_eq=b_eq,
            A_ub=A_ub.tocsr(),
            b_ub=b_ub,
            bounds=(0.0, 1.0),
            method="highs",
        )
        if not res.success or res.x is None:
            break
        x = res.x
        candidate_labels = current_labels.copy()
        for i in range(n):
            best_g = None
            best_val = -1.0
            for g_idx in arcs[i]:
                v = x[var_of[(i, g_idx)]]
                if v > best_val:
                    best_val = v
                    best_g = g_idx
            candidate_labels[i] = group_ids[best_g]
        sse_new = partition_sse_from_labels(X, candidate_labels)
        if sse_new < sse_prev - tol:
            current_labels = candidate_labels.copy()
            best_labels = candidate_labels.copy()
            sse_prev = sse_new
        else:
            break

    return best_labels, sse_prev


# Perform the flow-based reassignment phase to improve the current partition before local search.
def phase_A_flow_reassignment(
    X: np.ndarray,
    labels: np.ndarray,
    k: int,
    kmax: int,
    max_iters: int = 50,
    tol: float = 1e-7,
    sparsify_top_m: int = 30,
    device: str = "cuda",
    use_cplex=None,
):
    """Dispatcher: CPLEX backend when available/requested, else SciPy/HiGHS LP."""
    if use_cplex is None:
        use_cplex = HAS_CPLEX
    if use_cplex and HAS_CPLEX:
        return _flow_reassign_cplex(
            X,
            labels,
            k,
            kmax,
            max_iters=max_iters,
            tol=tol,
            sparsify_top_m=sparsify_top_m,
            device=device,
        )
    return _flow_reassign_scipy(
        X, labels, k, kmax, max_iters=max_iters, tol=tol, sparsify_top_m=sparsify_top_m
    )


# A small self-test for the flow-reassignment helper.
def test_flow_reassignment():
    import sys

    print("Testing flow_reassignment...")
    np.random.seed(42)
    n = 500
    d = 2
    k = 3
    kmax = 5

    X = np.random.randn(n, d)
    labels = np.zeros(n, dtype=int)
    for i in range(n):
        labels[i] = i // k

    G = labels[-1] + 1
    if np.sum(labels == G - 1) < k:
        labels[labels == G - 1] = G - 2

    print(f"Initial SSE: {partition_sse_from_labels(X, labels):.8f}")
    new_labels, new_sse = phase_A_flow_reassignment(
        X, labels, k, kmax, max_iters=50, tol=1e-7, sparsify_top_m=30, device="cpu"
    )
    print(f"Final SSE: {new_sse:.8f}")

    sizes = np.bincount(new_labels)
    sizes = sizes[sizes > 0]
    assert np.all(sizes >= k), f"Min size violated: {sizes.min()}"
    assert np.all(sizes <= kmax), f"Max size violated: {sizes.max()}"
    assert new_sse <= partition_sse_from_labels(X, labels) + 1e-9, (
        "Monotonicity violated"
    )

    new_labels2, new_sse2 = phase_A_flow_reassignment(
        X, new_labels, k, kmax, max_iters=50, tol=1e-7, sparsify_top_m=30, device="cpu"
    )
    assert abs(new_sse - new_sse2) < 1e-7, "Idempotence violated"

    print("All tests passed!")
    sys.exit(0)


# ==============================================================================
# RESULTS / REPORTING HELPERS (publication pipeline)
# ==============================================================================
def _sanitize_json(obj):
    """Recursively make a structure safe for strict JSON serialisation.

    - numpy scalars -> native python (json.dump raises TypeError on np.float64).
    - inf / nan floats -> None (json.dump otherwise emits invalid 'Infinity'/'NaN').
    - numpy arrays -> python lists.
    """
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        obj = float(obj)
    if isinstance(obj, float):
        if obj != obj or abs(obj) == float("inf"):  # nan or inf
            return None
        return obj
    return obj


# Write the final structured result to disk as a JSON file.
def _emit_result_file(result_dict: Dict, args) -> None:
    """Write only the JSON results file (no stdout, no CSV, no snapshot).

    Used for per-round best-so-far checkpoints so a killed run still leaves a
    valid, recoverable result on disk instead of nothing.
    """
    result_dict = _sanitize_json(result_dict)
    out_json = args.output_json
    if out_json is None and args.log_file:
        out_json = args.log_file + ".json"
    if out_json is not None:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
            with open(out_json, "w") as f:
                json.dump(result_dict, f, indent=2)
        except Exception as e:
            sys.stdout.write(f"[Results] Failed to write JSON to {out_json}: {e}\n")
            sys.stdout.flush()


# Emit the final results to stdout and to the configured output files.
def _emit_results(result_dict: Dict, args) -> None:
    """
    Persist per-run results and emit a single JSON line on stdout.

    - Writes a JSON file to --output_json (or <log_file>.json by default).
    - Always prints one JSON object to stdout (so the --quiet experiment runner
      can parse the last line regardless of verbosity).
    - Optionally writes the final cluster-assignment CSV to --output_labels_csv.
    """
    result_dict = _sanitize_json(result_dict)
    # 1. Write JSON results file
    out_json = args.output_json
    if out_json is None and args.log_file:
        out_json = args.log_file + ".json"
    if out_json is not None:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
            with open(out_json, "w") as f:
                json.dump(result_dict, f, indent=2)
        except Exception as e:
            sys.stdout.write(f"[Results] Failed to write JSON to {out_json}: {e}\n")
            sys.stdout.flush()

    # 2. Emit a single JSON line to stdout (always, even in --quiet mode)
    sys.stdout.write(json.dumps(result_dict) + "\n")
    sys.stdout.flush()

    # 3. Optionally write final labels CSV (record_idx, cluster_id)
    out_csv = getattr(args, "output_labels_csv", None)
    if out_csv and "labels" in result_dict:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
            with open(out_csv, "w", newline="") as f:
                writer = _csv.writer(f)
                writer.writerow(["record_idx", "cluster_id"])
                for r_idx, c_id in enumerate(result_dict["labels"]):
                    writer.writerow([r_idx, int(c_id)])
        except Exception as e:
            sys.stdout.write(
                f"[Results] Failed to write labels CSV to {out_csv}: {e}\n"
            )
            sys.stdout.flush()

    # 4. Save a final labels snapshot whose filename embeds k / sse / il so that outputs
    #    from different (dataset, k, ablation, run) combinations never collide (criterion 5b).
    try:
        _snap_dir = (
            os.path.dirname(os.path.abspath(args.log_file)) if args.log_file else "."
        )
        os.makedirs(_snap_dir, exist_ok=True)
        _ds = result_dict.get("dataset", "data")
        _ds = _ds.rsplit(".", 1)[0]
        _ss = float(result_dict.get("sse", 0.0))
        _il = float(result_dict.get("il", 0.0))
        _snap_name = f"final_labels_{_ds}_k{result_dict.get('k', 0)}_{result_dict.get('ablation', 'full')}_sse{_ss:.8f}_il{_il:.8f}.npy"
        if "labels" in result_dict:
            np.save(
                os.path.join(_snap_dir, _snap_name),
                np.array(result_dict["labels"], dtype=int),
            )
            sys.stdout.write(f"[Results] Saved final labels snapshot: {_snap_name}\n")
            sys.stdout.flush()
    except Exception as e:
        sys.stdout.write(f"[Results] Failed to save final labels snapshot: {e}\n")
        sys.stdout.flush()


# Compute a k-nearest-neighbor lower bound for the clustering objective.
def compute_knn_lb(X: np.ndarray, k: int) -> float:
    """Computes the k-NN Lower Bound (Aloise et al. 2014)."""
    from scipy.spatial.distance import cdist

    n = X.shape[0]
    nbrs = cdist(X, X, metric="euclidean")
    distances_sorted = np.sort(nbrs, axis=1)
    sum_sq_dist = np.sum(distances_sorted[:, 1:k] ** 2)
    lb = sum_sq_dist / (2 * (2 * k - 1))
    return float(lb)


# Compute an information-loss-based lower bound used for reporting and comparison.
def compute_idlb(X: np.ndarray, k: int) -> float:
    """Computes the Independent Dimension Lower Bound (IDLB)."""
    n, d = X.shape
    lb = 0.0
    for l in range(d):
        x = X[:, l]
        idx = np.argsort(x)
        x_sorted = x[idx]
        cum_sum = np.zeros(n + 1)
        cum_sq_sum = np.zeros(n + 1)
        cum_sum[1:] = np.cumsum(x_sorted)
        cum_sq_sum[1:] = np.cumsum(x_sorted**2)

        dp = np.full(n + 1, np.inf)
        dp[0] = 0.0

        for i in range(k, n + 1):
            for prev in range(max(0, i - (2 * k - 1)), i - k + 1):
                if dp[prev] != np.inf:
                    sz = i - prev
                    sum_val = cum_sum[i] - cum_sum[prev]
                    sq_val = cum_sq_sum[i] - cum_sq_sum[prev]
                    cost = dp[prev] + sq_val - (sum_val**2) / sz
                    if cost < dp[i]:
                        dp[i] = cost
        lb += dp[n]
    return float(lb)


# Solve the pricing subproblem with CPLEX to generate new columns.
def solve_pricing_cplex(
    X: np.ndarray,
    lambdas: np.ndarray,
    k: int,
    time_limit: int = 10,
    sizes: Optional[range] = None,
) -> Tuple[float, Optional[List[int]], int]:
    """Solves the exact MIQP pricing subproblem over X using CPLEX.

    Returns (best_reduced_cost, best_group, num_subproblems_solved) where
    ``num_subproblems_solved`` is the number of exact pricing subproblems
    (one per explored cluster size ``eta``) actually solved.  Tracked for the
    journal report ("number of pricing subproblems solved exactly" / "sizes explored").
    """
    n, d = X.shape
    best_rc = 0.0
    best_group = None
    if sizes is None:
        sizes = range(k, 2 * k)
    num_subproblems = 0

    norm_sq = np.sum(X**2, axis=1)

    for eta in sizes:
        num_subproblems += 1
        mdl = DocplexModel(name=f"Pricing_{eta}")
        mdl.parameters.mip.tolerances.integrality = 1e-9
        mdl.parameters.mip.display = 0
        mdl.parameters.timelimit = time_limit
        mdl.parameters.mip.tolerances.uppercutoff = best_rc - 1e-6
        _set_cplex_param(mdl, "threads", 1)
        _set_cplex_param(mdl, "parallel", 1, alternate_path="parallelmode")
        _set_cplex_param(mdl, "randomseed", DETERMINISTIC_SEED)

        v = mdl.binary_var_list(n, name="v")
        mdl.add_constraint(mdl.sum(v) == eta)

        term1 = mdl.scal_prod(v, norm_sq)

        sum_sq_terms = []
        for j in range(d):
            sum_dim = mdl.sum(X[i, j] * v[i] for i in range(n))
            sum_sq_terms.append(sum_dim**2)

        term2 = (1.0 / eta) * mdl.sum(sum_sq_terms)
        sse = term1 - term2
        dual_term = mdl.scal_prod(v, lambdas)
        reduced_cost = sse - dual_term

        mdl.minimize(reduced_cost)
        sol = mdl.solve()

        if sol:
            rc = sol.get_objective_value()
            if rc < best_rc:
                best_rc = rc
                best_group = [i for i in range(n) if sol.get_value(v[i]) > 0.5]

    return best_rc, best_group, num_subproblems


# ==============================================================================
# MAIN ENTRY POINT
# ==============================================================================
# Run the full experiment pipeline: parse arguments, initialize a partition, refine it,
# and emit the final results and diagnostics.
def main():
    global VERBOSE_LEVEL
    # Best-effort: force UTF-8 stdout/stderr so a stray non-ASCII glyph
    # (e.g. a Greek Delta in a diagnostic line) cannot crash the run on a
    # Windows console with a non-UTF-8 codepage.  No-op if unsupported.
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    parser = argparse.ArgumentParser(
        description="optimal44: GPU-Accelerated Matheuristic combining Local Search, Column Generation, and ILP Partitioning (CPLEX or free backend)."
    )
    parser.add_argument("--csv", required=True, help="Path to input CSV file")
    parser.add_argument("--k", required=True, type=int, help="Anonymity parameter k")
    parser.add_argument(
        "--kmax",
        type=int,
        default=None,
        help="Maximum cluster size constraint (default: 2k-1)",
    )
    parser.add_argument(
        "--cg-iters",
        type=int,
        default=40,
        help="Column generation iterations per round",
    )
    parser.add_argument(
        "--cg_time_budget",
        type=int,
        default=0,
        help="Optional hard wall-clock cap (seconds) for the per-round Column Generation phase. 0 = no cap (use --cg-iters only). Acts as a safety valve so CG cannot overrun the global time limit.",
    )
    parser.add_argument(
        "--pricing-time",
        type=int,
        default=10,
        help="CPLEX exact pricing time limit (seconds); used for the final column-generation lower-bound pricing",
    )
    parser.add_argument(
        "--max_refine_rounds",
        type=int,
        default=50,
        help="Maximum number of overall optimization rounds",
    )
    parser.add_argument(
        "--max_inner_iters",
        type=int,
        default=50,
        help="Maximum passes of the inner multi-neighborhood loop (A->B->C->D->E->F) per round. Backstop against a non-converging inner loop; the global --time_limit check inside the loop is the primary termination guard.",
    )
    parser.add_argument(
        "--max_cycle_len",
        type=int,
        default=230,
        help="Maximum negative cycle length for batched GPU search",
    )
    parser.add_argument(
        "--max_dense_cycle_len",
        type=int,
        default=50,
        help="Maximum negative cycle length for exact dense APSP search",
    )
    parser.add_argument(
        "--max_record_dense_L",
        "--max-record-dense-L",
        type=int,
        default=8,
        help="Maximum cycle length L to evaluate on explicit record-level GPU matrix before switching to cluster-level dense APSP (default: 8).",
    )
    parser.add_argument(
        "--enable_move_graph",
        action="store_true",
        help="Enable exact spatial move graph fallback (disabled by default)",
    )
    parser.add_argument(
        "--move_graph_neighbors",
        type=int,
        default=15,
        help="Number of spatial neighbor clusters in move graph search",
    )
    parser.add_argument(
        "--time_limit",
        type=int,
        default=1800,
        help="Global wall-clock time limit in seconds",
    )
    parser.add_argument("--log_file", type=str, default="logs/optimal44.log")
    parser.add_argument(
        "--resume_file",
        type=str,
        default=None,
        help="Path to a specific .npy labels file to resume from. If omitted, initialise with a "
        "single NPN path from the farthest-centroid record + Hansen-Mukherjee DP.",
    )
    parser.add_argument(
        "--no_resume",
        action="store_true",
        help="Do not auto-resume from the ablation-specific best-labels file",
    )
    parser.add_argument(
        "--verbose",
        type=int,
        default=1,
        help="Verbosity level: 0=minimal, 1=normal, 2=detailed, 3=debug",
    )
    parser.add_argument(
        "--verify_sse",
        action="store_true",
        help="OFF by default: skips the redundant full-partition CPU SSE recomputation "
        "(after every accepted move, and at round start/end) and the strict GPU/CPU "
        "divergence check. best_sse is already CPU-exact from each accepted move, so "
        "this only removes redundant re-verification work. Pass this flag to re-enable "
        "the strict per-move/per-round CPU verification for debugging. "
        "NOTE: regardless of this flag, the validity + CPU SSE of the initial given "
        "partition (resume file if specified, else fresh init) and the CPU edition of "
        "the final output SSE are ALWAYS computed and logged.",
    )
    parser.add_argument(
        "--trace_interval",
        type=float,
        default=30.0,
        help="Seconds between periodic convergence-trace samples (best SSE vs elapsed time). "
        "Used to draw the SSE-vs-time figure; one sample is appended whenever this much "
        "wall-clock time has elapsed since the previous sample, independent of round count.",
    )
    parser.add_argument(
        "--no_adaptive_cg",
        action="store_true",
        help="Disable adaptive CG/ILP scheduling (ON by default). When enabled, after a "
        "successful Pairwise (Step C) improvement the search falls back to Cycle "
        "Cancellation (Step B) again, and Column Generation + ILP (Step E) run only "
        "when the local-search heuristics (A/B/C/D) did NOT improve the partition "
        "this round. Pass this flag to restore the always-run Step E behaviour.",
    )
    parser.add_argument(
        "--enable_ils",
        "--enable-ils",
        action="store_true",
        default=False,
        help="Enable Iterated Local Search (ILS) perturbation and restart kick when round converges (disabled by default)",
    )
    parser.add_argument(
        "--no_flow_polish",
        action="store_true",
        help="Disable end-of-round flow reassignment polish pass (enabled by default)",
    )

    parser.add_argument(
        "--flow_top_m",
        type=int,
        default=30,
        help="Candidate groups per record in flow reassignment",
    )
    parser.add_argument(
        "--flow_max_iters",
        type=int,
        default=50,
        help="Max Lloyd iterations for flow reassignment",
    )
    parser.add_argument(
        "--test_flow",
        action="store_true",
        help="Run min-cost flow operator tests and exit",
    )
    # ---------- ablation / publication flags ----------
    parser.add_argument(
        "--ablation",
        type=str,
        default="full",
        choices=["full", "no_cg", "no_high_order", "no_pairwise"],
        help="Loop-component ablation of the iterative matheuristic. "
        "full=all components on; no_cg=disable column generation + CPLEX ILP; "
        "no_high_order=disable L>4 cycles (keep record-level L<=4 only); "
        "no_pairwise=disable pairwise-consistency optimal 2-partition.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-round logs; emit a single JSON result line on stdout at the end",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="Path to write per-run JSON results file (also written to <log_file>.json by default)",
    )
    parser.add_argument(
        "--output_labels_csv",
        type=str,
        default=None,
        help="Path to write final cluster-assignment CSV (record_idx,cluster_id)",
    )
    parser.add_argument(
        "--lower_bound",
        nargs="?",
        const=True,
        default=False,
        help="Compute lower bounds internally (k-NN, IDLB, and CG Lagrangean), or pass lower bound value directly.",
    )
    parser.add_argument(
        "--lower_bound_value",
        type=float,
        default=None,
        help="Precomputed lower bound as IL %% (from lb46.py). When supplied it is "
        "reported directly and internal LB computation is skipped.",
    )
    parser.add_argument(
        "--lower_bound_sse",
        type=float,
        default=None,
        help="Precomputed lower bound as SSE (optional; derived from "
        "--lower_bound_value via SST when omitted.",
    )
    parser.add_argument(
        "--solver",
        type=str,
        choices=["auto", "scipy", "cplex"],
        default="auto",
        help="LP/MILP solver backend. 'auto' and 'scipy' use the free SciPy/HiGHS "
        "backend (identical LP bound, faster lower-bound computation); 'cplex' "
        "forces the commercial CPLEX backend (needed only for the exact "
        "set-partitioning ILP over large column pools).",
    )
    parser.add_argument(
        "--num_init_starts",
        type=int,
        default=10,
        help="Number of NPN starting nodes tried during initialisation (overridden by ablation)",
    )
    parser.add_argument(
        "--dp_max_starts",
        type=int,
        default=32,
        help="Number of cluster starts tried by the deterministic DP refinement "
        "(0 = try every cluster; each start uses both entry rules)",
    )
    parser.add_argument(
        "--ilp_time_limit",
        type=int,
        default=0,
        help="Hard wall-clock cap (seconds) per CPLEX ILP solve. 0 = no limit (exact global result)",
    )
    parser.add_argument(
        "--local_columns",
        type=int,
        default=0,
        help="Number of local neighborhood columns to generate for the CG pool (0 = all n records)",
    )
    parser.add_argument(
        "--kmeans_clusters",
        type=int,
        default=0,
        help="Number of KMeans seed clusters to decompose and add to the CG pool (0 = none)",
    )
    parser.add_argument(
        "--max_ilp_columns",
        type=int,
        default=0,
        help="Cap on the number of columns passed to the CPLEX set-partitioning ILP (0 = unlimited)",
    )
    parser.add_argument(
        "--pool-max",
        "--pool_max",
        type=int,
        default=8000,
        help="Maximum columns in the CG pool. When the pool exceeds this limit, least-promising "
        "columns are pruned (oldest / highest reduced cost / lowest activity) while preserving "
        "the current best partition's clusters.",
    )
    parser.add_argument(
        "--pool-prune-age",
        "--pool_prune_age",
        type=int,
        default=5,
        help="Iterations without activity before a non-incumbent column becomes eligible for pruning",
    )
    parser.add_argument(
        "--column-cache",
        "--column_cache",
        type=str,
        default=None,
        help="Path to an .npz file to save/load the CG column pool across runs on the same dataset/k",
    )
    parser.add_argument(
        "--continue-on-improvement",
        "--continue_on_improvement",
        action="store_true",
        default=True,
        help="When any stage improves the partition, restart the inner loop (A->B->C->D->E->F) "
        "immediately from Step A instead of finishing the current pass (ON by default).",
    )
    parser.add_argument(
        "--no-continue-on-improvement",
        "--no_continue_on_improvement",
        dest="continue_on_improvement",
        action="store_false",
        help="Run each stage exactly once per inner-loop pass regardless of improvements",
    )

    if "--test_flow" in sys.argv:
        test_flow_reassignment()

    args = parser.parse_args()

    # Handle polymorphic --lower_bound (boolean flag vs numerical value)
    if args.lower_bound is not None and not isinstance(args.lower_bound, bool):
        try:
            val = float(args.lower_bound)
            if args.lower_bound_value is None:
                args.lower_bound_value = val
            args.lower_bound = True
        except (ValueError, TypeError):
            args.lower_bound = bool(args.lower_bound)

    dataset_name = os.path.splitext(os.path.basename(args.csv))[0]

    # LP relaxation (RMP + flow) uses free SciPy/HiGHS by default; the LP optimum is
    # unique, so partition quality matches CPLEX. The exact set-partitioning ILP (Step E)
    # uses CPLEX when available in `auto` mode, since CBC/PuLP cannot solve large CG pools.
    use_cplex_lp = args.solver == "cplex"
    use_cplex_ilp = (args.solver == "cplex") or (args.solver == "auto" and HAS_CPLEX)

    # Quiet mode: suppress all logs so only the final JSON line reaches stdout
    if args.quiet:
        VERBOSE_LEVEL = 0
    else:
        VERBOSE_LEVEL = args.verbose

    # Announce the resolved solver backends so the run is self-documenting.
    lp_b = "CPLEX (commercial)" if use_cplex_lp else "SciPy/HiGHS (free)"
    ilp_b = (
        "CPLEX (commercial)" if use_cplex_ilp else "free MIP (CBC, skipped if pool>800)"
    )
    log_msg(
        f"[Solver] LP = {lp_b} | ILP = {ilp_b} | requested: --solver {args.solver} | "
        f"CPLEX {'available' if HAS_CPLEX else 'unavailable'}",
        level=0,
    )

    # No experiment seed: every heuristic path is deterministic.  Keep the
    # backend determinism switches so GPU reductions use a fixed order.
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass

    # Per-round convergence trace for plotting/reporting
    convergence_trace: List[Dict] = []  # [{round, elapsed, sse, il}, ...]

    # Count how many times each local-search / exact heuristic actually improved the
    # incumbent partition. Used to report which components did real work (vs. being inert).
    heur_counts: Dict[str, int] = {
        "flow": 0,
        "cycle": 0,
        "pairwise": 0,
        "spatial": 0,
        "ilp": 0,
        "dp": 0,
    }

    # Wall-clock start for total-time reporting
    t_start = time.time()

    # Collect hardware/environment info for the results JSON
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    hw_info = {
        "gpu": gpu_name,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "numpy_version": np.__version__,
    }
    try:
        import cplex as _cplex_mod

        hw_info["cplex_version"] = _cplex_mod.Cplex().get_version()
    except Exception:
        hw_info["cplex_version"] = "unavailable"

    # Load and normalize data
    log_msg("[Init] Loading and standardizing data...", level=2)
    data = np.loadtxt(args.csv, delimiter=",")
    Xn = zscore_normalize(data)
    n, d = Xn.shape
    if n > 20000:
        log_msg(
            f"[Init] NOTICE: Dataset scale n={n} > 20,000. Dense O(n^2) exchange-graph "
            f"structures will allocate ~{(4 * n * n) / (1024**3):.2f} GB memory. For very large "
            f"databases, consider candidate arc sparsification.",
            level=0,
        )
    base_sst = compute_sst(Xn)
    # Guard against a degenerate dataset (all rows identical -> SST == 0), which
    # would otherwise cause ZeroDivisionError / Infinity when computing IL%.
    if base_sst <= 1e-12:
        log_msg(
            "[Init] WARNING: total sum-of-squares is ~0 (degenerate / constant "
            "data). Clamping SST to avoid division-by-zero; IL% will be ~0.",
            level=0,
        )
        base_sst = 1e-12

    # Compute static baseline lower bounds
    knn_lb = 0.0
    idlb = 0.0
    cg_lagrangian_lb = 0.0
    if args.lower_bound:
        log_msg("[Init] Computing static lower bounds (k-NN, IDLB)...", level=1)
        knn_lb = compute_knn_lb(Xn, args.k)
        idlb = compute_idlb(Xn, args.k)
        log_msg(
            f"[Init] Static Lower Bounds: k-NN LB = {knn_lb:.8f} ({knn_lb / base_sst * 100.0:.8f}%), IDLB = {idlb:.8f} ({idlb / base_sst * 100.0:.8f}%)",
            level=1,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(0)
        log_msg(f"[Init] Using GPU: {torch.cuda.get_device_name(0)}", level=1)
    else:
        log_msg("[Init] Using CPU", level=1)

    X = torch.tensor(Xn, dtype=torch.float32, device=device)
    X_sq_norms = (X * X).sum(dim=1)
    # Fresh dataset -> drop any 2-partition result cache from a previous dataset
    # (keys include id(X), but this also bounds memory across sequential datasets).
    _2PART_CACHE.clear()

    log_msg("[Init] Computing distance matrices...", level=2)
    D_gpu = squared_cdist(X, X)
    D_cpu_sq = D_gpu.cpu().numpy()
    D_cpu = np.sqrt(np.maximum(D_cpu_sq, 0.0))  # precomputed for cpu operations

    # Resume from the explicitly specified file if given (criterion 3); otherwise use an
    # ablation-namespaced auto file to avoid cross-ablation contamination (criterion 5b).
    _stem = os.path.splitext(os.path.basename(args.csv))[0]
    # Default resume/checkpoint file lives next to the log file (inside the run's
    # output folder) so it never pollutes the working directory and — critically —
    # never gets read unless --resume is explicitly requested (default is --no_resume),
    # which is what keeps the ablations comparable.
    _resume_dir = (
        os.path.dirname(os.path.abspath(args.log_file)) if args.log_file else "."
    )
    resume_file = (
        args.resume_file
        if args.resume_file
        else os.path.join(
            _resume_dir, f"best_labels_{_stem}_k{args.k}_{args.ablation}.npy"
        )
    )
    kmax = args.kmax if args.kmax is not None else 2 * args.k - 1

    # Persistent deterministic pool of visited/generated clusters across initial starts
    # and improvement rounds: maps canonical sorted cluster tuple -> exact float64 SSE.
    _persistent_pool: Dict[Tuple[int, ...], float] = {}

    def verify_and_save(labels_to_save, action, iteration=0, write=True):
        """Validate the candidate partition and (optionally) persist it as the resume file.

        D.11: `write=True` only writes the resume .npy at round-end (one
        disk write / round).  The in-loop calls pass `write=False` so we still
        get the strict validation on every accepted move but avoid hundreds of
        redundant .npy writes per run.  The per-round JSON checkpoint
        (see `_emit_result_file`) independently persists best-so-far (incl. labels).
        """
        strict_verify_partition(
            X, Xn, labels_to_save, args.k, kmax, n, action, iteration,
            check_sse=args.verify_sse,
        )
        _arr_p = (
            labels_to_save
            if isinstance(labels_to_save, np.ndarray)
            else labels_to_save.cpu().numpy()
        )
        for _cl in labels_to_clusters(_arr_p):
            if args.k <= len(_cl) <= kmax:
                _key = tuple(sorted(int(x) for x in _cl))
                if _key not in _persistent_pool:
                    _persistent_pool[_key] = float(cluster_sse(Xn, _key))
        if write:
            np.save(resume_file, _arr_p)

    def log_initial_validity(labels_np, tag):
        """Always log the validity (size constraints + complete assignment) and the
        CPU SSE/IL of the *initial* partition (resume file if given, else fresh init)."""
        _sizes = np.bincount(labels_np)
        _sizes = _sizes[_sizes > 0]
        _n_clusters = int(len(_sizes))
        _min_sz = int(_sizes.min()) if _n_clusters else 0
        _max_sz = int(_sizes.max()) if _n_clusters else 0
        _assigned = int((labels_np >= 0).sum())
        _ok = (_assigned == n) and (_min_sz >= args.k) and (_max_sz <= kmax)
        _sse_cpu = partition_sse_from_labels(Xn, labels_np)
        log_msg(
            f"[{tag}] Initial-partition validity: n_clusters={_n_clusters}, min_size={_min_sz}, "
            f"max_size={_max_sz}, assigned={_assigned}/{n}, constraints_ok={_ok}, "
            f"CPU SSE={_sse_cpu:.8f}, IL={_sse_cpu / base_sst * 100.0:.8f}%",
            level=1,
        )
        if not _ok:
            log_msg(
                f"[{tag}] WARNING: initial partition violates size/assignment constraints "
                f"(k={args.k}, kmax={kmax})!",
                level=0,
            )

    resumed = False

    # Initialize best labels
    if not args.no_resume and os.path.exists(resume_file):
        log_msg(f"[Resume] Loading previous best labels from {resume_file}...", level=1)
        try:
            labels_np = np.load(resume_file)
            if labels_np.shape[0] != n:
                raise ValueError("Mismatch in number of records.")

            sizes = np.bincount(labels_np)
            min_size = sizes[sizes > 0].min() if len(sizes) > 0 else 0
            if min_size < args.k:
                raise ValueError(
                    f"Constraint violation: Found cluster of size {min_size} < k={args.k}."
                )

            best_labels = torch.tensor(labels_np, dtype=torch.long, device=device)
            verified_resume_sse = partition_sse_from_labels(Xn, labels_np)
            # Keep the CPU-verified SSE as the incumbent (matches the init path),
            # not the less-accurate GPU float32 value, so all later improvement
            # comparisons and the final reported SSE are on the exact basis.
            best_sse = verified_resume_sse
            resumed = True

            log_msg(
                f"[Resume] Loaded SSE = {best_sse:.8f} (Verified CPU SSE = {verified_resume_sse:.8f}, IL = {verified_resume_sse / base_sst * 100.0:.8f}%)",
                level=1,
            )
            log_initial_validity(labels_np, "Resume")
        except Exception as e:
            log_msg(
                f"[Resume] Validation failed: {e} -> Restarting from scratch.", level=1
            )
            resumed = False

    if not resumed:
        log_msg("[Init] Running multi-start NPN + 1D DP initialization...", level=1)
        best_init_sse = float("inf")
        best_init_pred = None
        best_init_order = None

        # Deterministic multi-start: the first NPN path always starts at the
        # record farthest from the global data centre.  Any additional starts are
        # chosen by farthest-first traversal, which keeps the starting set spread
        # out without drawing random nodes.  This removes the RNG from the
        # initialisation step entirely, so the incumbent no longer depends on the
        # experiment seed.
        num_starts = max(1, min(n, args.num_init_starts))
        _centre = Xn.mean(axis=0)
        _d2 = np.sum((Xn - _centre) ** 2, axis=1)
        starts = [int(np.argmax(_d2))]
        if num_starts > 1:
            _min_d2 = _d2.astype(np.float64, copy=True)
            for _ in range(num_starts - 1):
                _last = Xn[starts[-1]]
                _min_d2 = np.minimum(_min_d2, np.sum((Xn - _last) ** 2, axis=1))
                _min_d2[starts] = -np.inf
                starts.append(int(np.argmax(_min_d2)))

        for start_node in starts:
            tsp_order = greedy_nn_path(D_cpu_sq, start_node)
            cum_norm = np.zeros(n + 1)
            cum_coord = np.zeros((n + 1, d))
            Xn_ordered = Xn[tsp_order]
            cum_norm[1:] = np.cumsum(np.sum(Xn_ordered**2, axis=1))
            cum_coord[1:] = np.cumsum(Xn_ordered, axis=0)
            dp, pred = run_dp_numba(n, args.k, cum_norm, cum_coord)
            # Harvest all B initial DP partitions' clusters into the persistent pool
            _ci = n
            while _ci > 0:
                _pi = int(pred[_ci])
                _cl = tuple(sorted(int(x) for x in tsp_order[_pi:_ci]))
                if args.k <= len(_cl) <= kmax and _cl not in _persistent_pool:
                    _persistent_pool[_cl] = float(cluster_sse(Xn, _cl))
                _ci = _pi
            if dp[n] < best_init_sse:
                best_init_sse = dp[n]
                best_init_order = tsp_order
                best_init_pred = pred

        labels_np = np.full(n, -1, dtype=int)
        curr_label = 0
        curr_idx = n
        while curr_idx > 0:
            prev_idx = best_init_pred[curr_idx]
            labels_np[best_init_order[prev_idx:curr_idx]] = curr_label
            curr_label += 1
            curr_idx = prev_idx

        best_labels = torch.tensor(labels_np, dtype=torch.long, device=device)
        best_sse = best_init_sse

        verified_init_sse = partition_sse_from_labels(Xn, labels_np)
        log_msg(
            f"[Init] Initial SSE = {best_sse:.8f} (Verified CPU SSE = {verified_init_sse:.8f}, IL = {verified_init_sse / base_sst * 100.0:.8f}%)",
            level=1,
        )
        log_initial_validity(labels_np, "Init")
        verify_and_save(best_labels, "Initialization")

    initial_sse = best_sse
    init_il = float(initial_sse / base_sst * 100.0)

    # Lower-bound placeholders (populated near the end). Initialised here so the
    # per-round best-so-far checkpoint can reference them safely before the final
    # block computes the actual bound.
    lower_bound_sse = None
    lower_bound_il = None

    global LOG_FILE_HANDLE
    if args.log_file:
        os.makedirs(os.path.dirname(args.log_file), exist_ok=True)
        # Open the log file as UTF-8 so any (even decorative) non-ASCII glyph
        # never raises on write.  Combined with the encoding-safe log_msg
        # below, this makes the run robust on Windows codepages (cp1252).
        LOG_FILE_HANDLE = open(args.log_file, "w", encoding="utf-8", errors="replace")

    t0 = time.time()
    _last_trace_elapsed = 0.0
    # Seed convergence trace with initial point
    convergence_trace.append(
        {
            "round": 0,
            "elapsed": 0.0,
            "sse": float(initial_sse),
            "il": init_il,
            "phase": "init",
        }
    )

    # Global column pool iteration counter (persists across rounds for correct pruning)
    _pool_iter = 0

    # Whether the round loop terminated by convergence (vs. timeout/interrupt).
    optimization_converged = False

    # Persisted exchange-graph state (W, W_rec, groups, mu_t, n_t, dist_b_to_own_mu,
    # N, labels).  Carried ACROSS rounds so each round's Step B can be incrementally
    # updated (via update_W_tensors on the few changed groups) instead of a full
    # O(n^2) construct_W_tensors rebuild.  ALSO fixes a latent NameError: _w_state
    # was previously only assigned *inside* the loop, so the first Step B reference
    # would crash.  Initialised once here.
    _w_state = None

    # Core matheuristic loop
    try:
        # Static seed columns (local neighborhoods + KMeans partitions) depend only on
        # Xn / k / seed, never on the current partition, so compute them ONCE and reuse
        # every round instead of regenerating get_optimized_local_groups + KMeans each
        # round (pure waste once the partition has stabilised).
        _static_seed_pool = None
        _pricing_nbr_table = None
        # Best SSE at the time of the last ILP solve; lets Step E skip itself when the
        # partition is unchanged (see the Step E guard below).
        last_ilp_sse = float("inf")

        # F.15 reporting accumulators (journal detail): per-stage wall time and
        # SSE delta (how much each component actually improved the incumbent),
        # CG iterations executed, ILP solve time, final pool size, and the
        # "incumbent optimal over the CG column pool" certificate.
        _stage_time = {
            k: 0.0 for k in ("flow", "cycle", "pairwise", "spatial", "ilp", "dp")
        }
        _stage_delta = {
            k: 0.0 for k in ("flow", "cycle", "pairwise", "spatial", "ilp", "dp")
        }
        _cycle_stats = {
            "candidates_by_L": {},
            "valid_by_L": {},
            "applied_by_L": {},
            "applied_delta_by_L": {},
            "revisit_4_evaluated": 0,
            "revisit_4_rejected_by_corr": 0,
            "revisit_4_accepted_to_mwis": 0,
            "revisit_4_applied": 0,
            "revisit_4_applied_delta": 0.0,
        }
        _max_cpu_gpu_diff = 0.0
        _cg_iters_run = 0
        _ilp_solve_time = 0.0
        _pool_size = 0
        _ilp_optimal_over_pool = False

        # ── Journal solver-diagnostic accumulators ───────────────────────
        # solver_status   : CPLEX status (optimal / feasible_time_limited /
        #                   infeasible / unknown / aborted) or the sentinels
        #                   'not_invoked' (Step E disabled, e.g. no_cg) / 'skipped'
        #                   (free backend unavailable or pool too large).
        # time_limit_reached : True if the global wall-clock cap stopped the run.
        # exact_pricing_used : True if the exact CPLEX MIQP pricing subproblem
        #                   ran (final Lagrangian LB).
        # num_pricing_exact : total # of exact pricing subproblems solved.
        # sizes_explored    : cluster sizes explored by exact pricing (range(k, 2k)).
        # reduced_cost_tol  : CG stopping reduced-cost tolerance (absolute).
        # mip_gap           : achieved CPLEX MIP gap (None if not CPLEX).
        # rmp_objective     : final RMP LP-relaxation objective (valid LB).
        # columns_generated  : total # of columns added to the CG pool.
        _solver_status = "not_invoked"
        _time_limit_reached = False
        _exact_pricing_used = False
        _num_pricing_exact = 0
        _sizes_explored = None
        _reduced_cost_tol = 1e-4  # matches CG stop test: min_rc >= -1e-4
        _mip_gap = None
        _rmp_objective = None
        _columns_generated = 0

        # final_bound_type: "certified" if a proven lower bound is available
        # (precomputed lb46.py value, or the internal k-NN / IDLB / CG-Lagrangian),
        # else "heuristic" (only the incumbent upper bound exists).
        if args.lower_bound_value is not None:
            _final_bound_type = "certified"
            _bound_source = "lb46_external"
        elif args.lower_bound:
            _final_bound_type = "certified"
            _bound_source = "internal_knn_idlb_cg"
        else:
            _final_bound_type = "heuristic"
            _bound_source = "none"

        for round_idx in range(1, args.max_refine_rounds + 1):
            if time.time() - t0 >= args.time_limit:
                _time_limit_reached = True
                log_msg(
                    f"\n[Time Limit] {args.time_limit}s reached. Stopping optimization.",
                    level=0,
                )
                break

            # Periodic convergence sampling for the SSE-vs-time figure. Independent of
            # round count: append a sample whenever trace_interval seconds of wall-clock
            # time have elapsed since the previous sample (captures sub-round progress).
            _elapsed_now = time.time() - t0
            if _elapsed_now - _last_trace_elapsed >= args.trace_interval:
                _periodic_sse = float(
                    partition_sse_from_labels(Xn, best_labels.cpu().numpy())
                )
                convergence_trace.append(
                    {
                        "round": round_idx,
                        "elapsed": float(_elapsed_now),
                        "sse": _periodic_sse,
                        "il": float(_periodic_sse / base_sst * 100.0),
                        "phase": "periodic",
                    }
                )
                _last_trace_elapsed = _elapsed_now

            log_msg("\n" + "=" * 80, level=1)
            if args.verify_sse:
                cpu_sse = partition_sse_from_labels(Xn, best_labels.cpu().numpy())
                log_msg(
                    f"ROUND {round_idx} | {dataset_name} k={args.k} [{args.ablation}] | "
                    f"Validated CPU SSE = {cpu_sse:.8f} (IL = {cpu_sse / base_sst * 100.0:.8f}%)",
                    level=1,
                )
            else:
                log_msg(
                    f"ROUND {round_idx} | {dataset_name} k={args.k} [{args.ablation}] | "
                    f"SSE = {best_sse:.8f} (IL = {best_sse / base_sst * 100.0:.8f}%)",
                    level=1,
                )
            log_msg("=" * 80, level=1)

            round_start_sse = best_sse
            kmax = args.kmax if args.kmax is not None else 2 * args.k - 1

            # COST NOTE: partition_sse_from_labels (CPU, O(n*d) + a groupby) is only
            # called here (round start) and at round-end when --verify_sse is passed;
            # it also runs on every periodic trace sample (independent of this flag,
            # needed for the SSE-vs-time figure). By default (--verify_sse off) both
            # round-start and round-end reuse the already CPU-exact best_sse instead.

            # Tracks whether any cheap heuristic (A/B/C/D) improved the partition
            # this round. Used to gate the expensive CG+ILP step (Step E): with
            # --adaptive_heuristics, CG+ILP runs only when these heuristics are
            # stuck (non-improving).
            _heur_improved = False
            # NOTE: _w_state is intentionally NOT reset here — it is initialised
            # ONCE before the round loop and REUSED ACROSS rounds (see A.1): when
            # centroids / cluster count N are unchanged the cached exchange-graph
            # state is incrementally updated via update_W_tensors instead of a full
            # O(N^2) construct_W_tensors rebuild.  It is only rebuilt when the
            # centroid fingerprint / N actually changes.

            inner_loop = True
            inner_iter = 0
            while inner_loop:
                # Termination safeguards for the inner (multi-neighborhood) loop.
                # The loop only ends on its own when a full A->B->C->D->E->F pass makes
                # no improvement.  If the search keeps finding (slow / cycling) improvements
                # it would otherwise run until the driver hard-kills the process at
                # time_limit+120s, leaving NO output JSON.  Checking the global time limit
                # HERE guarantees optimal47 stops cleanly and emits its best-so-far, and the
                # iteration cap is a backstop against a non-converging inner loop when no
                # tight time limit is set.
                inner_iter += 1
                if time.time() - t0 >= args.time_limit:
                    _time_limit_reached = True
                    log_msg(
                        f"\n[Time Limit] {args.time_limit}s reached inside refinement loop "
                        f"(inner iter {inner_iter}). Emitting best-so-far.",
                        level=0,
                    )
                    break
                if inner_iter > args.max_inner_iters:
                    optimization_converged = False
                    log_msg(
                        f"\n[Inner cap] reached max_inner_iters={args.max_inner_iters} without "
                        f"a local optimum; emitting best-so-far.",
                        level=0,
                    )
                    break
                _pass_start_sse = best_sse
                # ----------------------------------------------------
                # Step A: Flow Reassignment
                # ----------------------------------------------------
                log_msg("[Step A] Running Flow Reassignment...", level=1)
                _t_flow = time.time()
                _sse_before_flow = best_sse
                labels_flow, sse_flow = phase_A_flow_reassignment(
                    Xn,
                    best_labels.cpu().numpy(),
                    args.k,
                    kmax,
                    max_iters=args.flow_max_iters,
                    sparsify_top_m=args.flow_top_m,
                    device="cuda" if torch.cuda.is_available() else "cpu",
                    use_cplex=use_cplex_lp,
                )
                if sse_flow < best_sse - 1e-9:
                    # CPU confirmation: sse_flow (esp. from the CPLEX/LP flow backend)
                    # may carry float artifacts; re-check the candidate on the CPU before
                    # promoting it to the incumbent.  Only a CPU-verified improvement
                    # is accepted, so the published SSE is exact & reproducible.
                    _cand_cpu = partition_sse_from_labels(Xn, labels_flow)
                    if _cand_cpu < best_sse - 1e-9:
                        best_sse = _cand_cpu
                        best_labels = torch.tensor(
                            labels_flow, dtype=torch.long, device=device
                        )
                        _heur_improved = True
                        verify_and_save(
                            best_labels, "Flow Reassignment", round_idx, write=False
                        )
                        heur_counts["flow"] += 1
                        _stage_time["flow"] += time.time() - _t_flow
                        _stage_delta["flow"] += _sse_before_flow - best_sse
                        log_msg(
                            f"  -> Flow Reassignment improved SSE to {best_sse:.8f} (IL = {best_sse / base_sst * 100.0:.8f}%)",
                            level=1,
                        )

                else:
                    _stage_time["flow"] += time.time() - _t_flow

                adaptive_cg = not args.no_adaptive_cg

                # ----------------------------------------------------
                # Step B: Batched GPU Cycle Cancellation
                # ----------------------------------------------------
                log_msg("[Step B] Running Batched GPU Cycle Cancellation...", level=1)
                _t_cycle = time.time()
                _sse_before_cycle = best_sse
                labels_t = best_labels.clone()
                N = int(labels_t.max().item() + 1)

                # Reuse the persisted cycle graph across rounds: incrementally update
                # only the groups whose membership changed since last round (exact),
                # falling back to a full rebuild when the cluster count N differs.
                if _w_state is not None and N == _w_state[6]:
                    prev_labels = _w_state[7]
                    if torch.equal(prev_labels, labels_t):
                        W, W_rec, groups, mu_t, n_t, dist_b_to_own_mu = _w_state[:6]
                    else:
                        W, W_rec, groups, mu_t, n_t, dist_b_to_own_mu = _w_state[:6]
                        changed_recs = torch.nonzero(labels_t != prev_labels).flatten()
                        changed_groups = set(prev_labels[changed_recs].tolist()) | set(
                            labels_t[changed_recs].tolist()
                        )
                        for g in changed_groups:
                            groups[g] = torch.nonzero(
                                labels_t == g, as_tuple=False
                            ).flatten()
                        update_W_tensors(
                            X,
                            W,
                            W_rec,
                            groups,
                            labels_t,
                            mu_t,
                            n_t,
                            changed_groups,
                            X_sq_norms,
                            D_gpu,
                            dist_b_to_own_mu,
                        )
                    _w_state = (
                        W,
                        W_rec,
                        groups,
                        mu_t,
                        n_t,
                        dist_b_to_own_mu,
                        N,
                        labels_t.clone(),
                    )
                else:
                    W, W_rec, groups, mu_t, n_t, dist_b_to_own_mu = construct_W_tensors(
                        X, labels_t, N, X_sq_norms, D_gpu
                    )
                    _w_state = (
                        W,
                        W_rec,
                        groups,
                        mu_t,
                        n_t,
                        dist_b_to_own_mu,
                        N,
                        labels_t.clone(),
                    )

                active_groups = set(range(N))
                max_iter = 100
                it = 0
                search_high_order = False

                while it < max_iter:
                    # M2: hard time limit inside the cycle-cancellation loop so a
                    # long-running iteration cannot overrun the global cap.
                    if time.time() - t0 >= args.time_limit:
                        _time_limit_reached = True
                        log_msg(
                            f"\n[Time Limit] {args.time_limit}s reached inside Step B cycle loop "
                            f"(iter {it}). Emitting best-so-far.",
                            level=0,
                        )
                        break
                    cycles = []
                    if not search_high_order:
                        rec_limit = min(args.max_cycle_len, args.max_record_dense_L)
                        if args.ablation == "no_high_order":
                            rec_limit = min(rec_limit, 4)
                        cycles = detect_record_cycles_up_to_L(
                            W_rec,
                            labels_t,
                            groups,
                            max_record_L=rec_limit,
                            active_groups=active_groups,
                            X_cpu=Xn,
                            stats_out=_cycle_stats,
                        )
                        if cycles:
                            cycles.sort(
                                key=lambda x: (
                                    x["cost"],
                                    tuple(
                                        x.get(
                                            "global_records",
                                            x.get("cycle_records", ()),
                                        )
                                    ),
                                )
                            )
                    else:
                        if (
                            args.max_cycle_len > args.max_record_dense_L
                            and args.ablation != "no_high_order"
                        ):
                            log_msg(
                                f"      [Cycle Search] No L<={args.max_record_dense_L} record cycles left. Searching for L={args.max_record_dense_L + 1}..{args.max_dense_cycle_len} (Dense Cluster APSP)...",
                                level=2,
                            )
                            cycles = find_dense_negative_cycles(
                                W,
                                W_rec,
                                groups,
                                max_L=args.max_dense_cycle_len,
                                active_groups=active_groups,
                                min_L=args.max_record_dense_L + 1,
                            )
                            if cycles:
                                cycles.sort(
                                    key=lambda x: (
                                        x["cost"],
                                        tuple(
                                            x.get(
                                                "global_records",
                                                x.get("cycle_records", ()),
                                            )
                                        ),
                                    )
                                )

                    if not cycles:
                        if not search_high_order and args.ablation != "no_high_order":
                            search_high_order = True
                            active_groups = set(range(N))
                            continue
                        else:
                            log_msg(
                                f"  [Step B] Iter {it} | Cycle Cancellation converged.",
                                level=2,
                            )
                            break

                    changed_in_batch = set()
                    applied_count = 0

                    # Exhaustive independent cycle application (with deterministic node safeguard)
                    n_cycles = len(cycles)
                    _mwis_exact_ok = False
                    if n_cycles <= 100:
                        conflict = [0] * n_cycles
                        for i in range(n_cycles):
                            set_i = set(cycles[i]["groups"])
                            for j in range(i + 1, n_cycles):
                                if not set_i.isdisjoint(cycles[j]["groups"]):
                                    conflict[i] |= 1 << j
                                    conflict[j] |= 1 << i

                        best_cost = 0.0
                        best_mask = 0
                        total_possible_cost = sum(c["cost"] for c in cycles)

                        stack = [(0, 0, 0.0, total_possible_cost)]
                        _bnb_nodes = 0
                        _bnb_aborted = False

                        while stack:
                            _bnb_nodes += 1
                            if _bnb_nodes > 200000:
                                _bnb_aborted = True
                                break
                            idx, current_mask, current_cost, remaining_cost_bound = (
                                stack.pop()
                            )
                            if current_cost + remaining_cost_bound >= best_cost - 1e-9:
                                continue
                            if idx == n_cycles:
                                if current_cost < best_cost:
                                    best_cost = current_cost
                                    best_mask = current_mask
                                continue
                            c_cost = cycles[idx]["cost"]
                            new_bound = remaining_cost_bound - c_cost
                            stack.append(
                                (idx + 1, current_mask, current_cost, new_bound)
                            )
                            if (current_mask & conflict[idx]) == 0:
                                stack.append(
                                    (
                                        idx + 1,
                                        current_mask | (1 << idx),
                                        current_cost + c_cost,
                                        new_bound,
                                    )
                                )

                        if not _bnb_aborted:
                            cycles_to_apply = []
                            for i in range(n_cycles):
                                if (best_mask & (1 << i)) != 0:
                                    cycles_to_apply.append(cycles[i])
                            _mwis_exact_ok = True

                    if not _mwis_exact_ok:
                        # Max-Weight Independent Set (MWIS) greedy approximation
                        cycles_sorted = sorted(
                            cycles,
                            key=lambda x: (
                                x["cost"] / len(x["groups"]),
                                x["cost"],
                                tuple(x.get("global_records", x.get("cycle_records", ()))),
                            ),
                        )
                        cycles_to_apply = []
                        used_groups = set()
                        for c in cycles_sorted:
                            if not any(g in used_groups for g in c["groups"]):
                                cycles_to_apply.append(c)
                                used_groups.update(c["groups"])

                    applied_L_gt_4 = 0
                    cost_L_gt_4 = 0.0
                    for res in cycles_to_apply:
                        _cr = res.get("cycle_records", res.get("global_records"))
                        log_msg(
                            f"  [Cycle] {res.get('type', '?')}  cost={res['cost']:.8f}  records={_cr}",
                            level=1,
                        )
                        groups_involved = res["groups"]
                        if any(g in changed_in_batch for g in groups_involved):
                            continue
                        changed = apply_cycle_and_update(labels_t, groups, res)
                        changed_in_batch.update(changed)
                        applied_count += 1
                        try:
                            c_type = res.get("type", "")
                            if c_type.startswith("L="):
                                l_val = int(c_type.split("=")[1])
                                _cycle_stats["applied_by_L"][l_val] = (
                                    _cycle_stats["applied_by_L"].get(l_val, 0) + 1
                                )
                                _cycle_stats["applied_delta_by_L"][l_val] = (
                                    _cycle_stats["applied_delta_by_L"].get(l_val, 0.0)
                                    + float(res["cost"])
                                )
                                if res.get("is_revisit"):
                                    _cycle_stats["revisit_4_applied"] += 1
                                    _cycle_stats["revisit_4_applied_delta"] += float(
                                        res["cost"]
                                    )
                                if l_val > 4:
                                    applied_L_gt_4 += 1
                                    cost_L_gt_4 += res["cost"]
                            elif c_type:
                                l_val = len(
                                    res.get("cycle_records", res.get("global_records", []))
                                )
                                if l_val > 0:
                                    _cycle_stats["applied_by_L"][l_val] = (
                                        _cycle_stats["applied_by_L"].get(l_val, 0) + 1
                                    )
                                    _cycle_stats["applied_delta_by_L"][l_val] = (
                                        _cycle_stats["applied_delta_by_L"].get(l_val, 0.0)
                                        + float(res["cost"])
                                    )
                                    if l_val > 4:
                                        applied_L_gt_4 += 1
                                        cost_L_gt_4 += res["cost"]
                        except Exception:
                            pass

                    if applied_count == 0:
                        break

                    update_W_tensors(
                        X,
                        W,
                        W_rec,
                        groups,
                        labels_t,
                        mu_t,
                        n_t,
                        changed_in_batch,
                        X_sq_norms,
                        D_gpu,
                        dist_b_to_own_mu,
                    )
                    log_msg(
                        f"  [Step B] Iter {it} | Applied {applied_count} independent batched cycles.",
                        level=2,
                    )
                    if applied_L_gt_4 > 0:
                        log_msg(
                            f"  [Step B] Iter {it} | Applied {applied_L_gt_4} cycles of length L>4 (sum of exchange costs = {cost_L_gt_4:.8f}).",
                            level=1,
                        )
                    if search_high_order:
                        log_msg(
                            "      [Cycle Search] Applied L>4 cycles. Resetting search to L<=4...",
                            level=2,
                        )
                    search_high_order = False
                    active_groups = changed_in_batch
                    it += 1

                # CPU confirmation of the candidate (see header note): the GPU SSE is
                # float32 and can differ from the exact float64 SSE.  Promote the
                # incumbent only when the CPU evaluation also improves, so the
                # published SSE is exact and reproducible.
                _cand_np = labels_t.cpu().numpy()
                _cand_cpu = partition_sse_from_labels(Xn, _cand_np)
                try:
                    _cand_gpu = sse_on_gpu(X, labels_t, int(labels_t.max().item()) + 1)
                    _max_cpu_gpu_diff = max(_max_cpu_gpu_diff, abs(_cand_cpu - _cand_gpu))
                except Exception:
                    pass
                if _cand_cpu < best_sse - 1e-5:
                    best_sse = _cand_cpu
                    best_labels = torch.tensor(
                        _cand_np, dtype=torch.long, device=device
                    )
                    _heur_improved = True
                    verify_and_save(
                        best_labels, "Cycle Cancellation", round_idx, write=False
                    )
                    heur_counts["cycle"] += 1
                    _stage_time["cycle"] += time.time() - _t_cycle
                    _stage_delta["cycle"] += _sse_before_cycle - best_sse
                    log_msg(
                        f"  -> Cycle Cancellation improved SSE to {best_sse:.8f} (IL = {best_sse / base_sst * 100.0:.8f}%)",
                        level=1,
                    )

                    if args.continue_on_improvement:
                        continue
                else:
                    _stage_time["cycle"] += time.time() - _t_cycle

                # ----------------------------------------------------
                # Step C: Pairwise Consistency Improvement
                # ----------------------------------------------------
                # Start the Step C wall clock *before* the ablation guard (mirrors Step D)
                # so it is always bound: no_pairwise records ~0 time, which is correct.
                _t_pairwise = time.time()
                _sse_before_pairwise = best_sse
                _pairwise_improved = False
                if args.ablation != "no_pairwise":
                    log_msg("[Step C] Running Pairwise Consistency Improvement...", level=1)
                    labels_t = best_labels.clone()
                    N = int(labels_t.max().item() + 1)
                    sort_idx = torch.argsort(labels_t, stable=True)
                    counts = torch.bincount(labels_t, minlength=N)
                    groups = list(torch.split(sort_idx, counts.tolist()))

                    d_pts = X.shape[1]
                    sums = torch.zeros(N, d_pts, device=X.device, dtype=X.dtype)
                    ones = torch.ones(X.shape[0], device=X.device, dtype=X.dtype)
                    counts_f = torch.zeros(N, device=X.device, dtype=torch.float32)
                    counts_f.scatter_add_(0, labels_t, ones)
                    sums.scatter_add_(0, labels_t[:, None].expand(-1, d_pts), X)
                    mu_t = sums / counts_f[:, None].clamp_min(1.0)
                    mu_t[counts_f == 0] = 0.0

                    # Precompute squared norms of X once for Step C
                    X_sq_norms_stepc = (X * X).sum(dim=1)

                    max_nbrs = max(50, args.move_graph_neighbors)
                    pair_k = min(int(max_nbrs), max(1, N - 1))
                    # Persistent centroid square-distance matrix: rebuilt once here, then
                    # only the changed rows/cols are patched between iterations below
                    # (avoids a full O(M^2 d) GEMM on every improvement).
                    cent_dist = squared_cdist(mu_t, mu_t)
                    cent_dist.fill_diagonal_(float("inf"))
                    _, idx = torch.topk(
                        cent_dist, pair_k, dim=1, largest=False, sorted=True
                    )
                    neighbor_indices = idx.cpu().numpy().astype(np.int64)

                    active_groups = set(range(N))
                    it_pairs = 0
                    while it_pairs < max_iter:
                        # M2: hard time limit inside the pairwise loop.
                        if time.time() - t0 >= args.time_limit:
                            _time_limit_reached = True
                            log_msg(
                                f"\n[Time Limit] {args.time_limit}s reached inside Step C pairwise loop "
                                f"(iter {it_pairs}). Emitting best-so-far.",
                                level=0,
                            )
                            break
                        changed_pairs = check_pairwise_consistency(
                            X,
                            labels_t,
                            groups,
                            args.k,
                            limit=max_nbrs,
                            active_groups=active_groups,
                            neighbor_indices=neighbor_indices,
                            kmax=kmax,
                            centroids=mu_t,
                            X_sq_norms=X_sq_norms_stepc,
                        )
                        if len(changed_pairs) > 0:
                            # ── Incremental centroid & count update (O(k*d) for changed clusters) ──
                            for gid in changed_pairs:
                                pts_g = groups[gid]
                                cnt_g = len(pts_g)
                                counts_f[gid] = float(cnt_g)
                                if cnt_g > 0:
                                    sums[gid] = X[pts_g].sum(dim=0)
                                    mu_t[gid] = sums[gid] / cnt_g
                                else:
                                    sums[gid].zero_()
                                    mu_t[gid].zero_()

                            # ── Patch only the changed centroid rows/cols, then re-topk
                            # (keeps the neighbor graph exact while avoiding a full M^2 GEMM) ──
                            cls = torch.tensor(
                                sorted(changed_pairs), device=X.device, dtype=torch.long
                            )
                            cg = mu_t[cls]  # (len, N, d) distances from changed centroids
                            diff = mu_t[None, :, :] - cg[:, None, :]  # (len, N, d)
                            cent_dist[cls, :] = (diff**2).sum(dim=2)
                            cent_dist[:, cls] = cent_dist[cls, :].T
                            cent_dist.fill_diagonal_(float("inf"))
                            _, idx = torch.topk(
                                cent_dist, pair_k, dim=1, largest=False, sorted=True
                            )
                            neighbor_indices = idx.cpu().numpy().astype(np.int64)

                            log_msg(
                                f"  [Step C] Iter {it_pairs} | Pairwise consistency improved partition.",
                                level=2,
                            )
                            it_pairs += 1
                            active_groups = changed_pairs
                        else:
                            log_msg(f"  [Step C] Pairwise Improvement converged.", level=2)
                            break

                    # ── Hybrid GPU/CPU SSE Gating ──
                    _cand_gpu_sse = sse_on_gpu(X, labels_t, N)
                    if _cand_gpu_sse < best_sse - 1e-5:
                        _cand_np = labels_t.cpu().numpy()
                        _cand_cpu = partition_sse_from_labels(Xn, _cand_np)
                        if _cand_cpu < best_sse - 1e-5:
                            _pairwise_improved = True
                            best_sse = _cand_cpu
                            best_labels = torch.tensor(
                                _cand_np, dtype=torch.long, device=device
                            )
                            _heur_improved = True
                            verify_and_save(
                                best_labels, "Pairwise Improvement", round_idx, write=False
                            )
                            heur_counts["pairwise"] += 1
                            _stage_time["pairwise"] += time.time() - _t_pairwise
                            _stage_delta["pairwise"] += _sse_before_pairwise - best_sse
                            log_msg(
                                f"  -> Pairwise Improvement improved SSE to {best_sse:.8f} (IL = {best_sse / base_sst * 100.0:.8f}%)",
                                level=1,
                            )
                            if args.continue_on_improvement:
                                continue

                if not _pairwise_improved:
                    _stage_time["pairwise"] += time.time() - _t_pairwise

                # ----------------------------------------------------
                # Step D: Spatial Move Graph (Fallback)
                # ----------------------------------------------------
                # F.15: start the Step D wall clock *before* the enable guard so it is
                # always bound (Step D is OFF by default -> records ~0 time, which is
                # correct).  Defining it only inside the guard caused an
                # UnboundLocalError on the unconditional timing line below.
                _t_spatial = time.time()
                _sse_before_spatial = best_sse
                if args.enable_move_graph:
                    log_msg("[Step D] Running Exact Spatial Move Graph...", level=1)
                    labels_t = best_labels.clone()
                    N = int(labels_t.max().item() + 1)
                    active_groups = set(range(N))
                    it_move = 0
                    while it_move < max_iter:
                        # COST NOTE: Step D also does a full O(n^2) construct_W_tensors
                        # every iteration.  Reuse update_W_tensors on the changed groups
                        # (carry _w_state across iterations as Step B does).  Step D is OFF
                        # by default (--enable_move_graph), so this is only a concern if you
                        # enable it for the spatial-move-graph ablation.
                        W, W_rec, groups, mu_t, n_t, dist_b_to_own_mu = (
                            construct_W_tensors(X, labels_t, N, X_sq_norms, D_gpu)
                        )
                        max_nbrs = max(50, args.move_graph_neighbors)
                        neighbor_indices = _gpu_centroid_knn(mu_t, max_nbrs)

                        old_gpu_sse = sse_on_gpu(X, labels_t, N)
                        old_labels_np = labels_t.cpu().numpy()
                        labels_np, new_sse = cancel_negative_cycles(
                            Xn,
                            old_labels_np,
                            args.k,
                            kmax,
                            num_nbrs=args.move_graph_neighbors,
                            neighbor_indices=neighbor_indices,
                            changed_groups=active_groups,
                        )
                        labels_t = torch.tensor(
                            labels_np, dtype=torch.long, device=device
                        )
                        N = int(labels_t.max().item() + 1)
                        new_gpu_sse = sse_on_gpu(X, labels_t, N)

                        if new_gpu_sse < old_gpu_sse - 1e-5:
                            log_msg(
                                f"  [Step D] Iter {it_move} | Spatial move graph improved partition (dSSE={old_gpu_sse - new_gpu_sse:.8f}).",
                                level=2,
                            )
                            it_move += 1
                            changed_indices = np.flatnonzero(labels_np != old_labels_np)
                            active_groups = set(old_labels_np[changed_indices]).union(
                                set(labels_np[changed_indices])
                            )
                        else:
                            log_msg(
                                f"  [Step D] Spatial move graph converged.", level=2
                            )
                            break

                    # CPU confirmation of the Step D candidate (see header note).  The
                    # internal move-graph loop above still uses GPU SSE only to decide
                    # whether to keep iterating; we re-verify the final incumbent on
                    # the CPU before promoting it, so the published SSE is exact.
                    _cand_np = labels_t.cpu().numpy()
                    _cand_cpu = partition_sse_from_labels(Xn, _cand_np)
                    if _cand_cpu < best_sse - 1e-5:
                        best_sse = _cand_cpu
                        best_labels = torch.tensor(
                            _cand_np, dtype=torch.long, device=device
                        )
                        _heur_improved = True
                        verify_and_save(
                            best_labels, "Spatial Move Graph", round_idx, write=False
                        )
                        heur_counts["spatial"] += 1
                        _stage_delta["spatial"] += _sse_before_spatial - best_sse
                        log_msg(
                            f"  -> Spatial Move Graph improved SSE to {best_sse:.8f} (IL = {best_sse / base_sst * 100.0:.8f}%)",
                            level=1,
                        )
                        if args.continue_on_improvement:
                            _stage_time["spatial"] += time.time() - _t_spatial
                            continue

                # Record Step D wall time (covers both the disabled case and the
                # "ran but didn't improve" fall-through).  The improving case
                # already recorded its time before `continue`.
                _stage_time["spatial"] += time.time() - _t_spatial

                # ----------------------------------------------------
                # Step E: Column Generation & CPLEX ILP
                # ----------------------------------------------------
                # F.15: start the Step E wall clock and remember the incumbent
                # SSE so we can attribute time/delta to the ILP stage.
                _t_ilp = time.time()
                _sse_before_ilp = best_sse
                if args.ablation == "no_cg":
                    log_msg(
                        "[Step E] Ablation=no_cg: Skipping Column Generation & ILP phase.",
                        level=1,
                    )
                else:
                    _run_step_e = best_sse < last_ilp_sse - 1e-9
                    if _run_step_e:
                        log_msg(
                            f"[Step E] Running Column Generation (RMP: {'CPLEX' if use_cplex_lp else 'SciPy/HiGHS'}, ILP: {'CPLEX' if use_cplex_ilp else 'free/skipped'})...",
                            level=1,
                        )
                        current_best_clusters = labels_to_clusters(
                            best_labels.cpu().numpy()
                        )

                        # Initialize pool with current best partition's clusters + the static
                        # seed columns (local neighborhoods + KMeans), built once and cached.
                        if _static_seed_pool is None:
                            _static_seed_pool = []
                            init_fast_sse(Xn)
                            local_records = np.arange(n)
                            if args.local_columns and args.local_columns < n:
                                # Fixed seed: the pool must not vary with --seed.
                                rng_loc = np.random.default_rng(1405)
                                local_records = np.sort(
                                    rng_loc.choice(
                                        n, size=args.local_columns, replace=False
                                    )
                                )
                            opt_local_groups = get_optimized_local_groups(
                                Xn,
                                D_cpu,
                                args.k,
                                m_factor=3,
                                records=local_records.tolist(),
                            )
                            for g in opt_local_groups:
                                _static_seed_pool.append(tuple(sorted(g["indices"])))
                            from sklearn.cluster import MiniBatchKMeans

                            sizes_to_try = sorted(list({args.k, 2 * args.k - 1}))
                            kmeans_added = 0
                            for sz in sizes_to_try:
                                K_target = max(1, n // sz)
                                if K_target >= 2:
                                    try:
                                        kmeans = MiniBatchKMeans(
                                            n_clusters=K_target,
                                            # Fixed seed: the pool must not vary
                                            # with --seed, otherwise the ILP can
                                            # return different incumbents.
                                            random_state=1405,
                                            batch_size=min(1024, n),
                                            n_init=3,
                                            max_iter=20,
                                        )
                                        kmeans_labels = kmeans.fit_predict(Xn)
                                        for l in range(K_target):
                                            indices = np.where(kmeans_labels == l)[0]
                                            # A KMeans cluster may violate the k-anonymity
                                            # bounds (too small or too large). Decompose it
                                            # into valid microaggregation groups via 1D
                                            # microaggregation (NPN order + exact DP) so
                                            # every column fed to pricing/ILP is feasible.
                                            for g in npn_partition_indices(
                                                Xn, D_cpu_sq, indices, args.k, kmax
                                            ):
                                                _static_seed_pool.append(g)
                                                kmeans_added += 1
                                                if (
                                                    args.kmeans_clusters
                                                    and kmeans_added
                                                    >= args.kmeans_clusters
                                                ):
                                                    break
                                    except Exception:
                                        pass
                                if (
                                    args.kmeans_clusters
                                    and kmeans_added >= args.kmeans_clusters
                                ):
                                    break

                        if _pricing_nbr_table is None:
                            _pricing_nbr_table = build_pricing_neighbors(
                                D_cpu, max(30, 3 * args.k)
                            )

                        _pmax_init = getattr(args, "pool_max", 8000)
                        _base_keys = set(current_best_clusters) | set(_static_seed_pool)
                        _extra_keys = [
                            _cl
                            for _cl, _ in sorted(
                                (
                                    (_cl, _sse)
                                    for _cl, _sse in _persistent_pool.items()
                                    if _cl not in _base_keys
                                ),
                                key=lambda kv: (kv[1], kv[0]),
                            )
                        ]
                        _max_extra = max(0, _pmax_init - len(_base_keys))
                        pool = sorted(_base_keys | set(_extra_keys[:_max_extra]))

                        rmp_pool = []
                        for g in pool:
                            rmp_pool.append(
                                {
                                    "indices": list(g),
                                    "sse": _persistent_pool.get(g, cluster_sse(Xn, g)),
                                    "iter_added": 0,
                                    "last_active": 0,
                                    "last_rc": float("inf"),
                                    "is_initial": True,
                                }
                            )

                        _cache_cols = []
                        if args.column_cache and os.path.isfile(args.column_cache):
                            try:
                                cache = np.load(args.column_cache, allow_pickle=True)
                                fp_shape = tuple(cache.get("shape", ()))
                                fp_k = int(cache.get("k", -1))
                                # Full fingerprint check: a stale pool generated under a
                                # different seed / solver / code version / ablation must NOT
                                # be reused, or it could yield a different (suboptimal or
                                # invalid) incumbent.  Only the dataset shape + k is not
                                # enough on its own.
                                _fp_ok = (
                                    fp_shape == Xn.shape
                                    and fp_k == args.k
                                    and int(cache.get("seed", -1)) == DETERMINISTIC_SEED
                                    and str(cache.get("solver", "")) == str(args.solver)
                                    and str(cache.get("ablation", ""))
                                    == str(args.ablation)
                                    and str(cache.get("version", "")) == CODE_VERSION
                                    and str(cache.get("code_hash", "")) == _CODE_HASH
                                    and int(cache.get("local_columns", -1))
                                    == int(getattr(args, "local_columns", 0))
                                    and int(cache.get("kmeans_clusters", -1))
                                    == int(getattr(args, "kmeans_clusters", 0))
                                )
                                if _fp_ok:
                                    cached_cols = cache.get("columns", [])
                                    log_msg(
                                        f"  [Column Cache] Loaded {len(cached_cols)} columns from {args.column_cache}",
                                        level=1,
                                    )
                                    existing_keys = {
                                        tuple(c["indices"]) for c in rmp_pool
                                    }
                                    for c in cached_cols:
                                        key = tuple(c["indices"])
                                        if key not in existing_keys:
                                            c = dict(c)
                                            c.setdefault("is_initial", False)
                                            c["is_initial"] = False
                                            rmp_pool.append(c)
                                            existing_keys.add(key)
                                    log_msg(
                                        f"  [CG] Pool after cache merge: {len(rmp_pool)} columns.",
                                        level=1,
                                    )
                                else:
                                    log_msg(
                                        f"  [Column Cache] Fingerprint mismatch (shape {fp_shape} vs {Xn.shape}, "
                                        f"k {fp_k} vs {args.k}, seed {cache.get('seed')} vs {DETERMINISTIC_SEED}, "
                                        f"solver {cache.get('solver')} vs {args.solver}, "
                                        f"code {cache.get('code_hash')} vs {_CODE_HASH}); ignoring cache.",
                                        level=2,
                                    )
                            except Exception as e:
                                log_msg(
                                    f"  [Column Cache] Failed to load: {e}", level=2
                                )

                        if (
                            args.max_ilp_columns
                            and len(rmp_pool) > args.max_ilp_columns
                        ):
                            cur_keys = {
                                tuple(c["indices"]) for c in current_best_clusters
                            }
                            rest = [
                                c
                                for c in rmp_pool
                                if tuple(c["indices"]) not in cur_keys
                            ]
                            rest.sort(key=lambda c: c["sse"])
                            keep_rest = rest[
                                : max(0, args.max_ilp_columns - len(cur_keys))
                            ]
                            rmp_pool = [
                                c for c in rmp_pool if tuple(c["indices"]) in cur_keys
                            ] + keep_rest
                            log_msg(
                                f"  [CG] Pool capped to {len(rmp_pool)} columns (--max_ilp_columns={args.max_ilp_columns}).",
                                level=1,
                            )

                        _cg_start = time.time()
                        _cg_deadline = None
                        if (
                            getattr(args, "cg_time_budget", 0)
                            and args.cg_time_budget > 0
                        ):
                            _cg_deadline = _cg_start + float(args.cg_time_budget)

                        rmp_archive = []

                        # Persistent warm-started RMP model for CPLEX / SciPy LP paths
                        _rmp_persistent = None
                        _rmp_persistent_scipy = None
                        if use_cplex_lp and HAS_CPLEX:
                            _rmp_persistent = _PersistentRMPCPLEX(n)
                            _rmp_persistent.add_columns(rmp_pool, range(len(rmp_pool)))
                        elif not use_cplex_lp:
                            _rmp_persistent_scipy = _PersistentRMPSciPy(n)
                            _rmp_persistent_scipy.add_columns(rmp_pool, 0)

                        for col in rmp_pool:
                            col.setdefault("iter_added", 0)
                            col.setdefault("last_active", -1)
                            col.setdefault("last_rc", float("inf"))
                            col.setdefault("is_initial", False)

                        for cg_it in range(1, args.cg_iters + 1):
                            _pool_iter += 1
                            _cg_iters_run += 1
                            if _cg_deadline is not None and time.time() >= _cg_deadline:
                                log_msg(
                                    f"  [CG] CG time budget ({args.cg_time_budget}s) reached at iter {cg_it}.",
                                    level=1,
                                )
                                break
                            if time.time() - t0 >= args.time_limit:
                                _time_limit_reached = True
                                log_msg(
                                    f"  [CG] Global time limit reached at iter {cg_it}.",
                                    level=1,
                                )
                                break

                            try:
                                if _rmp_persistent is not None:
                                    _rmp_persistent.add_columns(
                                        rmp_pool,
                                        range(len(_rmp_persistent.y), len(rmp_pool)),
                                    )
                                    rmp_obj, lambdas, primal = _rmp_persistent.solve()
                                elif _rmp_persistent_scipy is not None:
                                    _rmp_persistent_scipy.add_columns(
                                        rmp_pool, _rmp_persistent_scipy.col_count
                                    )
                                    rmp_obj, lambdas, primal = (
                                        _rmp_persistent_scipy.solve()
                                    )
                                else:
                                    rmp_obj, lambdas, primal = solve_rmp(
                                        rmp_pool, n, use_cplex_lp
                                    )
                                _rmp_objective = float(rmp_obj)
                            except Exception as e:
                                log_msg(f"  [CG] RMP solve failed: {e}", level=1)
                                break

                            active_keys = set()
                            for j, col in enumerate(rmp_pool):
                                rc = col["sse"] - sum(
                                    lambdas[idx] for idx in col["indices"]
                                )
                                col["last_rc"] = rc
                                if primal[j] > 1e-6:
                                    active_keys.add(tuple(col["indices"]))
                                    col["last_active"] = _pool_iter

                            if args.verbose >= 2:
                                active_count = len(active_keys)
                                log_msg(
                                    f"  [CG] Pool: {len(rmp_pool)} cols, {active_count} active in RMP",
                                    level=2,
                                )

                            new_cols, min_rc = solve_pricing_local_search(
                                Xn,
                                D_cpu,
                                lambdas,
                                args.k,
                                neighbor_limit=_pricing_nbr_table.shape[1],
                                nbr_table=_pricing_nbr_table,
                            )
                            log_msg(
                                f"  [CG] Iter {cg_it}: RMP Obj = {rmp_obj:.8f}, Generated {len(new_cols)} cols, Min RC = {min_rc:.8f}",
                                level=2,
                            )

                            if min_rc >= -1e-4 or len(new_cols) == 0:
                                break

                            existing_keys = {tuple(g["indices"]) for g in rmp_pool}
                            added = 0
                            for g in new_cols:
                                g_indices = tuple(g["indices"])
                                if len(g_indices) < args.k or len(g_indices) > kmax:
                                    # A pricing column is not a valid microaggregation
                                    # cluster (its size violates [k, kmax]). Decompose it
                                    # into valid sub-groups via 1D microaggregation (NPN)
                                    # so it can still contribute to the exact ILP without
                                    # breaking the size bounds.
                                    for sub in npn_partition_indices(
                                        Xn, D_cpu_sq, np.array(g_indices), args.k, kmax
                                    ):
                                        if sub not in existing_keys:
                                            existing_keys.add(sub)
                                            rmp_pool.append(
                                                {
                                                    "indices": list(sub),
                                                    "sse": cluster_sse(Xn, sub),
                                                    "iter_added": _pool_iter,
                                                    "last_active": -1,
                                                    "last_rc": float("inf"),
                                                    "is_initial": False,
                                                }
                                            )
                                            added += 1
                                elif g_indices not in existing_keys:
                                    existing_keys.add(g_indices)
                                    g["iter_added"] = _pool_iter
                                    g["last_active"] = -1
                                    g["last_rc"] = float("inf")
                                    g["is_initial"] = False
                                    rmp_pool.append(g)
                                    added += 1

                            pool_max = getattr(args, "pool_max", 8000)
                            if len(rmp_pool) > pool_max:
                                prune_age = getattr(args, "pool_prune_age", 5)
                                initial_keys = {
                                    tuple(c["indices"])
                                    for c in rmp_pool
                                    if c.get("is_initial", False)
                                }
                                incumbent_keys = {
                                    tuple(c) for c in current_best_clusters
                                }
                                protected_keys = (
                                    initial_keys | active_keys | incumbent_keys
                                )

                                keep = []
                                for col in rmp_pool:
                                    key = tuple(col["indices"])
                                    if key in protected_keys:
                                        keep.append(col)
                                        continue
                                    inactive_iters = _pool_iter - col.get(
                                        "last_active", -1
                                    )
                                    if (
                                        inactive_iters >= prune_age
                                        and col.get("last_rc", float("inf")) > 1e-3
                                    ):
                                        rmp_archive.append(col)
                                    else:
                                        keep.append(col)

                                if len(keep) < len(rmp_pool):
                                    pruned = len(rmp_pool) - len(keep)
                                    rmp_pool = keep
                                    log_msg(
                                        f"  [CG] Pruned {pruned} cols to archive (pool: {len(rmp_pool)}).",
                                        level=2,
                                    )
                                    if _rmp_persistent is not None:
                                        _rmp_persistent = _PersistentRMPCPLEX(n)
                                        _rmp_persistent.add_columns(
                                            rmp_pool, range(len(rmp_pool))
                                        )
                                    if _rmp_persistent_scipy is not None:
                                        _rmp_persistent_scipy = _PersistentRMPSciPy(n)
                                        _rmp_persistent_scipy.add_columns(rmp_pool, 0)

                            if added == 0:
                                break
                            # Total # of columns added to the CG pool this run
                            # (for the "number of columns generated" journal field).
                            _columns_generated += added

                        if args.lower_bound:
                            try:
                                if use_cplex_ilp and HAS_CPLEX:
                                    log_msg(
                                        "  [CG] Running final exact pricing with CPLEX to compute strict Lagrangian LB...",
                                        level=1,
                                    )
                                    min_rc_exact, _g, _ns = solve_pricing_cplex(
                                        Xn, lambdas, args.k, time_limit=10
                                    )
                                    _exact_pricing_used = True
                                    _num_pricing_exact += int(_ns)
                                    _sizes_explored = list(range(args.k, 2 * args.k))
                                    cg_lagrangian_lb = max(
                                        cg_lagrangian_lb,
                                        rmp_obj
                                        + (n / args.k if min_rc_exact < 0 else 0)
                                        * min_rc_exact,
                                    )
                                else:
                                    lambdas_sorted = np.sort(lambdas)
                                    min_rc_lb = float("inf")
                                    for eta in range(args.k, 2 * args.k):
                                        max_sum_lambda = np.sum(lambdas_sorted[-eta:])
                                        min_rc_lb = min(min_rc_lb, -max_sum_lambda)
                                    cg_lagrangian_lb = max(
                                        cg_lagrangian_lb,
                                        rmp_obj
                                        + (n / args.k if min_rc_lb < 0 else 0)
                                        * min_rc_lb,
                                    )

                                log_msg(
                                    f"  [CG Lower Bound] LP Relaxation Obj: {rmp_obj:.8f}, Lagrangian LB: {cg_lagrangian_lb:.8f} (IL LB: {cg_lagrangian_lb / base_sst * 100.0:.8f}%)",
                                    level=1,
                                )
                            except Exception as e:
                                log_msg(
                                    f"  [CG Lower Bound] Failed to compute Lagrangian LB: {e}",
                                    level=1,
                                )

                        log_msg(
                            f"  Generated pool of {len(rmp_pool)} columns.", level=1
                        )
                        log_msg(
                            f"  [Step E] Solving exact ILP over {len(rmp_pool)} columns (solver="
                            f"{'CPLEX' if use_cplex_ilp and HAS_CPLEX else 'free/skipped'}, "
                            f"incumbent SSE={best_sse:.8f})...",
                            level=1,
                        )

                        if rmp_archive and lambdas is not None:
                            _cur_pool_keys = {tuple(c["indices"]) for c in rmp_pool}
                            readmitted = []
                            for col in rmp_archive:
                                key_a = tuple(col["indices"])
                                if key_a in _cur_pool_keys:
                                    continue
                                rc = col["sse"] - sum(
                                    lambdas[idx] for idx in col["indices"]
                                )
                                if rc < -1e-6:
                                    col["last_active"] = _pool_iter
                                    col["last_rc"] = rc
                                    rmp_pool.append(col)
                                    _cur_pool_keys.add(key_a)
                                    readmitted.append(col)
                            if readmitted:
                                log_msg(
                                    f"  [CG] Re-admitted {len(readmitted)} columns from archive (rc < 0).",
                                    level=1,
                                )

                        # Exact LP reduced-cost variable fixing over rmp_pool:
                        # Re-solve RMP after all additions/re-admissions so duals are
                        # dual-feasible for every column in rmp_pool, then provably fix
                        # to zero any non-incumbent column with rc >= UB - z_pool_LP.
                        if _rmp_persistent is not None and len(rmp_pool) > 0:
                            try:
                                if _rmp_persistent.col_count < len(rmp_pool):
                                    _rmp_persistent.add_columns(
                                        rmp_pool,
                                        range(_rmp_persistent.col_count, len(rmp_pool)),
                                    )
                                _rc_rmp_obj, _rc_lambdas, _ = _rmp_persistent.solve()
                                _rmp_objective = float(_rc_rmp_obj)
                                _gap_ub = best_sse - _rc_rmp_obj
                                if _gap_ub > 1e-6:
                                    _cur_keys_rc = {
                                        tuple(c) for c in current_best_clusters
                                    }
                                    _rc_vals = [
                                        col["sse"]
                                        - sum(_rc_lambdas[idx] for idx in col["indices"])
                                        for col in rmp_pool
                                    ]
                                    if min(_rc_vals) >= -1e-5:
                                        _kept_rc = [
                                            col
                                            for col, rcv in zip(rmp_pool, _rc_vals)
                                            if (tuple(col["indices"]) in _cur_keys_rc)
                                            or (rcv < _gap_ub - 1e-5)
                                        ]
                                        log_msg(
                                            f"  [CG] Exact RC fixing: {len(rmp_pool)} -> {len(_kept_rc)} cols (gap_ub={_gap_ub:.4f})",
                                            level=1,
                                        )
                                        rmp_pool = _kept_rc
                            except Exception as _e:
                                log_msg(f"  [CG] RC fixing skipped: {_e}", level=2)

                        # Enforce microaggregation size feasibility in the exact ILP: keep
                        # only columns whose cluster size lies in [k, kmax] (the incumbent
                        # partition columns are always valid). This makes the "exact" ILP
                        # return a genuinely k-anonymous partition rather than one that may
                        # contain over/under-sized clusters from KMeans/pricing columns.
                        _valid = [
                            col
                            for col in rmp_pool
                            if args.k <= len(col["indices"]) <= kmax
                        ]
                        if len(_valid) < len(rmp_pool):
                            log_msg(
                                f"  [CG] Dropped {len(rmp_pool) - len(_valid)} size-infeasible "
                                f"columns before ILP ({len(_valid)} kept).",
                                level=2,
                            )
                        rmp_pool = _valid

                        # Persist surviving valid columns across rounds (bounded deterministically)
                        for _col in _valid:
                            _ckey = tuple(sorted(int(x) for x in _col["indices"]))
                            if _ckey not in _persistent_pool:
                                _persistent_pool[_ckey] = float(_col["sse"])

                        # F.15: time the exact ILP solve separately from overall Step E (CG+ILP).
                        _t_ilp_solve = time.time()
                        # M2: clamp the CPLEX ILP budget to the remaining global
                        # wall-clock time so the solver can never overrun the
                        # per-run time limit. 0 (default) = use all remaining time.
                        _elapsed_for_ilp = time.time() - t0
                        _remaining_for_ilp = max(1.0, args.time_limit - _elapsed_for_ilp)
                        if args.ilp_time_limit and args.ilp_time_limit > 0:
                            _ilp_budget = min(float(args.ilp_time_limit), _remaining_for_ilp)
                        else:
                            _ilp_budget = _remaining_for_ilp
                        ilp_sse, selected_clusters, _ilp_status, _ilp_mip_gap = (
                            solve_ilp(
                                rmp_pool,
                                n,
                                upper_bound_sse=best_sse,
                                use_cplex=use_cplex_ilp,
                                current_labels=best_labels.cpu().numpy(),
                                ilp_time_limit=_ilp_budget,
                            )
                        )
                        if _ilp_mip_gap is not None:
                            _mip_gap = float(_ilp_mip_gap)
                        # Prefer a "real" solve status over 'skipped'/'not_invoked':
                        # once CPLEX/free actually solved, keep that status even if a
                        # later round was skipped (e.g. pool too large for the free backend).
                        if _ilp_status and _ilp_status != "not_invoked":
                            if (
                                _ilp_status != "skipped"
                                or _solver_status == "not_invoked"
                            ):
                                _solver_status = _ilp_status
                        _ilp_solve_time += time.time() - _t_ilp_solve
                        _pool_size = len(_valid)
                        if ilp_sse is None:
                            log_msg(
                                f"  [Step E] ILP returned no solution (status={_ilp_status}; infeasible/timeout/solver unavailable). "
                                f"Keeping incumbent SSE={best_sse:.8f}.",
                                level=1,
                            )
                        elif ilp_sse < best_sse - 1e-5:
                            labels_np = np.full(n, -1, dtype=int)
                            for cid, cluster in enumerate(selected_clusters):
                                for r in cluster:
                                    labels_np[r] = cid
                            # CPU confirmation of the ILP incumbent (see header note): re-check
                            # the selected partition's exact SSE on the CPU before
                            # promoting it, so the published SSE is exact.
                            _ilp_cpu = partition_sse_from_labels(Xn, labels_np)
                            if _ilp_cpu < best_sse - 1e-5:
                                best_sse = _ilp_cpu
                                best_labels = torch.tensor(
                                    labels_np, dtype=torch.long, device=device
                                )
                                verify_and_save(
                                    labels_np,
                                    "ILP" if not use_cplex_ilp else "CPLEX ILP",
                                    round_idx,
                                    write=False,
                                )
                                heur_counts["ilp"] += 1
                                _stage_delta["ilp"] += _sse_before_ilp - best_sse
                                log_msg(
                                    f"  -> ILP improved SSE to {best_sse:.8f} (IL = {best_sse / base_sst * 100.0:.8f}%) "
                                    f"using {len(selected_clusters)} clusters",
                                    level=1,
                                )
                                last_ilp_sse = best_sse
                                torch.cuda.empty_cache()
                                _w_state = None
                                if args.continue_on_improvement:
                                    _stage_time["ilp"] += time.time() - _t_ilp
                                    continue
                        else:
                            if _ilp_status == "optimal":
                                _ilp_optimal_over_pool = True
                                log_msg(
                                    f"  [Step E] ILP optimal SSE={ilp_sse:.8f} >= incumbent {best_sse:.8f} "
                                    f"(d={ilp_sse - best_sse:+.6f}); no improvement. Incumbent is optimal over the pool.",
                                    level=1,
                                )
                            else:
                                log_msg(
                                    f"  [Step E] ILP non-optimal status={_ilp_status}, SSE={ilp_sse:.8f} >= incumbent {best_sse:.8f}; "
                                    f"not certifying pool optimality.",
                                    level=1,
                                )
                            last_ilp_sse = best_sse

                        torch.cuda.empty_cache()
                    else:
                        log_msg(
                            f"[Step E] Skipped: partition unchanged since last ILP "
                            f"({best_sse:.8f}); no new columns to explore.",
                            level=1,
                        )

                # Record Step E wall time (covers no_cg, the skipped case, and the
                # "ran but didn't improve" fall-through).  The improving case
                # already recorded its time before `continue`.
                _stage_time["ilp"] += time.time() - _t_ilp

                # ----------------------------------------------------
                # Step F: Dynamic Programming Refinement
                # ----------------------------------------------------
                if _w_state is not None:
                    # Snapshot cycle graph state before Step F
                    _w_state = (
                        W,
                        W_rec,
                        groups,
                        mu_t,
                        n_t,
                        dist_b_to_own_mu,
                        int(best_labels.max().item() + 1),
                        best_labels.clone(),
                    )
                log_msg("[Step F] Running Hansen-Mukherjee DP Refinement...", level=1)
                _t_dp = time.time()
                _sse_before_dp = best_sse
                labels_np = best_labels.cpu().numpy()
                refined = ordered_dp_refine(
                    Xn,
                    labels_np,
                    args.k,
                    Xn_sq_norms=X_sq_norms.cpu().numpy(),
                    rng_seed=DETERMINISTIC_SEED,
                    dp_max_starts=args.dp_max_starts,
                )
                new_N = refined.max() + 1
                labels_t = torch.tensor(refined, dtype=torch.long, device=device)

                # CPU confirmation of the Step F candidate (see header note).
                _cand_np = labels_t.cpu().numpy()
                _cand_cpu = partition_sse_from_labels(Xn, _cand_np)
                try:
                    _cand_gpu = sse_on_gpu(X, labels_t, int(labels_t.max().item()) + 1)
                    _max_cpu_gpu_diff = max(_max_cpu_gpu_diff, abs(_cand_cpu - _cand_gpu))
                except Exception:
                    pass
                if _cand_cpu < best_sse - 1e-5:
                    best_sse = _cand_cpu
                    best_labels = torch.tensor(
                        _cand_np, dtype=torch.long, device=device
                    )
                    verify_and_save(
                        best_labels, "DP Refinement", round_idx, write=False
                    )
                    heur_counts["dp"] += 1
                    _stage_time["dp"] += time.time() - _t_dp
                    _stage_delta["dp"] += _sse_before_dp - best_sse
                    log_msg(
                        f"  -> DP Refinement improved SSE to {best_sse:.8f} (IL = {best_sse / base_sst * 100.0:.8f}%)",
                        level=1,
                    )
                    if args.continue_on_improvement:
                        continue
                else:
                    _stage_time["dp"] += time.time() - _t_dp

                if best_sse < _pass_start_sse - 1e-9:
                    pass
                else:
                    break

            # ----------------------------------------------------

            # ----------------------------------------------------

            if args.verify_sse:
                cpu_sse_round = partition_sse_from_labels(Xn, best_labels.cpu().numpy())
                log_msg(
                    f"  [Verify] CPU SSE for Round {round_idx}: {cpu_sse_round:.8f} (IL = {cpu_sse_round / base_sst * 100.0:.8f}%, GPU diff: {abs(best_sse - cpu_sse_round):.6e})",
                    level=1,
                )

                # Strict GPU/CPU SSE consistency check (off by default; enabled via --verify_sse).
                _ng = int(best_labels.max().item() + 1)
                _gpu_sse = sse_on_gpu(X, best_labels, _ng)
                _diff = abs(_gpu_sse - cpu_sse_round)
                if _diff > 1e-2:
                    log_msg(
                        f"  [Verify-SSE] WARNING round {round_idx}: GPU/CPU SSE mismatch "
                        f"GPU={_gpu_sse:.8f} CPU={cpu_sse_round:.8f} diff={_diff:.6e}",
                        level=0,
                    )
                else:
                    log_msg(
                        f"  [Verify-SSE] round {round_idx} OK (GPU/CPU diff={_diff:.6e})",
                        level=2,
                    )
            else:
                # Skip the redundant full-partition CPU recomputation by default;
                # best_sse is already CPU-exact (each accepted move sets it from a
                # CPU-computed SSE via the per-step Hybrid GPU/CPU acceptance gate).
                cpu_sse_round = best_sse

            # Record convergence trace
            convergence_trace.append(
                {
                    "round": round_idx,
                    "elapsed": float(time.time() - t0),
                    "sse": float(cpu_sse_round),
                    "il": float(cpu_sse_round / base_sst * 100.0),
                    "phase": "round_end",
                }
            )

            # ── Best-so-far checkpoint ────────────────────────────────────────
            # Persist the current best partition every round so that, if the run is
            # killed (e.g. wall-clock timeout from the driver) or interrupted, the
            # JSON output still contains the best SSE found so far rather than nothing.
            try:
                _elapsed_bsf = time.time() - t0
                _n_clusters_bsf = (
                    int(best_labels.max().item() + 1) if best_labels.numel() > 0 else 0
                )
                # E.13: optimality certificate.  gap = (best - LB)/best, the relative
                # distance to the proven lower bound.  `proven_optimal` is True when
                # that gap is ~0 (LB == best SSE), OR when the exact ILP returned no
                # improvement over the incumbent across the full column pool (`_ilp_optimal_over_pool`)
                # and the LB is tight enough to certify optimality within tolerance.
                _gap = None
                if lower_bound_sse is not None and best_sse > 1e-12:
                    _gap = (best_sse - lower_bound_sse) / best_sse * 100.0
                _proven = (_gap is not None and _gap <= 1e-4) or (
                    _ilp_optimal_over_pool and _gap is not None and _gap <= 1e-2
                )
                _bsf = {
                    "ablation": args.ablation,
                    "dataset": os.path.basename(args.csv),
                    "n": int(n),
                    "d": int(d),
                    "k": args.k,
                    "kmax": int(kmax),
                    "seed": DETERMINISTIC_SEED,
                    "initial_sse": float(initial_sse),
                    "initial_il": float(initial_sse / base_sst * 100.0),
                    "sse": float(best_sse),
                    "il": float(best_sse / base_sst * 100.0),
                    "lower_bound_sse": float(lower_bound_sse)
                    if lower_bound_sse is not None
                    else None,
                    "lower_bound_il": float(lower_bound_il)
                    if lower_bound_il is not None
                    else None,
                    "optimality_gap_pct": (float(_gap) if _gap is not None else None),
                    "proven_optimal": bool(_proven),
                    "init_il": float(init_il),
                    "n_clusters": int(_n_clusters_bsf),
                    "time": float(_elapsed_bsf),
                    "converged": False,
                    "partial": True,
                    "heur_counts": dict(heur_counts),
                    "cg_iters": int(_cg_iters_run),
                    "ilp_solve_time": float(_ilp_solve_time),
                    "pool_size": int(_pool_size),
                    "ilp_optimal_over_pool": bool(_ilp_optimal_over_pool),
                    "stage_time": {k: float(v) for k, v in _stage_time.items()},
                    "stage_delta": {k: float(v) for k, v in _stage_delta.items()},
                    "convergence_trace": convergence_trace,
                    "hardware": hw_info,
                    "labels": [int(x) for x in best_labels.cpu().numpy().tolist()],
                    # ── Journal solver-diagnostic fields ──
                    "solver_status": str(_solver_status),
                    "time_limit_reached": bool(_time_limit_reached),
                    "exact_pricing_used": bool(_exact_pricing_used),
                    "num_pricing_exact": int(_num_pricing_exact),
                    "sizes_explored": list(_sizes_explored)
                    if _sizes_explored is not None
                    else None,
                    "reduced_cost_tolerance": float(_reduced_cost_tol),
                    "mip_gap": (float(_mip_gap) if _mip_gap is not None else None),
                    "rmp_objective": (
                        float(_rmp_objective) if _rmp_objective is not None else None
                    ),
                    "columns_generated": int(_columns_generated),
                    "final_bound_type": str(_final_bound_type),
                    "bound_source": str(_bound_source),
                    "rel_improvement_pct": float(
                        (initial_sse - best_sse) / initial_sse * 100.0
                    )
                    if initial_sse > 1e-12
                    else None,
                    "accepted_moves": int(sum(heur_counts.values())),
                    "ilp_improved_incumbent": bool(heur_counts["ilp"] > 0),
                }
                # D.11: persist the resume .npy exactly once, at round-end.
                verify_and_save(best_labels, "RoundEnd", round_idx, write=True)
                _emit_result_file(_bsf, args)
            except Exception as _e:
                log_msg(f"  [BestSoFar] checkpoint failed: {_e}", level=2)

            # Check overall round improvement
            if round_start_sse - best_sse < 1e-5:
                if args.enable_ils and (time.time() - t0 < args.time_limit - 30.0):
                    log_msg(
                        f"\n[ILS Perturbation] Round {round_idx} converged, but {args.time_limit - (time.time() - t0):.1f}s budget remains. Applying perturbation & kick...",
                        level=1,
                    )

                    labels_np = best_labels.cpu().numpy()
                    kick_labels, kick_sse = phase_A_flow_reassignment(
                        Xn,
                        labels_np,
                        args.k,
                        kmax,
                        max_iters=args.flow_max_iters,
                        sparsify_top_m=args.flow_top_m,
                        device="cuda" if torch.cuda.is_available() else "cpu",
                        use_cplex=use_cplex_lp,
                    )
                    kick_cpu_sse = partition_sse_from_labels(Xn, kick_labels)
                    if kick_cpu_sse < best_sse - 1e-5:
                        best_sse = kick_cpu_sse
                        best_labels = torch.tensor(
                            kick_labels, dtype=torch.long, device=device
                        )
                        log_msg(
                            f"  -> ILS Kick improved SSE to {best_sse:.8f} (IL = {best_sse / base_sst * 100.0:.8f}%)",
                            level=1,
                        )
                    else:
                        best_labels = torch.tensor(
                            kick_labels, dtype=torch.long, device=device
                        )
                        log_msg(
                            f"  -> Applied ILS perturbation (new starting SSE: {kick_cpu_sse:.8f}). Restarting search...",
                            level=1,
                        )
                    _w_state = None
                    last_ilp_sse = float("inf")
                    continue
                else:
                    log_msg(
                        f"\nOptimization converged at Round {round_idx}. No further improvements achieved.",
                        level=0,
                    )
                    optimization_converged = True
                    break

    except KeyboardInterrupt:
        log_msg(
            "\n[Interrupt] Caught KeyboardInterrupt (Ctrl+C). Stopping optimization early...",
            level=0,
        )

    # Save final log
    t_total = time.time() - t0
    final_cpu_sse = partition_sse_from_labels(Xn, best_labels.cpu().numpy())
    final_labels_np = best_labels.cpu().numpy()
    n_clusters = int(final_labels_np.max() + 1) if final_labels_np.size > 0 else 0

    # Always-recorded final convergence-trace point (elapsed == total time taken).
    convergence_trace.append(
        {
            "round": -1,
            "elapsed": float(t_total),
            "sse": float(final_cpu_sse),
            "il": float(final_cpu_sse / base_sst * 100.0),
            "phase": "final",
        }
    )

    log_msg("\n" + "=" * 80, level=0)
    log_msg("FINAL OPTIMIZATION SUMMARY", level=0)
    log_msg("=" * 80, level=0)
    log_msg(f"Dataset File   = {args.csv}", level=0)
    log_msg(f"k              = {args.k}", level=0)
    log_msg(f"Initial SSE    = {initial_sse:.8f}", level=0)
    log_msg(f"Initial IL     = {initial_sse / base_sst * 100.0:.8f}%", level=0)
    log_msg(f"Optimal SSE    = {best_sse:.8f}", level=0)
    log_msg(f"Optimal IL     = {best_sse / base_sst * 100.0:.8f}%", level=0)
    log_msg(f"CPU Verified   = {final_cpu_sse:.8f}", level=0)
    log_msg(f"CPU Verified IL= {final_cpu_sse / base_sst * 100.0:.8f}%", level=0)
    log_msg(f"Total Time     = {t_total:.2f}s", level=0)
    log_msg("-" * 80, level=0)
    _hc_total = sum(heur_counts.values())
    log_msg(
        f"Heuristic improvements (times each component improved incumbent):", level=0
    )
    for _hc_name, _hc_val in heur_counts.items():
        log_msg(f"  {_hc_name:>10s}: {_hc_val}", level=0)
    log_msg(f"  {'TOTAL':>10s}: {_hc_total}", level=0)
    log_msg("=" * 80, level=0)

    # ── Final lower bound ────────────────────────────────────────────────
    # Prefer a value passed in from the dedicated lb46.py tool (tighter, computed
    # once per (dataset, k)). Fall back to internal computation only when --lower_bound
    # is explicitly set and no external value was supplied.
    # Standalone provably valid analytic bounds (always computed, <0.05s)
    analytic_knn_sse = float(compute_knn_lb(Xn, args.k))
    analytic_idlb_sse = float(compute_idlb(Xn, args.k))
    analytic_best_sse = max(analytic_knn_sse, analytic_idlb_sse)
    analytic_best_il = (analytic_best_sse / base_sst) * 100.0

    raw_lower_bound_sse = None
    raw_lower_bound_il = None
    lb_valid = True
    lb_violation_sse = 0.0

    if args.lower_bound_value is not None:
        raw_lower_bound_il = float(args.lower_bound_value)
        if args.lower_bound_sse is not None:
            raw_lower_bound_sse = float(args.lower_bound_sse)
        else:
            raw_lower_bound_sse = raw_lower_bound_il / 100.0 * base_sst
        # Audit: NEVER silently clamp LB > UB into a false optimality certificate!
        if raw_lower_bound_sse > final_cpu_sse + 1e-6:
            lb_valid = False
            lb_violation_sse = float(raw_lower_bound_sse - final_cpu_sse)
            lower_bound_sse = None
            lower_bound_il = None
            log_msg(
                f"[ERROR] Invalid external lower bound (SSE={raw_lower_bound_sse:.8f}, "
                f"IL={raw_lower_bound_il:.8f}%) exceeds feasible primal UB "
                f"(SSE={final_cpu_sse:.8f}) by {lb_violation_sse:.8f}; "
                f"quarantining bound and refusing optimality certification.",
                level=0,
            )
        else:
            lower_bound_sse = min(raw_lower_bound_sse, final_cpu_sse)
            lower_bound_il = (lower_bound_sse / base_sst) * 100.0
            log_msg(
                f"Final Lower Bound (passed via --lower_bound_value): "
                f"IL = {lower_bound_il:.8f}%, SSE = {lower_bound_sse:.8f}",
                level=0,
            )
    elif args.lower_bound:
        raw_lower_bound_sse = max(knn_lb, idlb, cg_lagrangian_lb)
        raw_lower_bound_il = (raw_lower_bound_sse / base_sst) * 100.0
        if raw_lower_bound_sse > final_cpu_sse + 1e-6:
            lb_valid = False
            lb_violation_sse = float(raw_lower_bound_sse - final_cpu_sse)
            lower_bound_sse = None
            lower_bound_il = None
            log_msg(
                f"[ERROR] Invalid internal lower bound (SSE={raw_lower_bound_sse:.8f}) "
                f"exceeds feasible primal UB (SSE={final_cpu_sse:.8f}); quarantining.",
                level=0,
            )
        else:
            lower_bound_sse = min(raw_lower_bound_sse, final_cpu_sse)
            lower_bound_il = (lower_bound_sse / base_sst) * 100.0
            log_msg(
                f"Final Lower Bound (internal): SSE = {lower_bound_sse:.8f} (IL = {lower_bound_il:.8f}%)",
                level=0,
            )
    else:
        lower_bound_sse = None
        lower_bound_il = None

    # Config fingerprint: everything that must match for a cached result to be
    # safely reusable.  The experiment driver compares this against its own to
    # decide whether a stored JSON is still valid (see the cache-reuse note in
    # run_experiment46.py).  Storing it here also makes every output self-documenting.
    _config_fp = {
        "version": CODE_VERSION,
        "code_hash": _CODE_HASH,
        "seed": DETERMINISTIC_SEED,
        "solver": args.solver,
        "time_limit": args.time_limit,
        "ablation": args.ablation,
        "k": args.k,
        "kmax": int(kmax),
        "local_columns": int(getattr(args, "local_columns", 0)),
        "kmeans_clusters": int(getattr(args, "kmeans_clusters", 0)),
        "machine": platform.node(),
    }

    # ── Save column cache (warm start for next run) ──────────────────────────────
    if args.column_cache:
        try:
            # Fingerprint the cache on EVERYTHING that affects which columns are
            # generated, so a stale pool is never silently reused: dataset shape, k,
            # the random seed (KMeans / local sampling / RNG), the solver backend
            # (exact vs heuristic pricing), the code version/hash, the ablation, and
            # the column-sampling knobs.  Changing any of these forces regeneration.
            fp = {
                "shape": Xn.shape,
                "k": args.k,
                "seed": DETERMINISTIC_SEED,
                "solver": args.solver,
                "ablation": args.ablation,
                "version": CODE_VERSION,
                "code_hash": _CODE_HASH,
                "local_columns": getattr(args, "local_columns", 0),
                "kmeans_clusters": getattr(args, "kmeans_clusters", 0),
                "columns": rmp_pool,  # current pool only; archive cols are excluded
            }
            np.savez_compressed(args.column_cache, **fp)
            log_msg(
                f"  [Column Cache] Saved {len(rmp_pool)} columns to {args.column_cache}",
                level=1,
            )
        except Exception as e:
            log_msg(f"  [Column Cache] Failed to save: {e}", level=2)

    # ── Build publication result dict & emit JSON/CSV ─────────────────────────
    # E.13: optimality certificate (relative gap to proven valid LB; proven_optimal flag).
    _final_gap = None
    if lb_valid and lower_bound_sse is not None and final_cpu_sse > 1e-12:
        _final_gap = (final_cpu_sse - lower_bound_sse) / final_cpu_sse * 100.0
    _final_proven = bool(
        lb_valid
        and _final_gap is not None
        and (
            _final_gap <= 1e-4
            or (_ilp_optimal_over_pool and _final_gap <= 1e-2)
        )
    )
    result_dict = {
        "ablation": args.ablation,
        "dataset": os.path.basename(args.csv),
        "n": int(n),
        "d": int(d),
        "k": args.k,
        "kmax": int(kmax),
        "seed": DETERMINISTIC_SEED,
        "initial_sse": float(initial_sse),
        "initial_il": float(initial_sse / base_sst * 100.0),
        "sse": float(final_cpu_sse),
        "il": float(final_cpu_sse / base_sst * 100.0),
        "lower_bound_sse": float(lower_bound_sse)
        if lower_bound_sse is not None
        else None,
        "lower_bound_il": float(lower_bound_il) if lower_bound_il is not None else None,
        "raw_lower_bound_sse": float(raw_lower_bound_sse)
        if raw_lower_bound_sse is not None
        else None,
        "raw_lower_bound_il": float(raw_lower_bound_il)
        if raw_lower_bound_il is not None
        else None,
        "lb_valid": bool(lb_valid),
        "lb_violation_sse": float(lb_violation_sse),
        "analytic_knn_lb_sse": float(analytic_knn_sse),
        "analytic_knn_lb_il": float(analytic_knn_sse / base_sst * 100.0),
        "analytic_idlb_sse": float(analytic_idlb_sse),
        "analytic_idlb_il": float(analytic_idlb_sse / base_sst * 100.0),
        "analytic_best_lb_sse": float(analytic_best_sse),
        "analytic_best_lb_il": float(analytic_best_il),
        "optimality_gap_pct": (float(_final_gap) if _final_gap is not None else None),
        "proven_optimal": bool(_final_proven),
        "init_il": init_il,
        "n_clusters": int(n_clusters),
        "time": float(t_total),
        "converged": bool(optimization_converged),
        "partial": False,
        "heur_counts": dict(heur_counts),
        "cycle_stats": {
            "candidates_by_L": {
                str(k_l): int(v) for k_l, v in sorted(_cycle_stats["candidates_by_L"].items())
            },
            "valid_by_L": {
                str(k_l): int(v) for k_l, v in sorted(_cycle_stats["valid_by_L"].items())
            },
            "applied_by_L": {
                str(k_l): int(v) for k_l, v in sorted(_cycle_stats["applied_by_L"].items())
            },
            "applied_delta_by_L": {
                str(k_l): float(v)
                for k_l, v in sorted(_cycle_stats["applied_delta_by_L"].items())
            },
            "revisit_4_evaluated": int(_cycle_stats["revisit_4_evaluated"]),
            "revisit_4_rejected_by_corr": int(_cycle_stats["revisit_4_rejected_by_corr"]),
            "revisit_4_accepted_to_mwis": int(_cycle_stats["revisit_4_accepted_to_mwis"]),
            "revisit_4_applied": int(_cycle_stats["revisit_4_applied"]),
            "revisit_4_applied_delta": float(_cycle_stats["revisit_4_applied_delta"]),
        },
        "max_cpu_gpu_diff": float(_max_cpu_gpu_diff),
        "cg_iters": int(_cg_iters_run),
        "ilp_solve_time": float(_ilp_solve_time),
        "pool_size": int(_pool_size),
        "ilp_optimal_over_pool": bool(_ilp_optimal_over_pool),
        "stage_time": {k: float(v) for k, v in _stage_time.items()},
        "stage_delta": {k: float(v) for k, v in _stage_delta.items()},
        "convergence_trace": convergence_trace,
        "hardware": hw_info,
        "labels": [int(x) for x in final_labels_np.tolist()],
        # ── Journal solver-diagnostic fields ──
        "solver_status": str(_solver_status),
        "time_limit_reached": bool(_time_limit_reached),
        "exact_pricing_used": bool(_exact_pricing_used),
        "num_pricing_exact": int(_num_pricing_exact),
        "sizes_explored": list(_sizes_explored)
        if _sizes_explored is not None
        else None,
        "reduced_cost_tolerance": float(_reduced_cost_tol),
        "mip_gap": (float(_mip_gap) if _mip_gap is not None else None),
        "rmp_objective": (
            float(_rmp_objective) if _rmp_objective is not None else None
        ),
        "columns_generated": int(_columns_generated),
        "final_bound_type": str(_final_bound_type),
        "bound_source": str(_bound_source),
        "rel_improvement_pct": float(
            (initial_sse - final_cpu_sse) / initial_sse * 100.0
        )
        if initial_sse > 1e-12
        else None,
        "accepted_moves": int(sum(heur_counts.values())),
        "ilp_improved_incumbent": bool(heur_counts["ilp"] > 0),
        "config_fingerprint": _config_fp,
    }
    _emit_results(result_dict, args)


if __name__ == "__main__":
    main()
