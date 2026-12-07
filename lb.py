"""
================================================================================
lb.py — PRECOMPUTED LOWER-BOUND TOOL for optimal (run ONCE per dataset/k)
================================================================================
Role in the pipeline
--------------------------------------------------------------------------------
The exact optimum of microaggregation is unknown a priori, so a publication needs
a *lower bound* (LB) on the achievable SSE to report an OPTIMALITY GAP:

        gap% = (SSE_found - LB) / SSE_found * 100%.

Computing the bound is expensive, so it is done ONCE per (dataset, k) here and
cached by the driver (run_experiment.py) to
        output/lower_bounds/lb_<dataset>_k<k>.json
which optimal then reads via --lower_bound_value (skipping internal LB work).
This is the single most important "precompute once, reuse everywhere" lever in the
whole project: the bound is independent of which ablation / random seed you run.

What lb computes
--------------------------------------------------------------------------------
* k-NN LB (Aloise et al. 2014) and IDLB (intra-cluster distance LB).
* A Column-Generation Lagrangian bound: solve the set-partitioning RMP (LP) and
  price with CPLEX for the strict minimum reduced cost, giving
        LB >= RMP_obj + (n/k) * min_RC.
  (This is the tightest bound in the toolbox and the reason lb exists separately.)

Outputs one JSON line on stdout; the driver persists it.  All SSE/IL printed at
8 decimals so the gap is reported at full float precision in the paper.
================================================================================
"""
import json
import os
import numpy as np
import pandas as pd
import argparse
import sys
try:
    from numba import njit
except ImportError:
    def njit(fn=None, **kwargs):
        return fn if fn is not None else (lambda f: f)
import time
from scipy.optimize import linprog

# Try to import CPLEX and docplex
HAS_CPLEX = False
try:
    import cplex
    from docplex.mp.model import Model as DocplexModel
    HAS_CPLEX = True
except ImportError:
    pass

def load_dataset(file_path):
    """
    Step 1: Load the dataset.
    Detects if the CSV file has a header and returns a pandas DataFrame.
    """
    try:
        with open(file_path, 'r') as f:
            first_line = f.readline().strip()
    except Exception as e:
        print(f"Error reading file '{file_path}': {e}", file=sys.stderr)
        sys.exit(1)
        
    if not first_line:
        print(f"Error: File '{file_path}' is empty.", file=sys.stderr)
        sys.exit(1)
        
    # Detect separator
    sep = ','
    if ';' in first_line:
        sep = ';'
    elif '\t' in first_line:
        sep = '\t'
        
    parts = [p.strip() for p in first_line.split(sep)]
    
    # Simple header detection heuristic
    is_header = False
    for p in parts:
        if not p:
            continue
        try:
            float(p)
        except ValueError:
            is_header = True
            break
            
    try:
        if is_header:
            df = pd.read_csv(file_path, sep=sep)
        else:
            df = pd.read_csv(file_path, sep=sep, header=None)
    except Exception as e:
        print(f"Error parsing CSV file '{file_path}': {e}", file=sys.stderr)
        sys.exit(1)
        
    return df

def select_and_clean_attributes(df, attributes_arg=None):
    """
    Step 1 (continued): Keep only the selected numerical attributes
    and handle missing values.
    """
    if not attributes_arg:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            numeric_cols = list(df.columns)
    else:
        parts = [p.strip() for p in attributes_arg.split(',') if p.strip()]
        numeric_cols = []
        col_names_map = {str(i): col for i, col in enumerate(df.columns)}
        
        for part in parts:
            if part in df.columns:
                numeric_cols.append(part)
            elif part in col_names_map:
                numeric_cols.append(col_names_map[part])
            else:
                print(f"Error: Specified attribute/index '{part}' not found in dataset columns: {list(df.columns)}", file=sys.stderr)
                sys.exit(1)
                
    df_selected = df[numeric_cols].copy()
    
    for col in numeric_cols:
        df_selected[col] = pd.to_numeric(df_selected[col], errors='coerce')
        
    if df_selected.empty:
        print("Error: No columns selected or all selected columns are empty.", file=sys.stderr)
        sys.exit(1)
        
    initial_rows = len(df_selected)
    missing_mask = df_selected.isnull()
    total_missing = missing_mask.sum().sum()
    
    if total_missing > 0:
        rows_with_missing = missing_mask.any(axis=1).sum()
        df_clean = df_selected.dropna()
        missing_report = (
            f"Missing Value Report: Found {total_missing} missing value(s) "
            f"across {rows_with_missing} row(s). Coerced to NaN and removed "
            f"{rows_with_missing} row(s). Cleaned dataset size: {len(df_clean)} records."
        )
    else:
        df_clean = df_selected.copy()
        missing_report = "Missing Value Report: No missing values detected in the selected attributes."
        
    return df_clean, numeric_cols, missing_report

def standardize_data(df_clean, cols):
    """
    Step 2: Standardize the data using z-score normalization with ddof=0.
    Handles zero standard deviation attributes.
    """
    means = {}
    stds = {}
    df_scaled = df_clean.copy()
    zero_std_cols = []
    
    for col in cols:
        mean_val = df_clean[col].mean()
        std_val = df_clean[col].std(ddof=0)
        
        means[col] = mean_val
        stds[col] = std_val
        
        if np.isclose(std_val, 0.0) or std_val == 0.0:
            zero_std_cols.append(col)
        else:
            df_scaled[col] = (df_clean[col] - mean_val) / std_val
            
    if zero_std_cols:
        df_scaled = df_scaled.drop(columns=zero_std_cols)
        
    return df_scaled, means, stds, zero_std_cols

# Global variables for fast SSE / distance calculations
_X = None
_row_norms_sq = None
_D2 = None              # squared Euclidean distance matrix (n x n), computed ONCE
_neighbor_order = None  # per-record neighbor indices sorted by distance (self first)

def init_fast_sse(X):
    """Initialise the global fast-SSE helpers AND the (shared) squared-distance matrix.

    The squared Euclidean matrix is built exactly once here and reused by every
    downstream routine (local-neighbourhood search, k-NN bounds, the column-generation
    pricing step, the Hansen-Mukherjee ordering, ...). The original code recomputed a
    full cdist(X, X) on every column-generation iteration, which dominated the runtime
    for the larger datasets (Census, EIA)."""
    global _X, _row_norms_sq, _D2, _neighbor_order
    _X = X
    _row_norms_sq = np.sum(X**2, axis=1)
    # ||xi - xj||^2 = ||xi||^2 + ||xj||^2 - 2 xi . xj  (vectorised, O(n^2 d) -> O(n d) + matmul)
    _D2 = (_row_norms_sq[:, None] + _row_norms_sq[None, :] - 2.0 * (X @ X.T))
    np.maximum(_D2, 0.0, out=_D2)
    n = X.shape[0]
    idx = np.arange(n)
    # lexsort((index, dist)) -> ordered by distance primary, record index secondary,
    # exactly mirroring the original np.lexsort((np.arange(n), dist[i])) per-record ranking.
    # The index key is tiled to (n, n) so both lexsort keys share the same shape.
    _neighbor_order = np.lexsort((np.broadcast_to(idx, (n, n)), _D2))

def fast_group_sse(indices):
    """Calculates the Sum of Squared Errors for a group of indices in X (vectorized)."""
    if len(indices) == 0:
        return 0.0
    sum_vectors = np.sum(_X[indices], axis=0)
    sum_sq_norms = np.sum(_row_norms_sq[indices])
    return sum_sq_norms - np.sum(sum_vectors**2) / len(indices)

def get_optimized_local_groups(X, k, m_factor=3):
    """
    For each record, finds an optimized neighborhood group of size k using local search.
    'm_factor' controls the size of the initial neighborhood considered.
    Ties in nearest neighbors are handled deterministically.

    Optimised vs. the original:
      * neighbour ranking comes from the cached global _neighbor_order (no cdist);
      * the swap evaluation is vectorised over all (remove, add) candidate pairs at once
        using an incrementally-maintained group sum / norm, so the O(m^2) inner loop is
        a single numpy expression instead of m^2 Python calls to fast_group_sse.
    """
    n, d = X.shape
    m = min(n - 1, m_factor * k)
    topN = _neighbor_order[:, 1:1 + m]            # n x m nearest neighbours (self excluded)
    Xa = _X
    Na = _row_norms_sq

    candidate_groups = []

    for i in range(n):
        N_i = topN[i]
        G = list(dict.fromkeys([i] + list(N_i[:k - 1].tolist())))
        count = len(G)
        sum_vec = np.sum(Xa[G], axis=0)
        sum_norm = float(np.sum(Na[G]))
        cur_sse = sum_norm - float(np.dot(sum_vec, sum_vec)) / count

        improved = True
        while improved:
            improved = False
            sel_no_i = [g for g in G if g != i]
            in_G = set(G)
            cand = [c for c in N_i.tolist() if c not in in_G]
            if not cand:
                break

            X_sel = Xa[sel_no_i]                 # (a, d)
            N_sel = Na[sel_no_i]                 # (a,)
            X_cand = Xa[cand]                    # (b, d)
            N_cand = Na[cand]                    # (b,)

            # SSE after removing r (sel_no_i[r]) and adding c (cand[c]):
            new_sum = sum_vec[None, None, :] - X_sel[:, None, :] + X_cand[None, :, :]
            new_norm = sum_norm - N_sel[:, None] + N_cand[None, :]
            new_sse = new_norm - np.einsum('abd,abd->ab', new_sum, new_sum) / count
            r_idx, c_idx = np.unravel_index(np.argmin(new_sse), new_sse.shape)
            if new_sse[r_idx, c_idx] < cur_sse - 1e-12:
                r = sel_no_i[r_idx]
                c = cand[c_idx]
                G = [x for x in G if x != r] + [c]
                sum_vec = sum_vec - Xa[r] + Xa[c]
                sum_norm = sum_norm - N_sel[r_idx] + N_cand[c_idx]
                cur_sse = float(new_sse[r_idx, c_idx])
                improved = True

        candidate_groups.append({
            'anchor': i,
            'indices': sorted(G),
            'sse': cur_sse
        })

    return candidate_groups

def compute_greedy_disjoint_bound(candidate_groups, n):
    """
    Method 2: Greedy Disjoint Packing
    Selects non-overlapping groups from candidate_groups to sum their SSEs.
    This provides a lower bound for the subset of records covered by the selected groups.
    """
    sorted_groups = sorted(candidate_groups, key=lambda x: x['sse'])
    
    selected = []
    used_records = set()
    
    for g in sorted_groups:
        g_set = set(g['indices'])
        if not g_set.intersection(used_records):
            selected.append(g)
            used_records.update(g_set)
            
    sse_lb = sum(g['sse'] for g in selected)
    return sse_lb, len(selected), len(used_records)

def solve_pricing_local_search(X, dist, lambdas, k, neighbor_limit=30):
    """
    Searches for new columns with negative reduced cost:
      RC_g = SSE_g - sum_{j in g} lambda_j
    Uses a neighborhood local search to minimize reduced cost.

    Optimised vs. the original:
      * neighbour ranking uses the cached global _neighbor_order (no cdist);
      * the swap / add / remove moves are each vectorised over all candidate records at
        once via an incrementally-maintained group sum and norm, so the O(m^2) (or O(m))
        reduced-cost evaluation is a single numpy expression instead of per-pair Python
        calls to fast_group_sse.
    """
    n = X.shape[0]
    lambdas = np.asarray(lambdas)
    Xa = _X
    Na = _row_norms_sq

    new_columns = []
    min_rc_found = 0.0

    for i in range(n):
        N_i = _neighbor_order[i, 1:1 + neighbor_limit]   # nearest neighbours (self excluded)
        G = list(dict.fromkeys([i] + list(N_i[:k - 1].tolist())))

        def calc_rc(group):
            sse = fast_group_sse(group)
            return sse - float(np.sum(lambdas[list(group)]))

        current_rc = calc_rc(G)

        improved = True
        while improved:
            improved = False
            best_rc = current_rc
            best_G = list(G)

            sel_no_i = [g for g in G if g != i]
            in_G = set(G)
            cand = [c for c in N_i.tolist() if c not in in_G]
            if not cand:
                break

            X_sel = Xa[sel_no_i]               # (a, d)
            N_sel = Na[sel_no_i]               # (a,)
            L_sel = lambdas[sel_no_i]          # (a,)
            X_cand = Xa[cand]                  # (b, d)
            N_cand = Na[cand]                  # (b,)
            L_cand = lambdas[cand]             # (b,)

            sum_vec = np.sum(Xa[G], axis=0)
            sum_norm = float(np.sum(Na[G]))
            sum_lambda = float(np.sum(lambdas[G]))
            count = len(G)

            # --- 1. Swap (remove r, add c) ---
            new_sum = sum_vec[None, None, :] - X_sel[:, None, :] + X_cand[None, :, :]
            new_norm = sum_norm - N_sel[:, None] + N_cand[None, :]
            new_sse = new_norm - np.einsum('abd,abd->ab', new_sum, new_sum) / count
            new_rc = new_sse - (sum_lambda - L_sel[:, None] + L_cand[None, :])
            sr, sc = np.unravel_index(np.argmin(new_rc), new_rc.shape)
            if new_rc[sr, sc] < best_rc - 1e-12:
                best_rc = float(new_rc[sr, sc])
                best_G = [x for x in G if x != sel_no_i[sr]] + [cand[sc]]

            # --- 2. Add (up to 2k-1) ---
            if len(G) < 2 * k - 1:
                new_sum = sum_vec[None, :] + X_cand
                new_norm = sum_norm + N_cand
                new_sse = new_norm - np.einsum('bd,bd->b', new_sum, new_sum) / (count + 1)
                new_rc = new_sse - (sum_lambda + L_cand)
                ac = int(np.argmin(new_rc))
                if new_rc[ac] < best_rc - 1e-12:
                    best_rc = float(new_rc[ac])
                    best_G = list(G) + [cand[ac]]

            # --- 3. Remove (down to k) ---
            if len(G) > k:
                new_sum = sum_vec[None, :] - X_sel
                new_norm = sum_norm - N_sel
                new_sse = new_norm - np.einsum('ad,ad->a', new_sum, new_sum) / (count - 1)
                new_rc = new_sse - (sum_lambda - L_sel)
                rr = int(np.argmin(new_rc))
                if new_rc[rr] < best_rc - 1e-12:
                    best_rc = float(new_rc[rr])
                    best_G = [x for x in G if x != sel_no_i[rr]]

            if best_rc < current_rc - 1e-12:
                G = best_G
                current_rc = best_rc
                improved = True

        if current_rc < -1e-4:
            new_columns.append({
                'anchor': i,
                'indices': sorted(G),
                'sse': fast_group_sse(G)
            })
            min_rc_found = min(min_rc_found, current_rc)

    return new_columns, min_rc_found

# ==========================================
# COMMERCIAL CPLEX SOLVERS
# ==========================================
def solve_rmp_cplex(pool, n):
    """Solves the exact set-covering Restricted Master Problem (LP relaxation) using CPLEX.
    Formulation: min sum_j c_j y_j s.t. sum_j a_ij y_j >= 1, y_j >= 0 (no ub=1.0, so no
    degenerate upper-bound multipliers mu_j can distort duals).
    """
    mdl = DocplexModel(name="RMP")
    mdl.parameters.mip.display = 0
    mdl.parameters.threads = 1
    mdl.parameters.parallel = 1
    mdl.parameters.randomseed = 1405
    mdl.parameters.simplex.tolerances.feasibility = 1e-9
    mdl.parameters.simplex.tolerances.optimality = 1e-9
    num_groups = len(pool)
    y = mdl.continuous_var_list(num_groups, lb=0.0, name="y")

    mdl.minimize(mdl.sum(pool[j]['sse'] * y[j] for j in range(num_groups)))

    rec_to_groups = [[] for _ in range(n)]
    for j, g in enumerate(pool):
        for idx in g['indices']:
            rec_to_groups[idx].append(j)

    constraints = []
    for i in range(n):
        c_i = mdl.add_constraint(
            mdl.sum(y[j] for j in rec_to_groups[i]) >= 1.0,
            f"cover_{i}"
        )
        constraints.append(c_i)

    sol = mdl.solve()
    if sol:
        rmp_obj = float(sol.get_objective_value())
        lambdas = np.maximum(0.0, np.array(mdl.dual_values(constraints), dtype=np.float64))
        return rmp_obj, lambdas
    else:
        raise RuntimeError("CPLEX failed to solve RMP.")


class _PersistentCplexRMP:
    """Persistent warm-started CPLEX set-covering LP (y_j >= 0, no ub=1.0).
    Incrementally adds new columns without rebuilding the model from scratch.
    """
    def __init__(self, n, formulation="covering"):
        import cplex
        self.n = int(n)
        self.formulation = str(formulation)
        self.cpx = cplex.Cplex()
        self.cpx.set_log_stream(None)
        self.cpx.set_error_stream(None)
        self.cpx.set_warning_stream(None)
        self.cpx.set_results_stream(None)
        self.cpx.parameters.threads.set(1)
        self.cpx.parameters.parallel.set(1)
        self.cpx.parameters.randomseed.set(1405)
        self.cpx.parameters.simplex.tolerances.feasibility.set(1e-9)
        self.cpx.parameters.simplex.tolerances.optimality.set(1e-9)
        self.cpx.objective.set_sense(self.cpx.objective.sense.minimize)
        sense = "E" if self.formulation == "partitioning" else "G"
        self.cpx.linear_constraints.add(
            rhs=[1.0] * self.n,
            senses=[sense] * self.n,
        )
        self.num_cols = 0

    def add_columns(self, groups):
        if not groups:
            return
        objs = [float(g['sse']) for g in groups]
        lbs = [0.0] * len(groups)
        cols = [
            [[int(i) for i in g['indices']], [1.0] * len(g['indices'])]
            for g in groups
        ]
        self.cpx.variables.add(obj=objs, lb=lbs, columns=cols)
        self.num_cols += len(groups)

    def solve(self):
        self.cpx.solve()
        status = self.cpx.solution.get_status()
        # 1 = CPX_STAT_OPTIMAL
        if status != self.cpx.solution.status.optimal:
            raise RuntimeError(f"CPLEX RMP non-optimal status: {status} ({self.cpx.solution.get_status_string()})")
        rmp_obj = float(self.cpx.solution.get_objective_value())
        raw_duals = np.array(self.cpx.solution.get_dual_values(), dtype=np.float64)
        lambdas = raw_duals if self.formulation == "partitioning" else np.maximum(0.0, raw_duals)
        return rmp_obj, lambdas


@njit
def exact_pricing_bnb_k(X, D2, lambdas, k, tau, max_nodes=20000000, max_found=500):
    """Exact Aloise et al. (2014) Proposition 1 nested-prefix B&B for eta = k.

    For any threshold tau <= 0, if any k-subset S satisfies c(S) - sum_{i in S} lam_i < tau,
    greedily peeling argmax_{i in S_m}(||x_i - mu(S_m)||^2 - lam_i) inductively produces an
    ordering (i_1, ..., i_k) such that every prefix S_m satisfies rc(S_m) < (m / k) * tau.
    Therefore, if completed=True and n_found=0, this proves rigorously that
    c_bar*(k) >= tau over all C(n, k) subsets, and by subset averaging:
        SSE(P) >= sum(lambdas) + (n / k) * min(0, tau)
    holds for every valid microaggregation partition P with cluster sizes in [k, 2k-1].
    """
    n, d = X.shape
    found_groups = np.full((max_found, k), -1, dtype=np.int32)
    found_rcs = np.zeros(max_found, dtype=np.float64)
    n_found = 0
    nodes = 0
    aborted = False

    path = np.empty(k, dtype=np.int32)
    sums = np.zeros((k + 1, d), dtype=np.float64)
    sq_sums = np.zeros(k + 1, dtype=np.float64)
    lam_sums = np.zeros(k + 1, dtype=np.float64)

    thresh_1 = (1.0 / k) * tau
    thresh_2 = (2.0 / k) * tau

    active1 = np.empty(n, dtype=np.int32)
    n_act1 = 0
    for i in range(n):
        if -lambdas[i] < thresh_1:
            active1[n_act1] = i
            n_act1 += 1

    cand_list = np.empty((k, n), dtype=np.int32)
    cand_len = np.zeros(k, dtype=np.int32)
    cand_pos = np.zeros(k, dtype=np.int32)
    in_path = np.zeros(n, dtype=np.uint8)

    for a_idx in range(n_act1):
        if aborted or n_found >= max_found:
            break
        i0 = active1[a_idx]
        path[0] = i0
        in_path[i0] = 1
        sq0 = 0.0
        for l in range(d):
            v0 = X[i0, l]
            sums[1, l] = v0
            sq0 += v0 * v0
        sq_sums[1] = sq0
        lam_sums[1] = lambdas[i0]

        cnt = 0
        for j in range(n):
            if j == i0:
                continue
            rc2 = 0.5 * D2[i0, j] - lambdas[i0] - lambdas[j]
            if rc2 < thresh_2:
                cand_list[1, cnt] = j
                cnt += 1
        if cnt == 0:
            in_path[i0] = 0
            continue
        cand_len[1] = cnt
        cand_pos[1] = 0
        depth = 1

        while depth >= 1:
            if cand_pos[depth] >= cand_len[depth]:
                depth -= 1
                if depth >= 1:
                    in_path[path[depth]] = 0
                continue

            q = cand_list[depth, cand_pos[depth]]
            cand_pos[depth] += 1
            nodes += 1
            if nodes >= max_nodes:
                aborted = True
                break

            m = depth
            m1 = m + 1
            new_sq = sq_sums[m]
            new_sum_sq_norm = 0.0
            for l in range(d):
                v = sums[m, l] + X[q, l]
                sums[m1, l] = v
                new_sum_sq_norm += v * v
                new_sq += X[q, l] * X[q, l]
            sq_sums[m1] = new_sq
            new_lam = lam_sums[m] + lambdas[q]
            lam_sums[m1] = new_lam
            new_sse = new_sq - new_sum_sq_norm / m1
            new_rc = new_sse - new_lam

            if new_rc >= (m1 / k) * tau:
                continue

            if m1 == k:
                for p_i in range(k - 1):
                    found_groups[n_found, p_i] = path[p_i]
                found_groups[n_found, k - 1] = q
                found_rcs[n_found] = new_rc
                n_found += 1
                if n_found >= max_found:
                    break
                continue

            path[depth] = q
            in_path[q] = 1
            next_d = depth + 1
            thresh_next = ((m1 + 1) / k) * tau
            inv_m1 = 1.0 / m1
            coeff = m1 / (m1 + 1.0)
            cnt_next = 0
            for r in range(n):
                if in_path[r]:
                    continue
                dist_mu = 0.0
                for l in range(d):
                    diff = X[r, l] - sums[m1, l] * inv_m1
                    dist_mu += diff * diff
                rc_next = new_rc + coeff * dist_mu - lambdas[r]
                if rc_next < thresh_next:
                    cand_list[next_d, cnt_next] = r
                    cnt_next += 1
            if cnt_next > 0:
                cand_len[next_d] = cnt_next
                cand_pos[next_d] = 0
                depth = next_d
            else:
                in_path[q] = 0

        in_path[:] = 0

    return (not aborted), n_found, nodes, found_groups[:n_found], found_rcs[:n_found]


def solve_pricing_cplex(X, lambdas, k, time_limit=10):
    """Solves the non-convex MIQP pricing subproblem globally using CPLEX (optimalitytarget=3).
    Returns (best_incumbent_rc, best_dual_bound_rc, best_group, all_optimal, bound_valid).
    Uses CPLEX's certified best_bound (never an incumbent) for lower-bound certification;
    bound_valid is True iff every cardinality eta in [k, 2k-1] returned a finite best_bound.
    """
    n, d = X.shape
    best_inc_rc = 0.0
    best_bound_rc = 0.0
    best_group = None
    all_optimal = True
    bound_valid = True

    norm_sq = np.sum(X ** 2, axis=1)

    for eta in range(k, 2 * k):
        mdl = DocplexModel(name=f"Pricing_{eta}")
        mdl.parameters.optimalitytarget = 3
        mdl.parameters.mip.tolerances.integrality = 1e-9
        mdl.parameters.mip.display = 0
        mdl.parameters.timelimit = time_limit
        mdl.parameters.threads = 1
        mdl.parameters.parallel = 1
        mdl.parameters.randomseed = 1405

        v = mdl.binary_var_list(n, name="v")
        mdl.add_constraint(mdl.sum(v) == eta)
        s = []
        for j in range(d):
            col_sorted = np.sort(X[:, j])
            lb_j = float(np.sum(col_sorted[:eta]))
            ub_j = float(np.sum(col_sorted[-eta:]))
            sj = mdl.continuous_var(lb=lb_j, ub=ub_j, name=f"s_{j}")
            mdl.add_constraint(sj == mdl.sum(float(X[i, j]) * v[i] for i in range(n)))
            s.append(sj)

        lin = mdl.sum(float(norm_sq[i] - lambdas[i]) * v[i] for i in range(n))
        quad = (-1.0 / eta) * mdl.sum(sj * sj for sj in s)
        mdl.minimize(lin + quad)
        sol = mdl.solve()
        det = mdl.solve_details
        status_str = str(det.status).lower() if det is not None else ""
        is_opt = "optimal" in status_str
        if not is_opt:
            all_optimal = False

        bb = det.best_bound if (det is not None and det.best_bound is not None) else -float("inf")
        if np.isfinite(bb):
            best_bound_rc = min(best_bound_rc, float(bb))
        else:
            bound_valid = False
            best_bound_rc = -float("inf")

        if sol:
            rc = float(sol.get_objective_value())
            if rc < best_inc_rc:
                best_inc_rc = rc
                best_group = [i for i in range(n) if sol.get_value(v[i]) > 0.5]

    return best_inc_rc, best_bound_rc, best_group, all_optimal, bound_valid

def solve_ilp_cplex(pool, n, upper_bound_sse=None):
    """Solves the Integer Linear Program (ILP) over the generated column pool using CPLEX."""
    mdl = DocplexModel(name="ILP")
    mdl.parameters.mip.display = 0
    mdl.parameters.threads = 1
    mdl.parameters.parallel = 1
    mdl.parameters.randomseed = 1405
    if upper_bound_sse is not None:
        mdl.parameters.mip.tolerances.uppercutoff = upper_bound_sse - 1e-6
        
    num_groups = len(pool)
    y = mdl.binary_var_list(num_groups, name="y")
    
    mdl.minimize(mdl.sum(pool[j]['sse'] * y[j] for j in range(num_groups)))
    
    rec_to_groups = [[] for _ in range(n)]
    for j, g in enumerate(pool):
        for idx in g['indices']:
            rec_to_groups[idx].append(j)
            
    for i in range(n):
        mdl.add_constraint(
            mdl.sum(y[j] for j in rec_to_groups[i]) == 1.0,
            f"partition_{i}"
        )
        
    sol = mdl.solve()
    if sol:
        return sol.get_objective_value()
    return None

# ==========================================
# DIVERSIFIED COLUMN SEED POOL
# ==========================================
def build_cg_seed_pool(X, k, m_factor=3, local_groups=None):
    """
    Build a diversified initial column pool for the column-generation lower bound by
    combining several complementary cluster generators (per Gentile 2020 / Aloise 2014):
      1. Optimized local-neighborhood groups (greedy local search around each record),
      2. k-nearest-neighbor groups (each record + its k-1 nearest neighbors),
      3. Hansen-Mukherjee DP groups along a single deterministic NPN order,
      4. Ring (consecutive-index) groups.
    Every generated column respects the microaggregation size window [k, 2k-1].
    A richer pool yields a tighter LP-relaxation lower bound; it can only RAISE the
    LP objective, so the result remains a valid (never-over) lower bound.
    """
    n = X.shape[0]
    columns = []

    def add(indices):
        idx_arr = [int(i) for i in indices]
        if len(idx_arr) >= k and len(idx_arr) <= 2 * k - 1:
            columns.append({'anchor': idx_arr[0],
                            'indices': tuple(sorted(idx_arr)),
                            'sse': fast_group_sse(idx_arr)})

    # 1. Optimized local-neighborhood groups
    if local_groups is None:
        local_groups = get_optimized_local_groups(X, k, m_factor=m_factor)
    for g in local_groups:
        add(g['indices'])

    # 2. k-nearest-neighbor groups (uses the cached global neighbour order, no cdist)
    for i in range(n):
        nn = _neighbor_order[i, 1:1 + (k - 1)]   # k-1 nearest neighbours (self excluded)
        add([i] + list(nn))

    # 3. Hansen-Mukherjee DP groups (single deterministic NPN order)
    try:
        _, hm_labels = run_dp_microaggregation(X, k, ordering='npn')
        for lab in np.unique(hm_labels):
            if lab >= 0:
                add(np.where(hm_labels == lab)[0])
    except Exception:
        pass

    # 4. Ring (consecutive-index) groups
    for i in range(n):
        add([(i + j) % n for j in range(k)])

    return columns


# ==========================================
# MAIN COLUMN GENERATION ENGINE
# ==========================================
def _certify_dual_with_bnb(X, dist, pool, lambdas, k, tau_target=-1e-4, max_nodes=25000000):
    """Attempt to certify c_bar*(k) >= tau_target via exact nested-prefix B&B.
    Returns (cert_sse, tau_certified, status_str, nodes_used, found_groups, found_rcs, pool_min_rc, margin).
    """
    n = X.shape[0]
    sum_lam = float(np.sum(lambdas))
    # Independent check of dual feasibility over the entire RMP pool
    pool_min_rc = 0.0
    for g in pool:
        rc_g = float(g['sse']) - float(sum(lambdas[idx] for idx in g['indices']))
        if rc_g < pool_min_rc:
            pool_min_rc = rc_g

    margin = 1e-4 * max(1.0, abs(sum_lam) * 1e-6)
    completed, nf, nodes, fgrps, frcs = exact_pricing_bnb_k(
        X, dist, lambdas, k, tau_target, max_nodes=max_nodes, max_found=500
    )
    if completed and nf == 0:
        tau_eff = min(0.0, tau_target, pool_min_rc)
        cert_sse = max(0.0, sum_lam + (n / float(k)) * tau_eff - margin)
        return cert_sse, tau_eff, "pricing_tol_certified", int(nodes), fgrps, frcs, float(pool_min_rc), float(margin)
    return None, None, ("found_cols" if nf > 0 else "node_limit"), int(nodes), fgrps, frcs, float(pool_min_rc), float(margin)


def _certify_intermediate_lagrangian_bnb(X, dist, pool, lambdas, k, max_nodes_per_try=5000000):
    """Binary/geometric sweep over tau < 0 to find the tightest rigorously certified
    Lagrangian dual bound LB = sum(lambda) + (n/k) * tau - margin within a fast node budget.
    """
    n = X.shape[0]
    sum_lam = float(np.sum(lambdas))
    pool_min_rc = 0.0
    for g in pool:
        rc_g = float(g['sse']) - float(sum(lambdas[idx] for idx in g['indices']))
        if rc_g < pool_min_rc:
            pool_min_rc = rc_g
    margin = 1e-4 * max(1.0, abs(sum_lam) * 1e-6)

    # First find a coarse tau that completes with 0 violations
    coarse_taus = [-1e-3, -5e-3, -2e-2, -5e-2, -0.1, -0.25, -0.5, -1.0, -2.0, -5.0, -10.0, -25.0]
    total_nodes = 0
    best_tau = None
    fail_tau = 0.0
    for tau_try in coarse_taus:
        c, nf, nd, _, _ = exact_pricing_bnb_k(
            X, dist, lambdas, k, tau_try, max_nodes=max_nodes_per_try, max_found=1
        )
        total_nodes += int(nd)
        if c and nf == 0:
            best_tau = tau_try
            break
        fail_tau = tau_try

    if best_tau is None:
        return 0.0, None, "uncertified", total_nodes, float(pool_min_rc), float(margin)

    # Refine between best_tau (certified) and fail_tau (unproven/violated) via 6 bisection steps
    lo, hi = best_tau, fail_tau
    for _ in range(6):
        mid = 0.5 * (lo + hi)
        if abs(hi - lo) < 1e-4:
            break
        c, nf, nd, _, _ = exact_pricing_bnb_k(
            X, dist, lambdas, k, mid, max_nodes=max_nodes_per_try, max_found=1
        )
        total_nodes += int(nd)
        if c and nf == 0:
            lo = mid
            best_tau = mid
        else:
            hi = mid

    tau_eff = min(0.0, best_tau, pool_min_rc)
    cert_sse = max(0.0, sum_lam + (n / float(k)) * tau_eff - margin)
    return cert_sse, float(tau_eff), "lagrangian_certified", total_nodes, float(pool_min_rc), float(margin)


def run_column_generation_lp(
    X,
    k,
    initial_candidate_groups,
    max_iters=150,
    use_cplex=False,
    pricing_timelimit=10,
    time_limit=None,
    exact_pricing=True,
    bnb_max_nodes=25000000,
    cert_out=None,
    formulation="covering",
):
    """
    Solves the continuous set-covering LP relaxation using Column Generation with a
    persistent warm-started CPLEX LP (y_j >= 0, no ub=1.0) and exact Aloise et al. (2014)
    nested-prefix B&B pricing.

    NEVER promotes an unpriced RMP LP value to a global lower bound. Only returns a
    tolerance-qualified numerical dual bound (Lagrangian bound completed at reduced-cost
    tolerance tau=-1e-4 or partial-convergence Lagrangian bound with heuristic margin).
    """
    n, d = X.shape
    dist = _D2
    t_cg_start = time.time()

    pool = list(initial_candidate_groups)
    for i in range(n):
        indices = sorted([(i + j) % n for j in range(k)])
        pool.append({
            'anchor': i,
            'indices': indices,
            'sse': fast_group_sse(indices)
        })

    unique_groups_dict = {}
    for g in pool:
        key = tuple(sorted(set(int(x) for x in g['indices'])))
        if len(key) < k or len(key) > 2 * k - 1:
            continue
        g_norm = {'anchor': key[0], 'indices': list(key), 'sse': float(fast_group_sse(list(key)))}
        if key not in unique_groups_dict or g_norm['sse'] < unique_groups_dict[key]['sse']:
            unique_groups_dict[key] = g_norm
    pool = list(unique_groups_dict.values())
    existing_keys = set(unique_groups_dict.keys())

    # Persistent CPLEX LP for fast warm-started simplex iterations
    persistent_rmp = None
    if use_cplex:
        try:
            persistent_rmp = _PersistentCplexRMP(n, formulation=formulation)
            persistent_rmp.add_columns(pool)
        except Exception as e:
            print(f"  [CG] Persistent CPLEX LP init failed ({e}); using docplex/SciPy.", flush=True)
            persistent_rmp = None

    best_cert_lb = 0.0
    best_cert_meta = {
        "cg_status": "uncertified",
        "cg_certified_lb_sse": 0.0,
        "cg_tau": None,
        "cg_dual_sum": 0.0,
        "cg_rmp_obj": 0.0,
        "cg_pool_dual_min_rc": 0.0,
        "cg_safety_margin_sse": 0.0,
        "cg_iters": 0,
        "cg_pool_size": len(pool),
        "cg_bnb_nodes": 0,
        "exact_pricing_used": bool(exact_pricing),
    }
    total_bnb_nodes = 0
    last_rmp_obj = 0.0
    last_lambdas = None
    iters_run = 0

    for it in range(1, max_iters + 1):
        if time_limit is not None and time.time() - t_cg_start >= time_limit * 0.85:
            print(f"  [CG] time budget ({time_limit}s) nearing limit at iter {it}; certifying best dual.", flush=True)
            break
        iters_run = it
        num_groups = len(pool)

        if persistent_rmp is not None:
            rmp_obj, lambdas = persistent_rmp.solve()
        elif use_cplex:
            try:
                rmp_obj, lambdas = solve_rmp_cplex(pool, n)
            except Exception as e:
                print(f"Error solving RMP with CPLEX: {e}. Falling back to SciPy solver.")
                use_cplex = False
                rmp_obj, lambdas = None, None
        else:
            rmp_obj, lambdas = None, None

        if rmp_obj is None:
            c = np.array([g['sse'] for g in pool], dtype=np.float64)
            from scipy.sparse import csc_matrix
            rows_idx = []
            cols_idx = []
            for col_idx, g in enumerate(pool):
                for record_idx in g['indices']:
                    rows_idx.append(record_idx)
                    cols_idx.append(col_idx)
            A_ub = csc_matrix(
                (-np.ones(len(rows_idx), dtype=np.float64), (rows_idx, cols_idx)),
                shape=(n, num_groups),
            )
            b_ub = -np.ones(n, dtype=np.float64)
            bounds = [(0.0, None) for _ in range(num_groups)]
            res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
            if not res.success:
                print(f"Warning: RMP solve failed at iteration {it}.")
                break
            rmp_obj = float(res.fun)
            lambdas = np.maximum(0.0, -np.asarray(res.ineqlin.marginals, dtype=np.float64))

        last_rmp_obj = rmp_obj
        last_lambdas = lambdas

        # 1. Fast heuristic local-search pricing
        neighbor_limit = max(40, 4 * k)
        new_cols, min_rc_found = solve_pricing_local_search(
            X, dist, lambdas, k, neighbor_limit=neighbor_limit
        )
        added_cols = []
        for g in new_cols:
            key = tuple(sorted(set(int(x) for x in g['indices'])))
            if len(key) < k or len(key) > 2 * k - 1:
                continue
            if key not in existing_keys:
                col_obj = {'anchor': key[0], 'indices': list(key), 'sse': float(fast_group_sse(list(key)))}
                pool.append(col_obj)
                existing_keys.add(key)
                added_cols.append(col_obj)

        if added_cols:
            if persistent_rmp is not None:
                persistent_rmp.add_columns(added_cols)
            if it % 10 == 0 or it <= 3:
                print(
                    f"  [CG iter {it}/{max_iters}] RMP={rmp_obj:.6f}, heur_added={len(added_cols)}, "
                    f"min_rc={min_rc_found:.4e}, pool={len(pool)}",
                    flush=True,
                )
            if min_rc_found < -1e-4:
                continue

        # 2. Heuristic converged (or added no improving columns) -> invoke EXACT nested-prefix B&B
        if not exact_pricing:
            break

        cert_sse, tau_eff, st, nodes, fgrps, frcs, pool_min_rc, margin = _certify_dual_with_bnb(
            X, dist, pool, lambdas, k, tau_target=-1e-4, max_nodes=bnb_max_nodes
        )
        total_bnb_nodes += nodes

        if st == "pricing_tol_certified" and cert_sse is not None:
            if cert_sse > best_cert_lb:
                best_cert_lb = cert_sse
                best_cert_meta = {
                    "cg_status": "pricing_tol_certified",
                    "cg_certified_lb_sse": float(cert_sse),
                    "cg_tau": float(tau_eff),
                    "cg_dual_sum": float(np.sum(lambdas)),
                    "cg_rmp_obj": float(rmp_obj),
                    "cg_pool_dual_min_rc": float(pool_min_rc),
                    "cg_safety_margin_sse": float(margin),
                    "cg_iters": int(it),
                    "cg_pool_size": int(len(pool)),
                    "cg_bnb_nodes": int(total_bnb_nodes),
                    "exact_pricing_used": True,
                }
            print(
                f"  [CG EXACT CERTIFIED] iter={it} RMP={rmp_obj:.6f} CERT_LB={cert_sse:.6f} "
                f"(tau={tau_eff:.2e}, pool_rc={pool_min_rc:.2e}, nodes={total_bnb_nodes})",
                flush=True,
            )
            break

        elif st == "found_cols" and len(fgrps) > 0:
            exact_added = []
            for idx_f in range(len(fgrps)):
                key = tuple(sorted(int(x) for x in fgrps[idx_f]))
                if key not in existing_keys:
                    col_obj = {'anchor': key[0], 'indices': list(key), 'sse': float(fast_group_sse(list(key)))}
                    pool.append(col_obj)
                    existing_keys.add(key)
                    exact_added.append(col_obj)
            if exact_added:
                if persistent_rmp is not None:
                    persistent_rmp.add_columns(exact_added)
                print(
                    f"  [CG iter {it}/{max_iters}] RMP={rmp_obj:.6f}, exact_B&B_added={len(exact_added)}, "
                    f"min_rc={float(frcs.min()):.4e}, nodes={nodes}, pool={len(pool)}",
                    flush=True,
                )
                continue
            else:
                # All violating columns already in pool (numerical tolerance boundary) -> certify Lagrangian
                print(f"  [CG iter {it}] Exact B&B found only duplicate pool columns (min_rc={float(frcs.min()):.2e}); running Lagrangian sweep.", flush=True)
                break
        else:
            print(f"  [CG iter {it}] Exact B&B hit node limit ({nodes}); running Lagrangian sweep.", flush=True)
            break

    # If pricing-tolerance completion wasn't achieved within budget/node cap, compute intermediate Lagrangian bound
    if exact_pricing and best_cert_meta["cg_status"] != "pricing_tol_certified" and last_lambdas is not None:
        cert_sse, tau_eff, st, nodes_l, pool_min_rc, margin = _certify_intermediate_lagrangian_bnb(
            X, dist, pool, last_lambdas, k, max_nodes_per_try=max(2000000, bnb_max_nodes // 5)
        )
        total_bnb_nodes += nodes_l
        if st == "lagrangian_certified" and cert_sse > best_cert_lb:
            best_cert_lb = cert_sse
            best_cert_meta = {
                "cg_status": "lagrangian_certified",
                "cg_certified_lb_sse": float(cert_sse),
                "cg_tau": float(tau_eff),
                "cg_dual_sum": float(np.sum(last_lambdas)),
                "cg_rmp_obj": float(last_rmp_obj),
                "cg_pool_dual_min_rc": float(pool_min_rc),
                "cg_safety_margin_sse": float(margin),
                "cg_iters": int(iters_run),
                "cg_pool_size": int(len(pool)),
                "cg_bnb_nodes": int(total_bnb_nodes),
                "exact_pricing_used": True,
            }
            print(
                f"  [CG LAGRANGIAN CERTIFIED] RMP={last_rmp_obj:.6f} CERT_LB={cert_sse:.6f} "
                f"(tau={tau_eff:.4f}, nodes={total_bnb_nodes})",
                flush=True,
            )
        else:
            best_cert_meta["cg_rmp_obj"] = float(last_rmp_obj)
            best_cert_meta["cg_dual_sum"] = float(np.sum(last_lambdas))
            best_cert_meta["cg_iters"] = int(iters_run)
            best_cert_meta["cg_pool_size"] = int(len(pool))
            best_cert_meta["cg_bnb_nodes"] = int(total_bnb_nodes)

    if cert_out is not None:
        cert_out.update(best_cert_meta)

    return best_cert_lb, pool

# ==========================================
# BASELINE MATHEMATICALLY STRICT LOWER BOUNDS
# ==========================================
def compute_knn_lb(X, k):
    """Computes the k-NN Lower Bound (Aloise et al. 2014)."""
    n = X.shape[0]
    # Use the cached squared-distance matrix; sqrt is unnecessary since we only
    # need the k-1 nearest (ranking and squaring commute).
    distances_sorted = np.sort(_D2, axis=1)
    sum_sq_dist = np.sum(distances_sorted[:, 1:k])
    lb = sum_sq_dist / (2 * (2 * k - 1))
    return lb

def optimal_1d_sse(x, k):
    """Computes the 1D optimal partition SSE (Hansen-Mukherjee DP), vectorised.

    The original implementation used a pure-Python double loop that is O(d * n^2) in
    Python scalar operations; for EIA (n=4092, d=11) this is the single most expensive
    piece (hundreds of millions of iterations). Here the segment SSE is built from
    prefix sums in closed form and the DP transition is vectorised over the previous
    cut positions, so the cost is O(d * n^2) in vectorised numpy instead.
    """
    x = np.sort(x)
    n = len(x)
    if n < k:
        return 0.0
    P = np.concatenate(([0.0], np.cumsum(x)))          # prefix sums
    Q = np.concatenate(([0.0], np.cumsum(x * x)))      # prefix squared sums

    # cost[prev][end] = SSE of the segment [prev, end] (inclusive), only for lengths in [k, 2k-1]
    cost = np.full((n, n), np.inf)
    for L in range(k, 2 * k):
        s = np.arange(0, n - L + 1)
        e = s + L - 1
        sumv = P[e + 1] - P[s]
        sumsq = Q[e + 1] - Q[s]
        cost[s, e] = sumsq - sumv * sumv / L

    dp = np.full(n + 1, np.inf)
    dp[0] = 0.0
    for i in range(1, n + 1):
        lo = max(0, i - (2 * k - 1))
        hi = i - k
        if hi < lo:
            continue
        prevs = np.arange(lo, hi + 1)
        vals = dp[prevs] + cost[prevs, i - 1]
        best = vals.min()
        if best < dp[i]:
            dp[i] = best
    return dp[n]

def compute_idlb(X, k):
    """Computes the Independent Dimension Lower Bound (IDLB)."""
    d = X.shape[1]
    lb = 0.0
    for l in range(d):
        lb += optimal_1d_sse(X[:, l], k)
    return lb


def compute_best_lower_bound(
    X,
    k,
    m_factor=3,
    use_cplex=False,
    pricing_timelimit=10,
    cg_iters=150,
    exact_pricing=True,
    time_limit=None,
    bnb_max_nodes=25000000,
    extra_seed_columns=None,
    cert_out=None,
    formulation="covering",
):
    """
    Return the tightest tolerance-qualified numerical lower bound (SSE) on the optimal
    microaggregation partition SSE, combining the CG dual bound (nested-prefix B&B
    pricing) with the analytic k-NN and Independent-Dimension bounds.
    """
    init_fast_sse(X)
    local_groups = get_optimized_local_groups(X, k, m_factor=m_factor)
    cg_seed = build_cg_seed_pool(X, k, m_factor=m_factor, local_groups=local_groups)
    if extra_seed_columns:
        cg_seed.extend(extra_seed_columns)
    cg_lb, pool = run_column_generation_lp(
        X,
        k,
        cg_seed,
        max_iters=cg_iters,
        use_cplex=use_cplex,
        pricing_timelimit=pricing_timelimit,
        exact_pricing=exact_pricing,
        time_limit=time_limit,
        bnb_max_nodes=bnb_max_nodes,
        cert_out=cert_out,
        formulation=formulation,
    )
    knn_lb = float(compute_knn_lb(X, k))
    idlb = float(compute_idlb(X, k))
    tightest = max(cg_lb, knn_lb, idlb)
    if cert_out is not None:
        cert_out["knn_lb_sse"] = knn_lb
        cert_out["idlb_sse"] = idlb
        if cg_lb >= knn_lb and cg_lb >= idlb and cg_lb > 0.0:
            cert_out["bound_source"] = (
                "cg_pricing_tol" if cert_out.get("cg_status") == "pricing_tol_certified" else "cg_lagrangian"
            )
        elif knn_lb >= idlb:
            cert_out["bound_source"] = "knn_lb"
        else:
            cert_out["bound_source"] = "idlb"
    return tightest, pool

# ==========================================
# MULTIVARIATE HANSEN-MUKHERJEE (MHM) DYNAMIC PROGRAMMING
# ==========================================
def run_dp_microaggregation(X, k, ordering='npn', num_starts=1):
    """
    Applies Hansen-Mukherjee (HM) microaggregation:
    1. Orders records according to the specified 'ordering' method.
    2. Runs optimal univariate 1D dynamic programming (Hansen-Mukherjee) along the order.
    Returns the best SSE and the reconstructed cluster labels array.

    NOTE (single-start directive): only a SINGLE deterministic start is used. The
    Nearest-Point-Next (NPN) order is built from the record farthest from the dataset
    centroid -- no random restarts / multi-start. This keeps the heuristic deterministic
    and reproducible; a single start is taken only when no better partition is supplied.
    """
    n, d = X.shape

    if ordering == 'none':
        tsp_orders = [np.arange(n)]
    elif ordering == 'npn':
        # Single deterministic start: the record farthest from the dataset centroid.
        mean_X = np.mean(X, axis=0)
        farthest_start = int(np.argmax(np.sum((X - mean_X) ** 2, axis=1)))
        starts = [farthest_start]
        tsp_orders = []
        for start_node in starts:
            visited = np.zeros(n, dtype=bool)
            tsp_order = [start_node]
            visited[start_node] = True
            curr = start_node
            for _ in range(1, n):
                # squared distances to curr from the cached matrix (sqrt unnecessary for argmin)
                dists = _D2[curr].copy()
                dists[visited] = np.inf
                curr = int(np.argmin(dists))
                tsp_order.append(curr)
                visited[curr] = True
            tsp_orders.append(np.array(tsp_order))
    else:
        raise ValueError(f"Unknown ordering method: {ordering}")
        
    best_sse = float('inf')
    best_labels = None
    
    for tsp_order in tsp_orders:
        X_ordered = X[tsp_order]
        cum_norm = np.zeros(n + 1)
        cum_coord = np.zeros((n + 1, d))
        cum_norm[1:] = np.cumsum(np.sum(X_ordered ** 2, axis=1))
        cum_coord[1:] = np.cumsum(X_ordered, axis=0)
        
        def _group_sse(l, r):
            sz = r - l
            norm = cum_norm[r] - cum_norm[l]
            coord = cum_coord[r] - cum_coord[l]
            return float(norm - np.dot(coord, coord) / sz)
            
        dp = np.full(n + 1, float('inf'))
        dp[0] = 0.0
        pred = np.full(n + 1, -1, dtype=int)
        
        for i in range(1, n + 1):
            lo = max(0, i - (2 * k - 1))
            hi = i - k
            for j in range(lo, hi + 1):
                val = dp[j] + _group_sse(j, i)
                if val < dp[i]:
                    dp[i] = val
                    pred[i] = j
                    
        if dp[n] < best_sse:
            best_sse = dp[n]
            # Backtrack and reconstruct cluster labels
            labels = np.full(n, -1, dtype=int)
            curr_label = 0
            curr_idx = n
            while curr_idx > 0:
                prev_idx = pred[curr_idx]
                labels[tsp_order[prev_idx:curr_idx]] = curr_label
                curr_label += 1
                curr_idx = prev_idx
            best_labels = labels
            
    return best_sse, best_labels

# ==========================================
# PARTITION HEURISTIC REFINEMENT
# ==========================================
def refine_partition_local_search(X, initial_labels, k):
    """
    Refines a given microaggregation partition using record relocation (moves) and swaps.
    Restricts search to close neighborhood structures for speed.

    Optimised vs. the original:
      * pairwise distances come from the cached global _D2 (no cdist);
      * each cluster's SSE is maintained incrementally via a running sum-vector and
        squared-norm, so a move/swap delta costs O(d) instead of O(cluster size);
      * the relocation delta is evaluated for all candidate target clusters at once.
    """
    n, d = X.shape
    labels = np.copy(initial_labels)
    Xa = _X
    Na = _row_norms_sq

    num_clusters = int(np.max(labels) + 1)
    clusters = [set(np.where(labels == c)[0].tolist()) for c in range(num_clusters)]
    cluster_sum = [np.zeros(d) for _ in range(num_clusters)]
    cluster_norm = [0.0] * num_clusters
    cluster_count = [0] * num_clusters
    for c in range(num_clusters):
        idx = np.array(sorted(clusters[c]))
        if len(idx) == 0:
            continue
        cluster_sum[c] = np.sum(Xa[idx], axis=0)
        cluster_norm[c] = float(np.sum(Na[idx]))
        cluster_count[c] = len(idx)

    def sse_of(c):
        if cluster_count[c] == 0:
            return 0.0
        return cluster_norm[c] - float(np.dot(cluster_sum[c], cluster_sum[c])) / cluster_count[c]

    total_sse = sum(sse_of(c) for c in range(num_clusters))

    top15 = _neighbor_order[:, 1:16]   # n x 15 nearest neighbours (self excluded)

    def apply_relocation(i, c_from, c_to):
        nonlocal total_sse
        Xi = Xa[i]
        ni = Na[i]
        sf = cluster_sum[c_from]
        nf = cluster_norm[c_from]
        cf = cluster_count[c_from]
        new_sum_from = sf - Xi
        new_sse_from = (nf - ni) - float(np.dot(new_sum_from, new_sum_from)) / (cf - 1)
        old_sse_from = nf - float(np.dot(sf, sf)) / cf
        delta_from = new_sse_from - old_sse_from
        st = cluster_sum[c_to]
        nt = cluster_norm[c_to]
        ct = cluster_count[c_to]
        new_sum_to = st + Xi
        new_sse_to = (nt + ni) - float(np.dot(new_sum_to, new_sum_to)) / (ct + 1)
        old_sse_to = nt - float(np.dot(st, st)) / ct
        delta = delta_from + (new_sse_to - old_sse_to)
        if delta < -1e-5:
            cluster_sum[c_from] = new_sum_from
            cluster_norm[c_from] = nf - ni
            cluster_count[c_from] = cf - 1
            cluster_sum[c_to] = new_sum_to
            cluster_norm[c_to] = nt + ni
            cluster_count[c_to] = ct + 1
            clusters[c_from].discard(i)
            clusters[c_to].add(i)
            labels[i] = c_to
            total_sse += delta
            return True
        return False

    def apply_swap(i, j, c_i, c_j):
        nonlocal total_sse
        Xi = Xa[i]
        ni = Na[i]
        Xj = Xa[j]
        nj = Na[j]
        si = cluster_sum[c_i]
        ni_norm = cluster_norm[c_i]
        ci = cluster_count[c_i]
        sj = cluster_sum[c_j]
        nj_norm = cluster_norm[c_j]
        cj = cluster_count[c_j]
        old_sse_i = ni_norm - float(np.dot(si, si)) / ci
        old_sse_j = nj_norm - float(np.dot(sj, sj)) / cj
        new_sum_i = si - Xi + Xj
        new_sum_j = sj - Xj + Xi
        new_sse_i = (ni_norm - ni + nj) - float(np.dot(new_sum_i, new_sum_i)) / ci
        new_sse_j = (nj_norm - nj + ni) - float(np.dot(new_sum_j, new_sum_j)) / cj
        delta = (new_sse_i + new_sse_j) - (old_sse_i + old_sse_j)
        if delta < -1e-5:
            cluster_sum[c_i] = new_sum_i
            cluster_norm[c_i] = ni_norm - ni + nj
            cluster_count[c_i] = ci
            cluster_sum[c_j] = new_sum_j
            cluster_norm[c_j] = nj_norm - nj + ni
            cluster_count[c_j] = cj
            clusters[c_i].discard(i)
            clusters[c_i].add(j)
            clusters[c_j].discard(j)
            clusters[c_j].add(i)
            labels[i] = c_j
            labels[j] = c_i
            total_sse += delta
            return True
        return False

    improved = True
    max_passes = 10
    for _ in range(max_passes):
        if not improved:
            break
        improved = False

        # Relocations (moves)
        for i in range(n):
            c_from = int(labels[i])
            if cluster_count[c_from] <= k:
                continue
            nbs = top15[i]
            cand_clusters = []
            seen = set()
            for nb in nbs.tolist():
                c_to = int(labels[nb])
                if c_to != c_from and c_to not in seen:
                    seen.add(c_to)
                    cand_clusters.append(c_to)
            if not cand_clusters:
                continue
            Xi = Xa[i]
            ni = Na[i]
            sf = cluster_sum[c_from]
            nf = cluster_norm[c_from]
            cf = cluster_count[c_from]
            delta_from = ((nf - ni) - float(np.dot(sf - Xi, sf - Xi)) / (cf - 1)) - \
                         (nf - float(np.dot(sf, sf)) / cf)
            ct_arr = np.array([cluster_count[c] for c in cand_clusters])
            st_arr = np.stack([cluster_sum[c] for c in cand_clusters])
            nt_arr = np.array([cluster_norm[c] for c in cand_clusters])
            new_sum_to = st_arr + Xi
            new_sse_to = (nt_arr + ni) - np.einsum('md,md->m', new_sum_to, new_sum_to) / (ct_arr + 1)
            old_sse_to = nt_arr - np.einsum('md,md->m', st_arr, st_arr) / ct_arr
            deltas = delta_from + (new_sse_to - old_sse_to)
            best_idx = int(np.argmin(deltas))
            if deltas[best_idx] < -1e-5:
                apply_relocation(i, c_from, cand_clusters[best_idx])
                improved = True

        # Swaps (first improvement, as in the original)
        for i in range(n):
            c_i = int(labels[i])
            nbs = top15[i]
            for nb in nbs.tolist():
                j = int(nb)
                c_j = int(labels[j])
                if c_i == c_j:
                    continue
                if apply_swap(i, j, c_i, c_j):
                    improved = True
                    break

    return total_sse, labels

def main():
    parser = argparse.ArgumentParser(
        description="LB08: Compute advanced strict lower bounds and refined heuristic upper bounds for microaggregation."
    )
    parser.add_argument("--csv", type=str, required=True, help="Path to the input CSV file")
    parser.add_argument("-k", type=int, required=True, help="Anonymity parameter (minimum cluster size)")
    parser.add_argument("--attributes", type=str, default=None,
                        help="Comma-separated attribute names or 0-based column indices to use. "
                             "If not specified, all numerical attributes are used.")
    parser.add_argument("--m-factor", type=int, default=3,
                        help="Controls the neighborhood size for local search optimization (default: 3).")
    parser.add_argument("--cg-iters", type=int, default=200,
                        help="Maximum column generation iterations (default: 200).")
    parser.add_argument("--bnb-max-nodes", type=int, default=25000000,
                        help="Maximum B&B nodes per exact pricing call (default: 25,000,000).")
    parser.add_argument("--no-exact-pricing", action="store_true",
                        help="Disable exact nested-prefix B&B certification (analytic bounds only).")
    parser.add_argument("--seed-labels", type=str, default=None,
                        help="Optional path to feasible labels (.npy or .csv) whose clusters seed the RMP pool.")
    parser.add_argument("--solver", type=str, choices=["scipy", "cplex"], default="scipy",
                        help="LP solver for the RMP. 'scipy' (HiGHS, free, default) or 'cplex' (opt-in, "
                             "requires a license). The reported lower bound is identical either way.")
    parser.add_argument("--formulation", type=str, choices=["covering", "partitioning"], default="covering",
                        help="Master LP formulation: 'covering' (sum y_j >= 1, lambda >= 0; default) "
                             "or 'partitioning' (sum y_j == 1, free lambda; tighter for small k).")
    parser.add_argument("--pricing-time", type=int, default=10,
                        help="Time limit in seconds for CPLEX pricing subproblems (default: 10).")
    parser.add_argument("--time-limit", type=int, default=600,
                        help="Hard wall-clock cap (seconds) for the entire LB computation; "
                             "returns the best valid LB found so far on overrun.")
    parser.add_argument("--compute-upper-bound", action="store_true",
                        help="Also compute the (expensive) heuristic upper bound via HM DP + local "
                             "search refinement and the CPLEX ILP over the pool. Off by default: only "
                             "the lower bound is needed and this does not affect the reported LB.")
    parser.add_argument("--ordering", type=str, choices=["none", "npn"], default="npn",
                        help="Ordering method for the Hansen-Mukherjee DP upper bound: "
                             "'none' (original order) or 'npn' (Hamiltonian path via Nearest Point Next).")
    parser.add_argument("--json", action="store_true",
                        help="Emit a single JSON line with the consolidated lower bound "
                             "(lower_bound_sse, lower_bound_il) for machine parsing by run_experiment44.py.")
    args = parser.parse_args()
    
    df_raw = load_dataset(args.csv)
    df_clean, selected_cols, missing_report = select_and_clean_attributes(df_raw, args.attributes)
    
    n = len(df_clean)
    
    if args.k < 2 or args.k > n:
        print(f"Error: Anonymity parameter k must satisfy 2 <= k <= n. Got k={args.k}, while n={n}.", file=sys.stderr)
        sys.exit(1)
        
    df_scaled, means, stds, zero_std_cols = standardize_data(df_clean, selected_cols)
    
    active_cols = [c for c in selected_cols if c not in zero_std_cols]
    d = len(active_cols)
    
    if d == 0:
        print("Error: No attributes remaining after removing zero standard deviation columns.", file=sys.stderr)
        sys.exit(1)
        
    X = df_scaled[active_cols].to_numpy()
    
    init_fast_sse(X)
    sst = np.sum(X ** 2)
    
    use_cplex = False
    if args.solver == "cplex":
        if not HAS_CPLEX:
            print("Error: CPLEX or docplex is not installed in the python environment, but --solver cplex was specified.", file=sys.stderr)
            sys.exit(1)
        use_cplex = True
        
    solver_mode_str = "CPLEX (Commercial)" if use_cplex else "SciPy (Open-Source fallback)"
    
    print("=" * 80)
    print("ADVANCED MICROAGGREGATION STRICT LOWER & UPPER BOUNDS (LB08)")
    print("=" * 80)
    print(f"Dataset File:                   {args.csv}")
    print(f"Number of records (n):          {n}")
    print(f"Number of active attributes (d): {d}")
    print(f"Anonymity parameter (k):        {args.k}")
    print(f"Solver Mode Selected:           {solver_mode_str}")
    print(f"Local neighborhood factor (m):  {args.m_factor} * {args.k} = {min(n - 1, args.m_factor * args.k)}")
    print(f"{missing_report}")
    if zero_std_cols:
        print(f"Removed zero-variance column(s): {zero_std_cols}")
    print("-" * 80)
    
    # ------------------------------------------------------------------
    # LOWER BOUND (what we actually report).
    # The expensive heuristic UPPER bound (HM DP + local-search refinement
    # + CPLEX ILP over the pool) is NOT needed for a valid lower bound and
    # is skipped unless --compute-upper-bound is given.
    # ------------------------------------------------------------------
    refined_sse = None
    if args.compute_upper_bound:
        print(f"Computing heuristic upper bound via Hansen-Mukherjee DP (ordering: {args.ordering})...")
        start_npn_dp = time.time()
        npn_dp_sse, initial_labels = run_dp_microaggregation(X, args.k, ordering=args.ordering)
        elapsed_npn_dp = time.time() - start_npn_dp
        npn_dp_il = (npn_dp_sse / sst) * 100.0 if sst > 0 else 0.0
        print(f"  HM DP Heuristic Upper Bound SSE: {npn_dp_sse:.8f} (IL: {npn_dp_il:.8f}%, solved in {elapsed_npn_dp:.3f}s)")
        print("-" * 80)
        print("Refining the DP partition using Local Search (relocations and swaps)...")
        start_refine = time.time()
        refined_sse, refined_labels = refine_partition_local_search(X, initial_labels, args.k)
        elapsed_refine = time.time() - start_refine
        refined_il = (refined_sse / sst) * 100.0 if sst > 0 else 0.0
        print(f"  Refined Heuristic Upper Bound SSE: {refined_sse:.8f} (IL: {refined_il:.8f}%, solved in {elapsed_refine:.3f}s)")
        print("-" * 80)

    # Tightest VALID lower bound = max of independent valid LBs:
    #   * CG LP-relaxation bound (no expensive exact CPLEX MIQP pricing),
    #   * Independent-Dimension LB (IDLB),
    #   * k-NN LB.
    # Exact CPLEX pricing is omitted: the RMP LP objective and the cheap
    # Lagrangian dual bound (from heuristic pricing duals) are already valid
    # lower bounds and capture essentially all the tightness.
    extra_seed_cols = []
    if args.seed_labels and os.path.exists(args.seed_labels):
        try:
            if args.seed_labels.endswith(".npy"):
                seed_lbls = np.load(args.seed_labels).astype(int).flatten()
            else:
                df_lbl = pd.read_csv(args.seed_labels)
                col_lbl = "cluster" if "cluster" in df_lbl.columns else df_lbl.columns[-1]
                seed_lbls = df_lbl[col_lbl].to_numpy(dtype=int).flatten()
            if len(seed_lbls) == n:
                for cid in np.unique(seed_lbls):
                    idx = [int(x) for x in np.where(seed_lbls == cid)[0]]
                    if args.k <= len(idx) <= 2 * args.k - 1:
                        extra_seed_cols.append({
                            "anchor": idx[0],
                            "indices": sorted(idx),
                            "sse": fast_group_sse(idx),
                        })
                print(f"Loaded {len(extra_seed_cols)} incumbent seed columns from {args.seed_labels}.")
        except Exception as e:
            print(f"Warning: could not load --seed-labels {args.seed_labels}: {e}")

    print("Computing certified lower bound (Exact B&B CG + IDLB + k-NN)...")
    start_lb = time.time()
    cert_meta = {}
    tightest_sse_lb, pool = compute_best_lower_bound(
        X,
        args.k,
        m_factor=args.m_factor,
        use_cplex=use_cplex,
        pricing_timelimit=args.pricing_time,
        cg_iters=args.cg_iters,
        exact_pricing=(not args.no_exact_pricing),
        time_limit=args.time_limit,
        bnb_max_nodes=args.bnb_max_nodes,
        extra_seed_columns=extra_seed_cols,
        cert_out=cert_meta,
        formulation=args.formulation,
    )
    elapsed_lb = time.time() - start_lb
    tightest_il_lb = (tightest_sse_lb / sst) * 100.0 if sst > 0 else 0.0
    print(f"  TIGHTEST CERTIFIED LOWER BOUND SSE: {tightest_sse_lb:.8f} (IL: {tightest_il_lb:.8f}%, source={cert_meta.get('bound_source')}, solved in {elapsed_lb:.3f}s)")
    print("-" * 80)

    # Optional diagnostic only (does not affect the reported LB)
    ilp_sse = None
    ilp_il = None
    if args.compute_upper_bound and use_cplex:
        print("Solving Integer Linear Program (ILP) over the Column Pool using CPLEX...")
        start_ilp = time.time()
        ilp_sse = solve_ilp_cplex(pool, n, upper_bound_sse=refined_sse)
        elapsed_ilp = time.time() - start_ilp
        if ilp_sse is not None:
            ilp_il = (ilp_sse / sst) * 100.0 if sst > 0 else 0.0
            print(f"  ILP Solution SSE: {ilp_sse:.8f} (IL: {ilp_il:.8f}%, solved in {elapsed_ilp:.3f}s)")
        else:
            print("  ILP Solver could not find a solution below the cutoff upper bound.")
        print("-" * 80)

    # Consolidated Tightest Lower Bound (all components are valid LBs -> no cap needed)
    tightest_il_lb = (tightest_sse_lb / sst) * 100.0 if sst > 0 else 0.0

    print("-" * 80)
    print(f"  CONSOLIDATED TIGHTEST MATHEMATICAL LOWER BOUND:")
    print(f"     SSE Lower Bound: {tightest_sse_lb:.8f} | Info Loss LB: {tightest_il_lb:.8f}%")
    print("-" * 80)

    if refined_sse is not None:
        print(f"  6. Best Heuristic Upper Bound:")
        print(f"     SSE Upper Bound: {refined_sse:.8f} | Info Loss UB: {refined_il:.8f}%")

    if ilp_il is not None and ilp_sse is not None:
        print("-" * 80)
        print(f"  7. CPLEX ILP Upper Bound (Optimal partition over Column Pool):")
        print(f"     SSE Upper Bound: {ilp_sse:.8f} | Info Loss UB: {ilp_il:.8f}%")
        print(f"     (MIP optimality gap relative to Consolidated LB: {abs(ilp_sse - tightest_sse_lb)/ilp_sse*100.0:.2f}%)")
        
    print("=" * 80)

    if args.json:
        _knn_sse = float(cert_meta.get("knn_lb_sse", compute_knn_lb(X, args.k)))
        _idlb_sse = float(cert_meta.get("idlb_sse", compute_idlb(X, args.k)))
        _cg_sse = float(cert_meta.get("cg_certified_lb_sse", 0.0))
        sys.stdout.write(json.dumps({
            "dataset": os.path.basename(args.csv),
            "n": int(n),
            "d": int(X.shape[1]),
            "k": int(args.k),
            "sst": float(sst),
            "lower_bound_sse": float(tightest_sse_lb),
            "lower_bound_il": float(tightest_il_lb),
            "bound_source": str(cert_meta.get("bound_source", "analytic")),
            "cg_status": str(cert_meta.get("cg_status", "uncertified")),
            "cg_certified_lb_sse": _cg_sse,
            "cg_certified_lb_il": float(_cg_sse / sst * 100.0) if sst > 0 else 0.0,
            "cg_tau": cert_meta.get("cg_tau"),
            "cg_dual_sum": float(cert_meta.get("cg_dual_sum", 0.0)),
            "cg_rmp_obj": float(cert_meta.get("cg_rmp_obj", 0.0)),
            "cg_pool_dual_min_rc": float(cert_meta.get("cg_pool_dual_min_rc", 0.0)),
            "cg_safety_margin_sse": float(cert_meta.get("cg_safety_margin_sse", 0.0)),
            "cg_iters": int(cert_meta.get("cg_iters", 0)),
            "cg_pool_size": int(cert_meta.get("cg_pool_size", len(pool) if pool is not None else 0)),
            "cg_bnb_nodes": int(cert_meta.get("cg_bnb_nodes", 0)),
            "exact_pricing_used": bool(cert_meta.get("exact_pricing_used", False)),
            "knn_lb_sse": _knn_sse,
            "knn_lb_il": float(_knn_sse / sst * 100.0) if sst > 0 else 0.0,
            "idlb_sse": _idlb_sse,
            "idlb_il": float(_idlb_sse / sst * 100.0) if sst > 0 else 0.0,
            "elapsed_s": float(elapsed_lb),
        }) + "\n")
        sys.stdout.flush()

if __name__ == "__main__":
    main()
