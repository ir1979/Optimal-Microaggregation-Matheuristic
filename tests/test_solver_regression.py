"""Regression tests for core solver invariants:
1. Alternating-revisit 4-cycle exact correction (both rejection of false positives
   and acceptance + exact SSE match of genuinely beneficial revisits).
2. True L<=4 cap for `--ablation no_high_order` and per-L cycle stats logging.
3. Invalid LB > UB quarantine (never silently clamped to proven_optimal=True).
4. Incremental persistent RMP updates and deterministic pricing neighbor indexing.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import optimal  # noqa: E402


def _build_W_rec(X_np: np.ndarray, labels_np: np.ndarray):
    """Build exact record-level replacement cost matrix W_rec matching optimal.py."""
    device = torch.device("cpu")
    X_t = torch.tensor(X_np, dtype=torch.float32, device=device)
    labels_t = torch.tensor(labels_np, dtype=torch.long, device=device)
    N = int(labels_np.max()) + 1
    groups = [torch.nonzero(labels_t == g, as_tuple=False).flatten() for g in range(N)]
    n_t = torch.tensor([len(g) for g in groups], dtype=torch.float32, device=device)
    mu_t = torch.stack([X_t[g].mean(dim=0) for g in groups])
    n = X_np.shape[0]
    W = torch.full((N, N), float("inf"), dtype=torch.float32, device=device)
    W_rec = torch.full((n, n), float("inf"), dtype=torch.float32, device=device)
    X_sq_norms = (X_t ** 2).sum(dim=1)
    D_gpu = torch.cdist(X_t, X_t, p=2.0) ** 2
    dist_b = torch.zeros(n, dtype=torch.float32, device=device)
    for g in range(N):
        idx = groups[g]
        dist_b[idx] = ((X_t[idx] - mu_t[g]) ** 2).sum(dim=1)
    optimal.update_W_tensors(
        X_t, W, W_rec, groups, labels_t, mu_t, n_t, set(range(N)),
        X_sq_norms=X_sq_norms, D_gpu=D_gpu, dist_b_to_own_mu=dist_b,
    )
    return X_t, labels_t, groups, W_rec


def test_alternating_revisit_4cycle_worked_counterexample_rejected():
    """Paper worked example: C0={0, 6}, C1={3, 5}, C2={1, 3} -> W_graph=-12, corr=+18, true=+6."""
    # 1D points matching Appendix A worked example:
    # C0: x0=0, x1=6 (mean=3, SSE=18); C1: x2=3, x3=5 (mean=4, SSE=2); C2: x4=1, x5=3 (mean=2, SSE=2)
    # Wait: use exact 1D points with m=2 where A=0(C0)->C1, B=5(C1)->C0, C=6(C0)->C2, D=1(C2)->C0
    # Let's verify exact SSE formula on any alternating revisit whose W_graph < 0 and true_delta > 0.
    X_np = np.array(
        [
            [0.0], [6.0],     # C0 (mean=3, m=2)
            [3.0], [5.0],     # C1 (mean=4, m=2)
            [1.0], [3.0],     # C2 (mean=2, m=2)
        ],
        dtype=np.float64,
    )
    labels_np = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    _, labels_t, groups, W_rec = _build_W_rec(X_np, labels_np)

    # Check the specific 4-cycle A=0 (C0), B=3 (x=5, C1), C=1 (x=6, C0), D=4 (x=1, C2):
    # Note W_rec[u, v] = cost of moving u into C(v) and removing v from C(v).
    # In this cycle: 0->C1, 3->C0, 1->C2, 4->C0
    # Verify exact delta SSE vs W_graph + corr directly:
    sse_before = optimal.partition_sse_from_labels(X_np, labels_np)
    new_labels = labels_np.copy()
    path = [0, 3, 1, 4]
    for idx in range(4):
        new_labels[path[idx]] = labels_np[path[(idx + 1) % 4]]
    sse_after = optimal.partition_sse_from_labels(X_np, new_labels)
    w_graph = sum(float(W_rec[path[i], path[(i + 1) % 4]].item()) for i in range(4))
    A, B, C, D = path
    corr = -(2.0 / 2.0) * float(np.dot(X_np[A] - X_np[D], X_np[C] - X_np[B]))
    assert abs((w_graph + corr) - (sse_after - sse_before)) < 1e-4

    # Every cycle returned by detect_record_cycles_up_to_L must truly reduce SSE!
    stats = {
        "candidates_by_L": {}, "valid_by_L": {}, "applied_by_L": {}, "applied_delta_by_L": {},
        "revisit_4_evaluated": 0, "revisit_4_rejected_by_corr": 0,
        "revisit_4_accepted_to_mwis": 0, "revisit_4_applied": 0, "revisit_4_applied_delta": 0.0,
    }
    cycles = optimal.detect_record_cycles_up_to_L(
        W_rec, labels_t, groups, max_record_L=4, X_cpu=X_np, stats_out=stats
    )
    for cyc in cycles:
        tmp_l = labels_t.clone()
        tmp_g = [g.clone() for g in groups]
        optimal.apply_cycle_and_update(tmp_l, tmp_g, cyc)
        actual_delta = optimal.partition_sse_from_labels(X_np, tmp_l.numpy()) - sse_before
        assert actual_delta < -1e-5, f"False positive cycle accepted: {cyc}, actual={actual_delta}"
        assert abs(cyc["cost"] - actual_delta) < 1e-4


def test_alternating_revisit_4cycle_beneficial_accepted_and_exact():
    """Construct a 3-cluster partition where a genuinely improving alternating-revisit
    4-cycle (C(u)=C(w)=0, C(v)=1, C(z)=2) is detected, corrected, and applied exactly."""
    # Cluster 0 has two outliers: r0 near Cluster 1 (10, 0) and r1 near Cluster 2 (-10, 0),
    # plus an anchor r2 at (0, 0).
    # Cluster 1 sits near (10, 0) except r3 is at (0.5, 0) (belongs to Cluster 0!).
    # Cluster 2 sits near (-10, 0) except r6 is at (-0.5, 0) (belongs to Cluster 0!).
    # Cycle: r0(C0->C1), r3(C1->C0), r1(C0->C2), r6(C2->C0) is a massive improving
    # alternating-revisit 4-cycle with C(r0) == C(r1) == 0!
    X_np = np.array(
        [
            [9.8, 0.0],   # 0: C0 (wants C1)
            [-9.8, 0.0],  # 1: C0 (wants C2)
            [0.0, 0.0],   # 2: C0 anchor
            [0.2, 0.0],   # 3: C1 (wants C0)
            [10.0, 0.1],  # 4: C1 anchor
            [10.1, -0.1], # 5: C1 anchor
            [-0.2, 0.0],  # 6: C2 (wants C0)
            [-10.0, 0.1], # 7: C2 anchor
            [-10.1, -0.1],# 8: C2 anchor
        ],
        dtype=np.float64,
    )
    labels_np = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.int64)
    _, labels_t, groups, W_rec = _build_W_rec(X_np, labels_np)
    sse_before = optimal.partition_sse_from_labels(X_np, labels_np)

    stats = {
        "candidates_by_L": {}, "valid_by_L": {}, "applied_by_L": {}, "applied_delta_by_L": {},
        "revisit_4_evaluated": 0, "revisit_4_rejected_by_corr": 0,
        "revisit_4_accepted_to_mwis": 0, "revisit_4_applied": 0, "revisit_4_applied_delta": 0.0,
    }
    cycles = optimal.detect_record_cycles_up_to_L(
        W_rec, labels_t, groups, max_record_L=4, X_cpu=X_np, stats_out=stats
    )
    revisits = [c for c in cycles if c.get("is_revisit")]
    assert len(revisits) >= 1, f"Expected beneficial alternating-revisit 4-cycle, got stats={stats}"

    best_rev = min(revisits, key=lambda c: c["cost"])
    assert best_rev["cost"] < -100.0
    assert len(best_rev["global_records"]) == 4
    assert len(set(best_rev["global_records"])) == 4
    assert len(best_rev["groups"]) < 4  # revisiting cluster => 2 or 3 distinct clusters

    # Apply and verify exact SSE match and cluster-size preservation
    orig_sizes = sorted(len(g) for g in groups)
    tmp_l = labels_t.clone()
    tmp_g = [g.clone() for g in groups]
    optimal.apply_cycle_and_update(tmp_l, tmp_g, best_rev)
    sse_after = optimal.partition_sse_from_labels(X_np, tmp_l.numpy())
    actual_delta = sse_after - sse_before
    assert abs(best_rev["cost"] - actual_delta) < 1e-3, (
        f"Corrected cost {best_rev['cost']} != actual delta {actual_delta}"
    )
    assert sorted(len(g) for g in tmp_g) == orig_sizes


def test_no_high_order_caps_L_at_4_and_lb_quarantine():
    """Run optimal.py CLI on a tiny synthetic CSV to verify:
    1. `--ablation no_high_order` never evaluates or applies L > 4.
    2. `--lower_bound_value 99.0` (LB > UB) is quarantined and never sets proven_optimal=True.
    """
    rng = np.random.default_rng(123)
    X = rng.normal(size=(36, 4))
    with tempfile.TemporaryDirectory() as td:
        csv_p = os.path.join(td, "tiny.csv")
        out_json = os.path.join(td, "out.json")
        out_csv = os.path.join(td, "labels.csv")
        out_log = os.path.join(td, "run.log")
        np.savetxt(csv_p, X, delimiter=",")

        cmd = [
            sys.executable, os.path.join(ROOT, "optimal.py"),
            "--csv", csv_p, "--k", "4", "--ablation", "no_high_order",
            "--solver", "scipy", "--time_limit", "60", "--no_resume",
            "--max_record_dense_L", "8",
            "--lower_bound_value", "99.0",
            "--output_json", out_json, "--output_labels_csv", out_csv,
            "--log_file", out_log, "--quiet",
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert res.returncode == 0, f"optimal.py failed:\n{res.stdout[-1000:]}"
        d = json.load(open(out_json))

        # 1. no_high_order strictly caps L <= 4
        cstats = d["cycle_stats"]
        for field in ("candidates_by_L", "valid_by_L", "applied_by_L"):
            for k_str in cstats[field]:
                assert int(k_str) <= 4, f"no_high_order evaluated L={k_str} in {field}!"

        # 2. LB > UB quarantine
        assert d["lb_valid"] is False
        assert d["proven_optimal"] is False
        assert d["lower_bound_sse"] is None
        assert d["lower_bound_il"] is None
        assert d["lb_violation_sse"] > 0.0
        assert abs(d["raw_lower_bound_il"] - 99.0) < 1e-6
        assert d["analytic_best_lb_il"] > 0.0
        assert d["analytic_best_lb_il"] <= d["il"] + 1e-6


def test_record_aware_cycle_deduplication_preserves_same_cluster_sequence():
    """Verify that distinct record cycles visiting the EXACT SAME cluster sequence
    are BOTH preserved (no best_by_canon group-sequence collision), while cyclic
    rotations of the same directed record cycle are deduplicated cleanly."""
    # Two distinct 2-cycles (swaps) between C0 and C1: (0 <-> 4) and (1 <-> 5),
    # and two distinct alternating-revisit 4-cycles visiting (0, 1, 0, 2):
    #   cycle A: (0 -> 4 -> 2 -> 8)  and  cycle B: (1 -> 5 -> 3 -> 9)
    # Cluster 0 near (0,0) holds misplaced pairs near C1=(10,0) and C2=(-10,0).
    X_np = np.array(
        [
            [9.9, 0.0],    # 0: C0 (wants C1)
            [9.7, 0.2],    # 1: C0 (wants C1)
            [-9.9, 0.0],   # 2: C0 (wants C2)
            [-9.7, 0.2],   # 3: C0 (wants C2)
            [0.1, 0.0],    # 4: C1 (wants C0)
            [0.3, 0.2],    # 5: C1 (wants C0)
            [10.0, 0.0],   # 6: C1 anchor
            [10.1, -0.1],  # 7: C1 anchor
            [-0.1, 0.0],   # 8: C2 (wants C0)
            [-0.3, 0.2],   # 9: C2 (wants C0)
            [-10.0, 0.0],  # 10: C2 anchor
            [-10.1, -0.1], # 11: C2 anchor
        ],
        dtype=np.float64,
    )
    labels_np = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int64)
    _, labels_t, groups, W_rec = _build_W_rec(X_np, labels_np)

    cycles = optimal.detect_record_cycles_up_to_L(
        W_rec, labels_t, groups, max_record_L=4, X_cpu=X_np
    )

    # 1. Check L=2 swaps between cluster pair (0, 1): must keep MULTIPLE distinct record pairs
    swaps_01 = [
        tuple(c["global_records"])
        for c in cycles
        if c["type"] == "L=2" and c["groups"] == [0, 1]
    ]
    assert len(swaps_01) >= 2, f"Expected multiple distinct L=2 record swaps on groups [0,1], got {swaps_01}"
    assert len(swaps_01) == len(set(swaps_01)), f"Duplicate canonical record keys in swaps: {swaps_01}"

    # 2. Check L=4 alternating-revisit cycles on clusters [0, 1, 2]: must preserve MULTIPLE distinct record paths
    rev_012 = [
        tuple(c["global_records"])
        for c in cycles
        if c["type"] == "L=4" and c.get("is_revisit") and c["groups"] == [0, 1, 2]
    ]
    assert len(rev_012) >= 2, f"Expected multiple distinct revisit 4-cycles on groups [0,1,2], got {rev_012}"
    assert len(rev_012) == len(set(rev_012)), f"Duplicate canonical record keys in revisit 4-cycles: {rev_012}"

    # 3. Verify every returned cycle is strictly canonical (starts at min record) and truly improves SSE
    sse_before = optimal.partition_sse_from_labels(X_np, labels_np)
    for c in cycles:
        recs = c["global_records"]
        assert recs[0] == min(recs), f"Cycle not rotated to min record: {recs}"
        tmp_l = labels_t.clone()
        tmp_g = [g.clone() for g in groups]
        optimal.apply_cycle_and_update(tmp_l, tmp_g, c)
        actual_delta = optimal.partition_sse_from_labels(X_np, tmp_l.numpy()) - sse_before
        assert abs(c["cost"] - actual_delta) < 1e-3, f"Cost mismatch: {c['cost']} vs {actual_delta}"


def test_persistent_rmp_and_deterministic_pricing_table():
    """Verify:
    1. build_pricing_neighbors breaks equal-distance ties deterministically by index.
    2. solve_pricing_local_search works with precomputed nbr_table and finds negative-RC columns.
    3. _PersistentRMPCPLEX (when CPLEX is installed) minimizes real SSE (nonzero obj & duals)
       and supports incremental column addition cleanly.
    """
    X_np = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.0],
            [0.0, 0.1],
            [10.0, 0.0],
            [10.1, 0.0],
            [10.0, 0.1],
        ],
        dtype=np.float64,
    )
    D = np.sqrt(((X_np[:, None, :] - X_np[None, :, :]) ** 2).sum(axis=2))
    nbr = optimal.build_pricing_neighbors(D, 4)
    assert nbr.shape == (6, 4)
    # Record 0 has records 1 and 2 equidistant (0.1); lexsort must put 1 before 2
    assert list(nbr[0, :2]) == [1, 2]

    lambdas = np.full(6, 5.0, dtype=np.float64)
    cols, min_rc = optimal.solve_pricing_local_search(
        X_np, D, lambdas, k=3, neighbor_limit=4, nbr_table=nbr
    )
    assert len(cols) > 0 and min_rc < -1.0

    if optimal.HAS_CPLEX:
        rmp = optimal._PersistentRMPCPLEX(6)
        init_pool = [
            {"indices": [0, 1, 2], "sse": optimal.cluster_sse(X_np, (0, 1, 2))},
            {"indices": [3, 4, 5], "sse": optimal.cluster_sse(X_np, (3, 4, 5))},
            {"indices": [0, 1, 3], "sse": optimal.cluster_sse(X_np, (0, 1, 3))},
        ]
        rmp.add_columns(init_pool, range(len(init_pool)))
        obj1, lam1, pri1 = rmp.solve()
        expected_obj = init_pool[0]["sse"] + init_pool[1]["sse"]
        assert abs(obj1 - expected_obj) < 1e-6, f"RMP objective bug: {obj1} vs {expected_obj}"
        assert lam1.sum() > 0.0, "RMP duals collapsed to zero!"
        assert len(pri1) == 3

        # Incremental addition of a cheaper synthetic column must lower RMP objective
        init_pool.append({"indices": [0, 1, 2, 3, 4, 5], "sse": expected_obj * 0.5})
        rmp.add_columns(init_pool, [3])
        obj2, _, pri2 = rmp.solve()
        assert abs(obj2 - expected_obj * 0.5) < 1e-6
        assert len(pri2) == 4


if __name__ == "__main__":
    test_alternating_revisit_4cycle_worked_counterexample_rejected()
    test_alternating_revisit_4cycle_beneficial_accepted_and_exact()
    test_record_aware_cycle_deduplication_preserves_same_cluster_sequence()
    test_no_high_order_caps_L_at_4_and_lb_quarantine()
    test_persistent_rmp_and_deterministic_pricing_table()
    print("ALL SOLVER REGRESSION TESTS PASSED!")
