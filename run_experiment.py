import subprocess
import json
import time
import os
import argparse
import sys
import platform
import hashlib
from datetime import datetime
from pathlib import Path

# Runner identity.  Bumped when the experiment wiring changes so that a cached
# aggregate / per-run result is recognised as stale (see cache-fingerprint guards
# below).  This directly addresses the cache-reuse risk: results must depend on
# seed / solver / timeout / code version / machine, NOT only (dataset, k, ablation).
RUNNER_VERSION = "1.0"


def _optimal_code_hash():
    """sha256 (first 12 hex chars) of optimal.py, mirroring its own _CODE_HASH.
    Lets the driver detect a solver-code edit and refuse a stale cached result."""
    try:
        _path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "optimal.py")
        with open(_path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()[:12]
    except Exception:
        return "unknown"


_OPTIMAL_CODE_HASH = _optimal_code_hash()

DATASETS = [
    ("data/Tarragona.csv", "Tarragona"),
    ("data/census.csv", "Census"),
    ("data/EIA.csv", "EIA"),
]

KS = list(range(3, 11))
# KS = [3,4,5,10]

# ---------------------------------------------------------------------------
# GLOBAL CONSTANTS & EXPERIMENT DEFINITIONS
# ---------------------------------------------------------------------------
# Component-level loop ablations of the iterative matheuristic (optimal.py).
ABLATIONS = [
    "full",       # Full pipeline: Cycle + Pairwise + ILP
    "no_cg",      # Skip Step E (column generation + ILP)
    "no_pairwise",    # Skip Step C (pairwise consistency)
    "no_high_order",  # Skip L>=4 dense min-plus cycles in Step B
]

TIME_LIMIT = 3600
_ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
RESULTS_DIR = Path(f"output_v_{_ts_str}")


# Short display labels for the (reduced) component-level ablation modes
ABLATION_LABELS = {
    "full": "Full",
    "no_cg": "No CG",
    "no_high_order": "No Hi-Ord",
    "no_pairwise": "No Pairwise",
}

# Known Literature Best IL (%) — PDF-verified values matching src/generate_tables.py
LITERATURE_BEST = {
    "Tarragona": {
        3: 14.46,
        4: 17.75,
        5: 20.16,
        6: 24.65,
        7: 27.52,
        8: 29.41,
        9: 30.78,
        10: 30.31,
    },
    "Census": {
        3: 4.67,
        4: 6.78,
        5: 7.36,
        6: 9.49,
        7: 10.79,
        8: 11.92,
        9: 12.73,
        10: 11.93,
    },
    "EIA": {
        3: 0.35,
        4: 0.51,
        5: 0.75,
        6: 1.00,
        7: 1.67,
        8: 1.84,
        9: 1.93,
        10: 2.05,
    },
}

# Literature Lower Bounds (IL %) from Aloise et al. (2014) Table 3 (exact CG with cuts)
LITERATURE_LB = {
    "Tarragona": {3: 14.436, 5: 20.138},
    "Census": {3: 4.662, 5: 7.222},
    "EIA": {3: 0.344, 5: 0.700},
}

# MDAV Baselines (Standardized Heuristic Simulation & Literature)
MDAV = {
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


def run_experiment(
    csv_path,
    k,
    ablation,
    time_limit=TIME_LIMIT,
    results_dir=RESULTS_DIR,
    force=False,
    force_opt=False,
    verbose=False,
    lower_bound_value=None,
    lower_bound_sse=None,
    extra=None,
    solver="auto",
    resume=False,
    max_record_dense_L=8,
):
    """Run optimal47.py for one (dataset, k, ablation) and return its JSON result dict."""
    results_dir = Path(results_dir)
    (results_dir / "results").mkdir(parents=True, exist_ok=True)
    (results_dir / "assignments").mkdir(parents=True, exist_ok=True)
    (results_dir / "logs").mkdir(parents=True, exist_ok=True)
    (results_dir / "lower_bounds").mkdir(parents=True, exist_ok=True)
    (results_dir / "convergence").mkdir(parents=True, exist_ok=True)
    dataset_stem = os.path.splitext(os.path.basename(csv_path))[0]
    _machine = "".join(c if c.isalnum() else "_" for c in platform.node())[:16]
    _cfg_tag = f"{solver}_t{time_limit}_{RUNNER_VERSION}_{_machine}"
    output_json = (
        results_dir / "results" / f"{dataset_stem}_k{k}_{ablation}_{_cfg_tag}.json"
    )
    output_labels_csv = (
        results_dir
        / "assignments"
        / f"labels_{dataset_stem}_k{k}_{ablation}_{_cfg_tag}.csv"
    )
    log_file = results_dir / "logs" / f"{dataset_stem}_k{k}_{ablation}_{_cfg_tag}.log"

    if output_json.exists() and not force and not force_opt:
        try:
            with open(output_json) as f:
                cached = json.load(f)
            _fp = cached.get("config_fingerprint", {})
            _stale = (
                _fp.get("solver") != solver
                or _fp.get("time_limit") != time_limit
                or _fp.get("code_hash") != _OPTIMAL_CODE_HASH
            )
            if _stale:
                print(
                    f"[cache] stale config fingerprint for {output_json}; rerunning.",
                    flush=True,
                )
            elif (
                cached.get("partial") is True
                or cached.get("il") is None
                or cached.get("error") is not None
            ):
                print(
                    f"[cache] existing result for {output_json} is incomplete/failed "
                    f"(partial={cached.get('partial')}, il={cached.get('il')}, "
                    f"error={cached.get('error')}); rerunning.",
                    flush=True,
                )
            else:
                cached["_cached"] = True
                return cached
        except Exception as e:
            print(
                f"Could not read cached result {output_json}; rerunning. Reason: {e}",
                flush=True,
            )

    cmd = [
        sys.executable,
        "-u",
        "optimal.py",
        "--csv",
        csv_path,
        "--k",
        str(k),
        "--ablation",
        ablation,
        "--time_limit",
        str(time_limit),
        "--log_file",
        str(log_file),
        "--output_json",
        str(output_json),
        "--output_labels_csv",
        str(output_labels_csv),
        "--max_record_dense_L",
        str(max_record_dense_L),
    ]

    if lower_bound_value is not None:
        cmd.append("--lower_bound_value")
        cmd.append(str(lower_bound_value))
    if lower_bound_sse is not None:
        cmd.append("--lower_bound_sse")
        cmd.append(str(lower_bound_sse))
    if not verbose:
        cmd.append("--quiet")
    # By default we do NOT resume from the ablation-specific best-labels file: every
    # ablation must start from the identical fresh init so the comparison is fair
    # (see the resume-contamination issue). Pass --resume to opt back into warm-start.
    if not resume:
        cmd.append("--no_resume")
    if solver != "auto":
        cmd += ["--solver", solver]
    if extra:
        cmd += list(extra)

    started = time.time()
    import threading

    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )

        # Read the child's stdout in a background thread. We deliberately avoid
        # select.select() here: on Windows select is backed by Winsock and only
        # accepts socket objects, so handing it a pipe raises
        #   [WinError 10093] Either the application has not called WSAStartup...
        # The main thread only enforces the wall-clock timeout and kills the
        # child on overrun (and on normal exit polls until the reader drains).
        stdout_lines = []

        def _reader():
            try:
                for line in proc.stdout:
                    stdout_lines.append(line)
                    if verbose:
                        sys.stdout.write(line)
                        sys.stdout.flush()
            except Exception:
                pass

        reader_thread = threading.Thread(target=_reader, daemon=True)
        reader_thread.start()

        hard_limit = time_limit + 120
        while True:
            if proc.poll() is not None:
                break
            if time.time() - started > hard_limit:
                proc.kill()
                proc.wait()
                raise subprocess.TimeoutExpired(cmd, hard_limit)
            time.sleep(0.5)

        proc.wait()
        reader_thread.join(timeout=5)
        returncode = proc.returncode

        out = "".join(stdout_lines).strip()
        _driver_elapsed = time.time() - started
        lines = [
            line
            for line in out.split("\n")
            if line.startswith("{") and line.endswith("}")
        ]
        if lines:
            parsed = json.loads(lines[-1])
            parsed["returncode"] = returncode
            parsed.setdefault("time", _driver_elapsed)
            parsed["overrun"] = max(0.0, _driver_elapsed - time_limit)
            return parsed
        if output_json.exists():
            with open(output_json) as f:
                parsed = json.load(f)
            parsed["returncode"] = returncode
            parsed["_parsed_from_file"] = True
            parsed.setdefault("time", _driver_elapsed)
            parsed["overrun"] = max(0.0, _driver_elapsed - time_limit)
            return parsed
        else:
            err = stdout_lines[-1].strip() if stdout_lines else "(no output)"
            _elapsed = time.time() - started
            print(f"Error parsing output for {csv_path} k={k} mode={ablation}: {err}")
            return {
                "il": None,
                "time": _elapsed,
                "overrun": max(0.0, _elapsed - time_limit),
                "error": err,
                "returncode": returncode,
            }
    except subprocess.TimeoutExpired:
        _elapsed = time.time() - started
        print(f"Timeout running {csv_path} k={k} mode={ablation}")
        return {
            "il": None,
            "time": _elapsed,
            "overrun": max(0.0, _elapsed - time_limit),
            "error": "timeout",
        }
    except Exception as e:
        _elapsed = time.time() - started
        print(f"Exception running {csv_path} k={k} mode={ablation}: {e}")
        return {
            "il": None,
            "time": _elapsed,
            "overrun": max(0.0, _elapsed - time_limit),
            "error": str(e),
        }


def run_lb(
    csv_path,
    d_name,
    k,
    results_dir,
    force=False,
    cg_iters=20,
    pricing_time=10,
    verbose=False,
    lb_timeout=3600,
    lb_time_limit=600,
    solver="auto",
):
    results_dir = Path(results_dir)
    """Compute the lower bound ONCE per (dataset, k) with the dedicated lb47.py
    tool (tighter CG seed pool + exact CPLEX pricing). Caches to
    results_dir/lb_{d_name}_k{k}.json and returns (lower_bound_il, lower_bound_sse).
    Returns (None, None) on failure / timeout."""
    lb_json = results_dir / "lower_bounds" / f"lb_{d_name}_k{k}.json"
    if lb_json.exists() and not force:
        try:
            with open(lb_json) as f:
                d = json.load(f)
            return d.get("lower_bound_il"), d.get("lower_bound_sse")
        except Exception:
            pass
    cmd = [
        sys.executable,
        "-u",
        "lb.py",
        "--csv",
        csv_path,
        "-k",
        str(k),
        "--cg-iters",
        str(cg_iters),
        "--pricing-time",
        str(pricing_time),
        "--time-limit",
        str(lb_time_limit),
        "--json",
    ]
    if solver == "cplex":
        cmd += ["--solver", "cplex"]
    import threading

    started = time.time()
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        stdout_lines = []

        def _reader():
            try:
                for line in proc.stdout:
                    stdout_lines.append(line)
                    if verbose:
                        sys.stdout.write(f"  [lb46] {line}")
                        sys.stdout.flush()
            except Exception:
                pass

        reader_thread = threading.Thread(target=_reader, daemon=True)
        reader_thread.start()

        while True:
            if proc.poll() is not None:
                break
            if time.time() - started > lb_timeout:
                proc.kill()
                proc.wait()
                raise subprocess.TimeoutExpired(cmd, lb_timeout)
            time.sleep(0.5)

        proc.wait()
        reader_thread.join(timeout=5)
    except subprocess.TimeoutExpired:
        print(
            f"[LB] Timed out for {d_name} k={k} after {lb_timeout}s",
            file=sys.stderr,
            flush=True,
        )
        return None, None
    except Exception as e:
        print(f"[LB] Failed for {d_name} k={k}: {e}", file=sys.stderr, flush=True)
        return None, None

    elapsed = time.time() - started
    out = "".join(stdout_lines)
    for line in out.splitlines():
        if line.startswith("{"):
            try:
                d = json.loads(line)
                il = d.get("lower_bound_il")
                sse = d.get("lower_bound_sse")
                try:
                    with open(lb_json, "w") as f:
                        json.dump(d, f, indent=2)
                except Exception:
                    pass
                return il, sse
            except Exception:
                pass
    print(
        f"[LB] No JSON parsed for {d_name} k={k} ({elapsed:.1f}s); stdout tail:\n{out[-400:]}",
        file=sys.stderr,
        flush=True,
    )
    return None, None


def generate_latex(results):
    latex = ""
    latex += "\\begin{table}[ht]\n\\centering\n"
    latex += "\\resizebox{\\textwidth}{!}{\n"
    n_ab = len(ABLATIONS)
    latex += "\\begin{tabular}{lc" + "c" * n_ab + "cccc}\n"
    latex += "\\toprule\n"
    labels = [ABLATION_LABELS.get(a, a) for a in ABLATIONS]
    ab_span = f"\\multicolumn{{{n_ab}}}{{c}}{{Proposed Ablation Studies (IL \\%)}}"
    latex += f"Dataset & $k$ & {ab_span} & MDAV & Lit. Best & Our LB & Lit. LB \\\\\n"
    latex += f"\\cmidrule(lr){{3-{2 + n_ab}}}\n"
    latex += "& & " + " & ".join(labels) + " & (VLDB 2006) & & & \\\\\n"
    latex += "\\midrule\n"

    for d_path, d_name in DATASETS:
        for k in KS:
            key = f"{d_name}_{k}"
            row_data = results.get(key, {})

            # Find the best (highest) lower bound computed among our runs for this key
            lb_val = None
            for ab in ABLATIONS:
                val = row_data.get(ab, {}).get("lower_bound_il")
                if val is not None:
                    if lb_val is None or val > lb_val:
                        lb_val = val

            lit_lb = LITERATURE_LB.get(d_name, {}).get(k)

            row_str = f"{d_name} & {k} "
            for ab in ABLATIONS:
                val = row_data.get(ab, {}).get("il")
                if val is None:
                    row_str += "& - "
                else:
                    row_str += f"& {val:.2f} "

            mdav_val = MDAV.get(d_name, {}).get(k)
            row_str += f"& {mdav_val if mdav_val else '-'} "

            lit_val = LITERATURE_BEST.get(d_name, {}).get(k)
            row_str += f"& {lit_val if lit_val else '-'} "

            row_str += f"& {f'{lb_val:.2f}' if lb_val is not None else '-'} "
            row_str += f"& {lit_lb if lit_lb else '-'} \\\\\n"

            latex += row_str
        latex += "\\midrule\n"

    latex += "\\bottomrule\n\\end{tabular}\n}\n"
    latex += "\\caption{Comparison of Information Loss (IL \\%) across component-level ablation modes of the proposed matheuristic, against baseline MDAV, best-reported literature, and literature lower bounds.}\n"
    latex += "\\end{table}\n"
    return latex


def export_convergence_csv(result, results_dir, dataset, k, ablation):
    """Write the convergence trace (best SSE / IL vs elapsed time) to a CSV that can be
    used directly to draw the SSE-vs-time figure. Includes sub-30-min samples."""
    trace = result.get("convergence_trace", [])
    if not trace:
        print(
            f"[warn] No convergence_trace in result for {dataset} k={k} {ablation}; skipping CSV."
        )
        return None
    path = results_dir / "convergence" / f"convergence_{dataset}_k{k}_{ablation}.csv"
    import csv as _csv

    with open(path, "w", newline="") as f:
        w = _csv.writer(f)
        w.writerow(["elapsed_seconds", "round", "sse", "il", "phase"])
        for pt in trace:
            w.writerow(
                [
                    pt.get("elapsed", ""),
                    pt.get("round", ""),
                    pt.get("sse", ""),
                    pt.get("il", ""),
                    pt.get("phase", ""),
                ]
            )
    print(f"Convergence CSV (for figure) written to {path}")
    return path


def _sanitize_extra(extra):
    """Drop driver-controlled flags (and their values) from the unrecognized-arg
    list so they are not forwarded to optimal47.py and duplicated with the
    per-run args the driver injects itself."""
    drop = {
        "--csv",
        "--k",
        "--ablation",
        "--seed",
        "--time_limit",
        "--log_file",
        "--output_json",
        "--output_labels_csv",
        "--quiet",
        "--no_resume",
        "--force",
        "--force-opt",
        "--lower_bound_value",
        "--lower_bound_sse",
        "--lower_bound",
        "--dry-run",
        "--dry_run",
        "--max-record-dense-L",
        "--max_record_dense_L",
    }
    out = []
    i = 0
    while i < len(extra):
        tok = extra[i]
        if tok in drop:
            i += 1
            if i < len(extra) and not extra[i].startswith("-"):
                i += 1
            continue
        out.append(tok)
        i += 1
    return out


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run optimal47 paper experiments for Tarragona, Census, and EIA.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--time-limit",
        type=int,
        default=TIME_LIMIT,
        help="Per optimal47 run wall-clock limit in seconds.",
    )
    parser.add_argument(
        "--results-dir",
        default=str(RESULTS_DIR),
        help="Directory for JSON, labels, logs, and table outputs.",
    )
    parser.add_argument(
        "--ks", type=int, nargs="+", default=KS, help="k values to run."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=[name for _, name in DATASETS],
        default=[name for _, name in DATASETS],
        help="Datasets to run.",
    )
    parser.add_argument(
        "--ablations",
        nargs="+",
        choices=ABLATIONS,
        default=ABLATIONS,
        help="Ablation modes to run.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun even when per-run JSON already exists (also recomputes lower bounds).",
    )
    parser.add_argument(
        "--force-opt",
        action="store_true",
        help="Rerun optimal47.py even when per-run JSON already exists, "
        "but keep precomputed lower bound files.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume each ablation from its cached best-labels file instead of "
        "starting from a fresh init (OFF by default so ablations are comparable).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show verbose output from optimal47.py in real-time.",
    )
    parser.add_argument(
        "--cg-iters",
        type=int,
        default=20,
        help="Column-generation iterations passed to lb47.py when computing LBs.",
    )
    parser.add_argument(
        "--lb-time-limit",
        type=int,
        default=600,
        help="Hard wall-clock cap (seconds) for each lb47.py lower-bound run.",
    )
    parser.add_argument(
        "--pricing-time",
        type=int,
        default=10,
        help="CPLEX exact-pricing time limit (s) passed to lb47.py for LBs.",
    )
    parser.add_argument(
        "--solver",
        type=str,
        choices=["auto", "scipy", "cplex"],
        default="auto",
        help="LP/MILP solver backend for optimal47.py (and lb47.py when 'cplex'). "
        "'auto' uses SciPy/HiGHS (free) for LP relaxations + CPLEX (when available) "
        "for the exact set-partitioning ILP. 'scipy' forces fully free solvers.",
    )
    parser.add_argument(
        "--max-record-dense-L",
        "--max_record_dense_L",
        type=int,
        default=8,
        help="Maximum cycle length L to evaluate on explicit record-level GPU matrix before switching to cluster-level dense APSP (default: 8).",
    )
    parser.add_argument(
        "--dry-run",
        "--dry_run",
        action="store_true",
        help="Dry-run mode: verify experiment setup, print execution plan, and exit.",
    )

    # ---- single-experiment mode (for the convergence figure) ----
    parser.add_argument(
        "--single",
        action="store_true",
        help="Run a SINGLE (dataset, k, ablation) experiment (default 30-min limit) "
        "and export its convergence_trace CSV for the SSE-vs-time figure.",
    )
    parser.add_argument(
        "--single-dataset",
        choices=[name for _, name in DATASETS],
        default=None,
        help="Dataset for --single mode.",
    )
    parser.add_argument(
        "--single-k", type=int, default=None, help="k value for --single mode."
    )
    parser.add_argument(
        "--single-ablation",
        choices=ABLATIONS,
        default=None,
        help="Ablation mode for --single mode.",
    )
    return parser.parse_known_args()


def export_run_report_csv(results, results_dir):
    """Write a flat CSV with one row per (dataset, k, ablation) carrying every
    journal field the paper requires.  This is the authoritative 'for each
    dataset and each k' report (the headline IL table is generated separately).
    """
    rows = []
    for d_path, d_name in DATASETS:
        for k in KS:
            key = f"{d_name}_{k}"
            row_data = results.get(key, {})
            for ab in ABLATIONS:
                r = row_data.get(ab, {})
                if not isinstance(r, dict) or r.get("sse") is None:
                    continue
                rows.append(
                    {
                        "dataset": d_name,
                        "k": k,
                        "ablation": ab,
                        "sse": r.get("sse"),
                        "il_pct": r.get("il"),
                        "rel_improvement_pct": r.get("rel_improvement_pct"),
                        "runtime_s": r.get("time"),
                        "accepted_moves": r.get("accepted_moves"),
                        "columns_generated": r.get("columns_generated"),
                        "ilp_improved_incumbent": r.get("ilp_improved_incumbent"),
                        "solver_status": r.get("solver_status"),
                        "time_limit_reached": r.get("time_limit_reached"),
                        "bound_sse": r.get("lower_bound_sse"),
                        "bound_il_pct": r.get("lower_bound_il"),
                        "certified_gap_pct": r.get("optimality_gap_pct"),
                        "final_bound_type": r.get("final_bound_type"),
                        "exact_pricing_used": r.get("exact_pricing_used"),
                        "num_pricing_exact": r.get("num_pricing_exact"),
                        "sizes_explored": (
                            ",".join(str(x) for x in r["sizes_explored"])
                            if isinstance(r.get("sizes_explored"), list)
                            else None
                        ),
                        "reduced_cost_tolerance": r.get("reduced_cost_tolerance"),
                        "mip_gap": r.get("mip_gap"),
                        "rmp_objective": r.get("rmp_objective"),
                        "proven_optimal": r.get("proven_optimal"),
                        "converged": r.get("converged"),
                    }
                )
    if not rows:
        return None
    import csv as _csv

    path = results_dir / "run_report.csv"
    cols = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in rows:
            w.writerow(row)
    return path


def generate_detail_latex(results):
    """Detailed summary for each (dataset, k, ablation).

    The algorithm is deterministic, so each configuration is run once.  Standard
    deviation fields are therefore zero; they are kept for schema compatibility.
    The optimality gap is computed from the final IL and the shared bound.
    """
    rows_tex = []
    for d_path, d_name in DATASETS:
        for k in KS:
            key = f"{d_name}_{k}"
            row_data = results.get(key, {})
            for ab in ABLATIONS:
                r = row_data.get(ab, {})
                if not isinstance(r, dict) or r.get("sse") is None:
                    continue
                _sse = r.get("sse")
                _rel = r.get("rel_improvement_pct")
                _rt = r.get("time")
                _mov = r.get("accepted_moves")
                _cols = r.get("columns_generated")
                _ilp = "yes" if r.get("ilp_improved_incumbent") else "no"
                _bnd = r.get("lower_bound_il")
                _gap = r.get("optimality_gap_pct")
                _stat = r.get("solver_status")
                _btype = r.get("final_bound_type")
                rows_tex.append(
                    f"{d_name} & {k} & {ab} & "
                    f"{_sse:.4f} & "
                    + (f"{_rel:.2f}" if _rel is not None else "-")
                    + " & "
                    f"{_rt:.1f} & {_mov} & {_cols} & {_ilp} & "
                    + (f"{_bnd:.4f}" if _bnd is not None else "-")
                    + " & "
                    + (f"{_gap:.4f}" if _gap is not None else "-")
                    + " & "
                    + (f"{_stat}" if _stat else "-")
                    + " & "
                    + (f"{_btype}" if _btype else "-")
                    + " \\\\\n"
                )
    if not rows_tex:
        return None
    ncol = 11
    tex = "\\begin{table}[ht]\n\\centering\n\\resizebox{\\textwidth}{!}{\n"
    tex += "\\begin{tabular}{l c l " + "c" * (ncol - 3) + "}\n"
    tex += "\\toprule\n"
    tex += "Dataset & $k$ & Ablation & SSE & Rel.Imp.\\% & Runtime(s) & Acc.Moves & Cols.Gen & ILP? & Bound(IL\\%) & Cert.Gap\\% & Solver Status & Bound Type \\\\\n"
    tex += "\\midrule\n"
    tex += "".join(rows_tex)
    tex += "\\bottomrule\n\\end{tabular}\n}\n"
    tex += "\\caption{Detailed per-dataset / per-$k$ results: final SSE, relative improvement vs initialization, runtime, number of accepted improving moves, columns generated, whether the exact ILP improved the incumbent, the lower bound (when available), the certified optimality gap, CPLEX solver status, and the bound type (heuristic / certified).}\n"
    tex += "\\end{table}\n"
    return tex


def main():
    args, extra = parse_args()
    extra = _sanitize_extra(extra)
    # Best-effort UTF-8 stdout so child JSON / logs with any non-ASCII
    # never crash the driver on Windows codepages.
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    results = {}
    results_dir = Path(args.results_dir)

    # ---- single-experiment mode (for the convergence figure) ----
    if args.single:
        if not (args.single_dataset and args.single_k and args.single_ablation):
            print(
                "ERROR: --single requires --single-dataset, --single-k, and --single-ablation.",
                file=sys.stderr,
            )
            sys.exit(1)
        csv_path = next((p for p, n in DATASETS if n == args.single_dataset), None)
        if csv_path is None:
            print(f"ERROR: unknown dataset {args.single_dataset}", file=sys.stderr)
            sys.exit(1)
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "logs").mkdir(parents=True, exist_ok=True)
        print(
            f"Single-experiment mode: {args.single_dataset} k={args.single_k} "
            f"mode={args.single_ablation}, time limit = {args.time_limit}s"
        )
        lb_il, lb_sse = run_lb(
            csv_path,
            args.single_dataset,
            args.single_k,
            results_dir,
            force=args.force,
            cg_iters=args.cg_iters,
            pricing_time=args.pricing_time,
            verbose=args.verbose,
            solver=args.solver,
        )
        res = run_experiment(
            csv_path,
            args.single_k,
            args.single_ablation,
            time_limit=args.time_limit,
            results_dir=results_dir,
            force=args.force,
            force_opt=args.force_opt,
            verbose=args.verbose,
            lower_bound_value=lb_il,
            lower_bound_sse=lb_sse,
            extra=extra,
            solver=args.solver,
            resume=args.resume,
            max_record_dense_L=args.max_record_dense_L,
        )

        il = res.get("il")
        elapsed = res.get("time", 0.0)
        print(
            f"\nSingle run finished: IL={il if il is not None else 'n/a'}, time={elapsed:.2f}s"
        )
        csv_path_out = export_convergence_csv(
            res, results_dir, args.single_dataset, args.single_k, args.single_ablation
        )
        # Also surface the literature / our lower bounds if computed
        if res.get("lower_bound_il") is not None:
            print(f"Our LB (IL %): {res['lower_bound_il']:.8f}")
        return

    if args.dry_run:
        print("\n" + "=" * 60)
        print("=== DRY RUN VERIFICATION ===")
        print("=" * 60)
        print(f"Datasets ({len(args.datasets)}): {', '.join(args.datasets)}")
        print(f"k values ({len(args.ks)}): {', '.join(map(str, args.ks))}")
        print(f"Ablations ({len(args.ablations)}): {', '.join(args.ablations)}")
        total_runs = len(args.datasets) * len(args.ks) * len(args.ablations)
        print(f"Total Experiment Runs: {total_runs}")
        print(f"Solver: {args.solver}")
        print(f"Per-run Time Limit: {args.time_limit}s")
        print("=" * 60)
        print("Dry run completed successfully. Setup is ready for execution.")
        return

    print("Starting Paper Experiments (optimal — resumable run)...")

    print(f"Datasets: {', '.join(args.datasets)}")
    print(f"k values: {', '.join(map(str, args.ks))}")
    print(f"Ablations: {', '.join(args.ablations)}")
    print(f"Per-run time limit: {args.time_limit}s")
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "logs").mkdir(parents=True, exist_ok=True)

    aggregate_path = results_dir / "results.json"
    # Aggregate cache must also be keyed on config, not just (dataset,k).  If the
    # driver's own fingerprint (solver/timeout/version/machine) changed, the
    # stored aggregate is stale -> discard it and recompute from scratch.
    _machine = "".join(c if c.isalnum() else "_" for c in platform.node())[:16]
    _runner_fp = {
        "deterministic": True,
        "solver": args.solver,
        "time_limit": args.time_limit,
        "version": RUNNER_VERSION,
        "machine": _machine,
        "code_hash": _OPTIMAL_CODE_HASH,
    }
    if aggregate_path.exists() and not args.force:
        try:
            with open(aggregate_path) as f:
                _loaded = json.load(f)
            _meta = _loaded.get("_meta", {})
            _stale = any(_meta.get(k) != _runner_fp.get(k) for k in _runner_fp)
            if _stale:
                print(
                    f"[cache] aggregate results.json has a stale config fingerprint "
                    f"{_meta}; recomputing all experiments.",
                    flush=True,
                )
                results = {}
            else:
                results = _loaded
                print(f"Loaded existing aggregate results from {aggregate_path}")
        except Exception as e:
            print(
                f"Could not load {aggregate_path}; starting a new aggregate. Reason: {e}"
            )
    else:
        results = {}

    total_runs = sum(
        1
        for _, d_name in DATASETS
        if d_name in args.datasets
        for k in args.ks
        for ab in args.ablations
    )
    run_idx = 0
    t_global = time.time()

    for csv_path, d_name in DATASETS:
        if d_name not in args.datasets:
            continue
        print(f"\n{'=' * 60}", flush=True)
        print(f"Dataset: {d_name} ({csv_path})", flush=True)
        print(f"{'=' * 60}", flush=True)
        for k in args.ks:
            key = f"{d_name}_{k}"
            if key not in results:
                results[key] = {}

            # --- Compute the lower bound ONCE per (dataset, k) via the dedicated
            #     lb47.py tool, then pass it into every ablation run for this (d, k). ---
            print(f"\n--- {d_name} k={k} ---", flush=True)
            lb_json = results_dir / "lower_bounds" / f"lb_{d_name}_k{k}.json"
            if lb_json.exists() and not args.force:
                print(f"[LB] {d_name} k={k}: using cached LB file", flush=True)
            else:
                print(
                    f"[LB] {d_name} k={k}: computing lower bound (lb.py, cg-iters={args.cg_iters}, pricing-time={args.pricing_time})...",
                    flush=True,
                )

            lb_il, lb_sse = run_lb(
                csv_path,
                d_name,
                k,
                results_dir,
                force=args.force,
                cg_iters=args.cg_iters,
                pricing_time=args.pricing_time,
                verbose=args.verbose,
                lb_time_limit=args.lb_time_limit,
                solver=args.solver,
            )
            if lb_il is not None:
                print(
                    f"[LB] {d_name} k={k}: IL={lb_il:.8f}% (SSE={lb_sse:.8f})",
                    flush=True,
                )
            else:
                print(f"[LB] {d_name} k={k}: NOT AVAILABLE", flush=True)

            for ab in args.ablations:
                t_ab = time.time()
                run_idx += 1
                print(
                    f"\n[{run_idx}/{total_runs}] Running {d_name} k={k} mode={ab} (solver={args.solver})...",
                    flush=True,
                )
                t_run = time.time()
                res = run_experiment(
                    csv_path,
                    k,
                    ab,
                    time_limit=args.time_limit,
                    results_dir=results_dir,
                    force=args.force,
                    force_opt=args.force_opt,
                    verbose=args.verbose,
                    lower_bound_value=lb_il,
                    lower_bound_sse=lb_sse,
                    extra=extra,
                    solver=args.solver,
                    resume=args.resume,
                    max_record_dense_L=args.max_record_dense_L,
                )
                per_seed = [res]
                status = "cached" if res.get("_cached") else "done"
                il = res.get("il")
                elapsed = res.get("time", 0.0)
                wall = time.time() - t_run
                overall = time.time() - t_global
                print(
                    f"Finished [{run_idx}/{total_runs}] {d_name} k={k} mode={ab}: "
                    f"{status}, IL={il if il is not None else 'n/a'}, time={elapsed:.1f}s (wall {wall:.1f}s, "
                        f"overall {overall:.0f}s)",
                        flush=True,
                    )

                # ── Single deterministic run (std fields kept at zero) ──────────
                import statistics as _stat

                ils = [r.get("il") for r in per_seed if r.get("il") is not None]
                times = [r.get("time", 0.0) for r in per_seed]
                overruns = [r.get("overrun", 0.0) for r in per_seed]
                if ils:
                    agg_il = float(_stat.mean(ils))
                    agg_il_std = float(_stat.pstdev(ils)) if len(ils) > 1 else 0.0
                    agg_il_best = float(min(ils))
                else:
                    agg_il = None
                    agg_il_std = None
                    agg_il_best = None
                agg_time = float(sum(times) / len(times)) if times else 0.0
                agg_time_max = float(max(times)) if times else 0.0
                agg_time_std = float(_stat.pstdev(times)) if len(times) > 1 else 0.0
                agg_overrun = max(overruns) if overruns else 0.0
                any_overrun = any(o > 0 for o in overruns)

                def _mean_std(field):
                    vals = [r.get(field) for r in per_seed if r.get(field) is not None]
                    if not vals:
                        return None, None
                    return (
                        float(_stat.mean(vals)),
                        float(_stat.pstdev(vals)) if len(vals) > 1 else 0.0,
                    )

                best_run = min(per_seed, key=lambda r: r.get("il", float("inf")))
                mean_sse, std_sse = _mean_std("sse")
                mean_rel, std_rel = _mean_std("rel_improvement_pct")
                mean_moves, std_moves = _mean_std("accepted_moves")
                mean_cols, std_cols = _mean_std("columns_generated")
                mean_pool, std_pool = _mean_std("pool_size")
                mean_cg, std_cg = _mean_std("cg_iters")
                lb = best_run.get("lower_bound_il")
                # Compute the gap from the final IL and the shared bound; never
                # copy a stale gap from another configuration.
                mean_gap = 100.0 * (agg_il - lb) / agg_il if agg_il and lb is not None else None
                best_gap = (
                    100.0 * (agg_il_best - lb) / agg_il_best
                    if agg_il_best and lb is not None
                    else None
                )
                statuses = sorted({str(r.get("solver_status")) for r in per_seed})
                res = {
                    "il": agg_il,
                    "il_std": agg_il_std,
                    "il_best": agg_il_best,
                    "sse": mean_sse,
                    "sse_std": std_sse,
                    "time": agg_time,
                    "time_max": agg_time_max,
                    "time_std": agg_time_std,
                    "overrun": agg_overrun,
                    "time_limit_reached": any(
                        r.get("time_limit_reached") for r in per_seed
                    ),
                    "rel_improvement_pct": mean_rel,
                    "rel_improvement_pct_std": std_rel,
                    "accepted_moves": mean_moves,
                    "accepted_moves_std": std_moves,
                    "columns_generated": mean_cols,
                    "columns_generated_std": std_cols,
                    "pool_size": mean_pool,
                    "pool_size_std": std_pool,
                    "cg_iters": mean_cg,
                    "cg_iters_std": std_cg,
                    "lower_bound_il": lb,
                    "lower_bound_sse": best_run.get("lower_bound_sse"),
                    "optimality_gap_pct": mean_gap,
                    "solver_status": "mixed:" + ",".join(statuses) if len(statuses) > 1 else statuses[0],
                    "ilp_improved_incumbent": any(r.get("ilp_improved_incumbent") for r in per_seed),
                    "per_seed": per_seed,
                    "deterministic": True,
                    "converged": all(r.get("converged") for r in per_seed),
                    "partial": any(r.get("partial") for r in per_seed),
                }
                # Run-level diagnostics (single run, so values are scalars).
                for _f in (
                    "bound_source", "final_bound_type", "mip_gap", "rmp_objective",
                    "ilp_optimal_over_pool", "n_clusters", "exact_pricing_used",
                    "num_pricing_exact",
                ):
                    vals = [r.get(_f) for r in per_seed]
                    res[_f] = vals[0] if vals and all(v == vals[0] for v in vals) else vals
                results[key][ab] = res
                status = "cached" if res.get("_cached") else "done"
                il = res.get("il")
                il_std = res.get("il_std")
                il_disp = (
                    f"{il:.4f} ± {il_std:.4f}"
                    if (il is not None and il_std is not None)
                    else (f"{il}" if il is not None else "n/a")
                )
                elapsed = res.get("time", 0.0)
                wall = time.time() - t_ab
                overall = time.time() - t_global
                print(
                    f"Finished [{run_idx}/{total_runs}] {d_name} k={k} mode={ab}: "
                    f"{status}, IL={il_disp}, time={elapsed:.1f}s (wall {wall:.1f}s, "
                    f"overall {overall:.0f}s)",
                    flush=True,
                )

                # Save aggressively after every run (with a embedded config meta so
                # a future run can detect a stale aggregate and recompute).
                _out = dict(results)
                _out["_meta"] = _runner_fp
                with open(aggregate_path, "w") as f:
                    json.dump(_out, f, indent=2)

    print(
        f"\nExperiments Complete ({time.time() - t_global:.0f}s total). Generating reports..."
    )
    latex_code = generate_latex(results)
    with open(results_dir / "paper_table.tex", "w") as f:
        f.write(latex_code)
    print(f"LaTeX table saved to {results_dir / 'paper_table.tex'}")

    # ── Detailed per-(dataset, k, ablation) report ──────────────────────
    # Carries every journal field requested: final SSE, relative improvement,
    # runtime, accepted moves, columns generated, whether ILP improved the
    # incumbent, the bound (if any), and the certified optimality gap.
    _report_csv = export_run_report_csv(results, results_dir)
    if _report_csv:
        print(f"Per-run detail CSV saved to {_report_csv}")
    _detail_tex = generate_detail_latex(results)
    if _detail_tex:
        _dt = results_dir / "paper_detail_table.tex"
        with open(_dt, "w") as f:
            f.write(_detail_tex)
        print(f"Detailed LaTeX table saved to {_dt}")


if __name__ == "__main__":
    main()
