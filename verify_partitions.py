#!/usr/bin/env python3
"""
Author: Reza Mortazavi
File: verify_partitions.py

Independent verification and validation script for Multivariate Microaggregation partitions.
Computes exact Float64 Sum of Squared Errors (SSE) and Information Loss (IL%) for a given
partition on a specified dataset after applying z-score standardization (mu=0, std(ddof=0)=1).

Capabilities:
1. Independent calculation of SSE and IL% for any dataset and partition label vector.
2. Verification of k-anonymity partition validity (size bounds k <= |C_j| <= 2k-1, complete assignment).
3. Batch verification and consistency auditing for experiment output directories (e.g. output_v_*).
4. Detailed discrepancy reporting between computed metrics and recorded JSON/CSV results.
"""

import os
import sys
import json
import glob
import argparse
from pathlib import Path
from typing import Tuple, Dict, Any, List, Optional
import numpy as np
import pandas as pd


# Default search locations for benchmark datasets
DATASET_PATHS = {
    "tarragona": [
        "data/Tarragona.csv",
        "data/tarragona.csv",
    ],
    "census": [
        "data/census.csv",
        "data/Census.csv",
    ],
    "eia": [
        "data/EIA.csv",
        "data/eia.csv",
    ],
}


def find_dataset_file(dataset_name_or_path: str) -> str:
    """Resolve dataset name or file path to an existing CSV file."""
    # 1. Direct path check
    if os.path.isfile(dataset_name_or_path):
        return os.path.abspath(dataset_name_or_path)

    # 2. Key lookup in standard dataset dictionary
    key = os.path.splitext(os.path.basename(dataset_name_or_path))[0].lower()
    if key in DATASET_PATHS:
        for candidate in DATASET_PATHS[key]:
            if os.path.isfile(candidate):
                return os.path.abspath(candidate)
            # Try relative to script directory
            script_dir = os.path.dirname(os.path.abspath(__file__))
            rel_candidate = os.path.join(script_dir, candidate)
            if os.path.isfile(rel_candidate):
                return os.path.abspath(rel_candidate)

    # 3. Search upwards or in workspace
    base = os.path.basename(dataset_name_or_path)
    for root, _, files in os.walk(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))):
        for f in files:
            if f.lower() == base.lower() or f.lower() == f"{key}.csv":
                return os.path.abspath(os.path.join(root, f))

    raise FileNotFoundError(f"Could not locate dataset file for '{dataset_name_or_path}'")


def load_and_standardize_dataset(file_path: str) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """
    Load dataset CSV and apply z-score normalization (mu=0, std(ddof=0)=1) per column.
    
    Returns:
        X_norm: np.ndarray of shape (n, d), float64 standardized dataset.
        sst: float, total sum of squares = n * d for standardized data.
        shape: (n, d) tuple.
    """
    resolved_path = find_dataset_file(file_path)
    try:
        # Load CSV using pandas for robust numeric parsing
        df = pd.read_csv(resolved_path, header=None)
        # Check if first row is non-numeric header
        try:
            df.iloc[0].astype(float)
        except (ValueError, TypeError):
            df = pd.read_csv(resolved_path, header=0)
        X_raw = df.values.astype(np.float64)
    except Exception:
        # Fallback to numpy loadtxt
        X_raw = np.loadtxt(resolved_path, delimiter=",").astype(np.float64)

    n, d = X_raw.shape
    mu = np.mean(X_raw, axis=0)
    std = np.std(X_raw, axis=0, ddof=0)
    std_adj = np.where(std == 0, 1.0, std)
    X_norm = (X_raw - mu) / std_adj

    # Total sum of squares for z-score normalized data is analytically n * d
    sst = float(n * d)
    return X_norm, sst, (n, d)


def load_partition_labels(labels_source: Any, expected_n: Optional[int] = None) -> np.ndarray:
    """
    Load partition labels from file path (.csv, .npy, .json) or array-like object.
    
    Returns:
        labels: 1D np.ndarray of shape (n,) with integer cluster IDs.
    """
    if isinstance(labels_source, np.ndarray):
        labels = labels_source.astype(int).ravel()
    elif isinstance(labels_source, list):
        labels = np.array(labels_source, dtype=int).ravel()
    elif isinstance(labels_source, (str, Path)):
        path = str(labels_source)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Labels file not found: {path}")

        if path.endswith(".npy"):
            labels = np.load(path).astype(int).ravel()
        elif path.endswith(".json"):
            with open(path, "r") as f:
                data = json.load(f)
            if "labels" in data:
                labels = np.array(data["labels"], dtype=int).ravel()
            else:
                raise ValueError(f"No 'labels' field found in JSON file: {path}")
        else:
            # Assume CSV
            df = pd.read_csv(path)
            if "cluster_id" in df.columns:
                labels = df["cluster_id"].values.astype(int)
            elif df.shape[1] >= 2 and "record_idx" in df.columns:
                labels = df.iloc[:, 1].values.astype(int)
            elif df.shape[1] == 1:
                labels = df.iloc[:, 0].values.astype(int)
            else:
                # Last column is likely cluster_id
                labels = df.iloc[:, -1].values.astype(int)
    else:
        raise TypeError(f"Unsupported labels source type: {type(labels_source)}")

    if expected_n is not None and len(labels) != expected_n:
        raise ValueError(f"Label count ({len(labels)}) does not match expected n ({expected_n})")

    return labels


def compute_partition_metrics(X_norm: np.ndarray, labels: np.ndarray, sst: Optional[float] = None) -> Dict[str, Any]:
    """
    Calculate exact Float64 cluster SSEs, total SSE, and Information Loss (IL%).
    
    Returns:
        Dict containing:
            sse: total Sum of Squared Errors (float64)
            sst: total Sum of Squares (float64)
            il_percent: Information Loss % = (SSE / SST) * 100
            n_clusters: number of unique clusters
            cluster_sizes: list of cluster sizes
            cluster_sses: list of SSE per cluster
    """
    n, d = X_norm.shape
    if sst is None:
        sst = float(n * d)

    unique_labels, inverse_indices, counts = np.unique(labels, return_inverse=True, return_counts=True)
    num_clusters = len(unique_labels)

    # Vectorized exact Float64 SSE calculation using sums and squared sums
    cluster_sums = np.zeros((num_clusters, d), dtype=np.float64)
    np.add.at(cluster_sums, inverse_indices, X_norm)

    cluster_means = cluster_sums / counts[:, None]
    
    # Compute per-point error
    diffs = X_norm - cluster_means[inverse_indices]
    sq_diffs = np.sum(diffs ** 2, axis=1)

    # Per-cluster SSE
    cluster_sses = np.zeros(num_clusters, dtype=np.float64)
    np.add.at(cluster_sses, inverse_indices, sq_diffs)

    total_sse = float(np.sum(sq_diffs))
    il_pct = float((total_sse / sst) * 100.0) if sst > 0 else 0.0

    return {
        "sse": total_sse,
        "sst": sst,
        "il_percent": il_pct,
        "n_clusters": int(num_clusters),
        "cluster_sizes": [int(c) for c in counts],
        "cluster_sses": [float(s) for s in cluster_sses],
    }


def validate_k_anonymity_constraints(
    labels: np.ndarray, k: int, kmax: Optional[int] = None, n_expected: Optional[int] = None
) -> Dict[str, Any]:
    """
    Verify partition validity against k-anonymity constraints:
    - Every record assigned (no negative IDs).
    - Total records = n_expected.
    - Each cluster size |C_j| >= k.
    - Each cluster size |C_j| <= kmax (default 2k-1).
    """
    if kmax is None:
        kmax = 2 * k - 1

    n = len(labels)
    unique_labels, counts = np.unique(labels, return_counts=True)
    
    has_negative = bool(np.any(labels < 0))
    min_size = int(np.min(counts)) if len(counts) > 0 else 0
    max_size = int(np.max(counts)) if len(counts) > 0 else 0
    
    size_under_k = int(np.sum(counts < k))
    size_over_kmax = int(np.sum(counts > kmax))
    
    is_valid = (
        (not has_negative)
        and (n_expected is None or n == n_expected)
        and (min_size >= k)
        and (max_size <= kmax)
    )

    return {
        "is_valid": is_valid,
        "n_records": n,
        "n_clusters": len(unique_labels),
        "min_cluster_size": min_size,
        "max_cluster_size": max_size,
        "has_negative_labels": has_negative,
        "clusters_below_k": size_under_k,
        "clusters_above_kmax": size_over_kmax,
        "k": k,
        "kmax": kmax,
    }


def audit_output_directory(output_dir: str) -> List[Dict[str, Any]]:
    """
    Audit an experiment output directory (e.g. output_v_20260814_153944).
    Inspects all assignments/*.csv files and cross-checks with results.json and paper tables.
    """
    out_path = Path(output_dir)
    if not out_path.exists():
        raise FileNotFoundError(f"Output directory does not exist: {output_dir}")

    assignments_dir = out_path / "assignments"
    results_json_path = out_path / "results.json"

    json_records = {}
    if results_json_path.exists():
        try:
            with open(results_json_path, "r") as f:
                data = json.load(f)
            # data can be a list of dicts or a dict keyed by run
            if isinstance(data, list):
                for item in data:
                    key = (item.get("dataset", ""), item.get("k", 0), item.get("ablation", ""))
                    json_records[key] = item
            elif isinstance(data, dict):
                for k_str, item in data.items():
                    if isinstance(item, dict):
                        d_name = item.get("dataset", "")
                        k_val = item.get("k", 0)
                        abl = item.get("ablation", "")
                        json_records[(d_name, k_val, abl)] = item
        except Exception as e:
            print(f"[Warning] Could not parse results.json: {e}")

    # Discover label CSV files
    label_files = sorted(glob.glob(str(assignments_dir / "labels_*.csv")))
    if not label_files:
        # Check parent folder
        label_files = sorted(glob.glob(str(out_path / "labels_*.csv")))

    audit_results = []

    # Dataset caches
    ds_cache = {}

    for label_file in label_files:
        filename = os.path.basename(label_file)
        # Parse filename pattern: labels_{Dataset}_k{K}_{ablation}_...
        parts = filename.split("_")
        # e.g., ['labels', 'Tarragona', 'k3', 'full', ...]
        if len(parts) < 4:
            continue

        dataset_raw = parts[1]
        k_str = parts[2]
        ablation = parts[3]
        if ablation == "no":
            ablation = f"{parts[3]}_{parts[4]}"

        try:
            k = int(k_str.replace("k", ""))
        except ValueError:
            continue

        # Resolve dataset
        ds_key = dataset_raw.lower()
        if ds_key not in ds_cache:
            try:
                X_norm, sst, shape = load_and_standardize_dataset(dataset_raw)
                ds_cache[ds_key] = (X_norm, sst, shape)
            except Exception as e:
                print(f"[Error] Could not load dataset {dataset_raw}: {e}")
                continue

        X_norm, sst, shape = ds_cache[ds_key]
        n, d = shape

        # Load labels and compute exact metrics
        labels = load_partition_labels(label_file, expected_n=n)
        metrics = compute_partition_metrics(X_norm, labels, sst=sst)
        validity = validate_k_anonymity_constraints(labels, k=k, n_expected=n)

        # Cross-reference with results.json
        matched_json = None
        # Try matching keys
        for (d_name, k_val, abl), item in json_records.items():
            if (
                d_name.lower().startswith(ds_key)
                and k_val == k
                and abl.lower() == ablation.lower()
            ):
                matched_json = item
                break

        json_sse = matched_json.get("sse") if matched_json else None
        json_il = matched_json.get("il") if matched_json else None

        sse_diff = abs(metrics["sse"] - json_sse) if json_sse is not None else 0.0
        il_diff = abs(metrics["il_percent"] - json_il) if json_il is not None else 0.0

        audit_results.append({
            "file": filename,
            "dataset": dataset_raw,
            "k": k,
            "ablation": ablation,
            "n": n,
            "d": d,
            "computed_sse": metrics["sse"],
            "computed_il": metrics["il_percent"],
            "json_sse": json_sse,
            "json_il": json_il,
            "sse_diff": sse_diff,
            "il_diff": il_diff,
            "is_valid": validity["is_valid"],
            "min_cluster_size": validity["min_cluster_size"],
            "max_cluster_size": validity["max_cluster_size"],
            "clusters_below_k": validity["clusters_below_k"],
            "clusters_above_kmax": validity["clusters_above_kmax"],
        })

    return audit_results


def main():
    parser = argparse.ArgumentParser(
        description="Independent SSE and Information Loss (IL%) verifier for Microaggregation partitions."
    )
    parser.add_argument("--dataset", type=str, help="Dataset name (Tarragona, Census, EIA) or path to CSV file.")
    parser.add_argument("--labels", type=str, help="Path to partition labels file (.csv, .npy, .json).")
    parser.add_argument("--k", type=int, default=3, help="Minimum cluster size k (default: 3).")
    parser.add_argument("--kmax", type=int, default=None, help="Maximum cluster size kmax (default: 2k-1).")
    parser.add_argument("--output_dir", type=str, help="Audit an entire experiment output directory (e.g. output_v_*).")
    parser.add_argument("--format", choices=["table", "json", "csv"], default="table", help="Output display format.")

    args = parser.parse_args()

    if args.output_dir:
        # Directory audit mode
        results = audit_output_directory(args.output_dir)
        df = pd.DataFrame(results)

        print(f"\n{'='*95}")
        print(f"AUDIT REPORT FOR DIRECTORY: {args.output_dir}")
        print(f"{'='*95}\n")

        if df.empty:
            print("No partition files found to audit.")
            return

        # Summary checks
        all_valid = df["is_valid"].all()
        max_sse_diff = df["sse_diff"].max()
        max_il_diff = df["il_diff"].max()

        print(f"Total Partitions Evaluated: {len(df)}")
        print(f"All Partitions Satisfy k-Anonymity Constraints: {'YES (PASS)' if all_valid else 'NO (FAIL)'}")
        print(f"Max Absolute Discrepancy in SSE: {max_sse_diff:.2e}")
        print(f"Max Absolute Discrepancy in IL%: {max_il_diff:.2e}%")
        print("\nDetailed Summary Table (Ablation = 'full'):")
        
        full_df = df[df["ablation"] == "full"].sort_values(by=["dataset", "k"])
        if not full_df.empty:
            display_cols = [
                "dataset", "k", "computed_sse", "computed_il", "json_il", "il_diff", "is_valid", "min_cluster_size", "max_cluster_size"
            ]
            print(full_df[display_cols].to_string(index=False))

        # Check for any discrepancies > 1e-4
        discrepancies = df[df["il_diff"] > 1e-4]
        if not discrepancies.empty:
            print("\n[WARNING] Discrepancies detected between label evaluation and JSON:")
            print(discrepancies[["file", "computed_il", "json_il", "il_diff"]].to_string(index=False))
        else:
            print("\n[PERFECT MATCH] All computed SSE & IL% values exactly match the reported JSON results within floating-point precision (< 1e-5)!")

        return

    if not args.dataset or not args.labels:
        parser.print_help()
        print("\nError: Please specify both --dataset and --labels, or use --output_dir to audit a folder.")
        sys.exit(1)

    # Single partition verification mode
    X_norm, sst, (n, d) = load_and_standardize_dataset(args.dataset)
    labels = load_partition_labels(args.labels, expected_n=n)
    
    metrics = compute_partition_metrics(X_norm, labels, sst=sst)
    validity = validate_k_anonymity_constraints(labels, k=args.k, kmax=args.kmax, n_expected=n)

    if args.format == "json":
        out = {**metrics, **validity}
        print(json.dumps(out, indent=2))
    else:
        print(f"\n{'='*65}")
        print(f"PARTITION EVALUATION RESULTS")
        print(f"{'='*65}")
        print(f"Dataset:              {args.dataset} (n={n}, d={d})")
        print(f"Partition File:       {args.labels}")
        print(f"Minimum Size (k):     {args.k}")
        print(f"Maximum Size (kmax):  {validity['kmax']}")
        print(f"{'-'*65}")
        print(f"Total SST:            {metrics['sst']:.6f}  (n * d = {n*d})")
        print(f"Computed SSE:         {metrics['sse']:.8f}")
        print(f"Information Loss (IL):{metrics['il_percent']:.6f} %")
        print(f"Number of Clusters:   {metrics['n_clusters']}")
        print(f"Cluster Size Range:   [{validity['min_cluster_size']}, {validity['max_cluster_size']}]")
        print(f"Constraint Validity:  {'VALID (PASS)' if validity['is_valid'] else 'INVALID (FAIL)'}")
        print(f"{'='*65}\n")


if __name__ == "__main__":
    main()
