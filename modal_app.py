import os
import sys
import shlex
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional

import modal
from modal import App, Image, Volume

# Root directory of the local repository
REPO_DIR = Path(__file__).resolve().parent

# Modal App definition
app = App("optimal-microaggregation")

# Persistent Modal Volume for saving all experiment outputs, logs, and checkpoints
volume = Volume.from_name("my-storage", create_if_missing=True)
VOLUME_MOUNT_PATH = "/storage"

# Remote container image with GPU support and all mathematical/optimization libraries
image = (
    Image.debian_slim(python_version="3.11")
    .apt_install("build-essential", "git", "libopenblas-dev", "libomp-dev")
    .pip_install(
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "numba>=0.58.0",
        "matplotlib>=3.7.0",
        "pandas>=2.0.0",
        "docplex>=2.25.0",
        "scikit-learn>=1.3.0",
        "torch>=2.1.0",
        "pulp>=2.7.0",
        "highspy>=1.5.0",
    )
    .add_local_dir(
        str(REPO_DIR),
        remote_path="/root/project",
        ignore=[
            "output_*",
            ".git",
            "logs*",
            "results*",
            "tests",
            "docs",
            "*.pyc",
            "__pycache__",
            ".pytest_cache",
            ".ruff_cache",
            ".vscode",
            ".old",
        ],
    )
)


@app.function(
    image=image,
    gpu="A10G",
    timeout=86400,  # Max 24 hours runtime
    volumes={VOLUME_MOUNT_PATH: volume},
)
def run_experiments(args_list: list[str]) -> int:
    """Execute run_experiment.py on the cloud container with persistent volume storage.

    All stdout and stderr lines are streamed in real time. Results are written
    directly to /storage on the persistent Modal Volume and committed upon completion.
    """
    work_dir = Path("/root/project")

    # If --results-dir is not specified, default to a timestamped folder on /storage
    has_results_dir = any(arg == "--results-dir" or arg.startswith("--results-dir=") for arg in args_list)
    if not has_results_dir:
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        target_results_dir = f"{VOLUME_MOUNT_PATH}/output_v_{ts_str}"
        args_list = args_list + ["--results-dir", target_results_dir]

    cmd = [sys.executable, "-u", str(work_dir / "run_experiment.py")] + args_list

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    print("=" * 80, flush=True)
    print("MODAL CLOUD EXPERIMENT RUNNER", flush=True)
    print(f"Working Directory : {work_dir}", flush=True)
    print(f"Volume Mount      : {VOLUME_MOUNT_PATH}", flush=True)
    print(f"Full Command      : {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    print("=" * 80, flush=True)

    exit_code = 0
    try:
        process = subprocess.Popen(
            cmd,
            cwd=str(work_dir),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        for line in process.stdout:
            print(line, end="", flush=True)

        process.wait()
        exit_code = process.returncode
        print(f"\n[Modal] Process finished with exit code {exit_code}", flush=True)
    except Exception as exc:
        print(f"\n[Modal] Execution failed with exception: {exc}", flush=True)
        exit_code = 1
        raise
    finally:
        print("\n[Modal] Committing changes to persistent Volume 'my-storage'...", flush=True)
        volume.commit()
        print("[Modal] Volume committed successfully. All outputs are safely saved.", flush=True)

    return exit_code


@app.function(
    image=image,
    volumes={VOLUME_MOUNT_PATH: volume},
)
def list_storage_remote():
    """List output directories on the volume."""
    vol_path = Path(VOLUME_MOUNT_PATH)
    if not vol_path.exists():
        print(f"{VOLUME_MOUNT_PATH} does not exist.")
        return

    print(f"=== Contents of {VOLUME_MOUNT_PATH} in Modal Volume 'my-storage' ===")
    entries = sorted(vol_path.iterdir())
    for item in entries:
        if item.is_dir():
            try:
                sub_count = len(list(item.iterdir()))
                print(f"  [DIR]  {item.name} ({sub_count} items)")
            except Exception:
                print(f"  [DIR]  {item.name}")
        else:
            print(f"  [FILE] {item.name} ({item.stat().st_size} bytes)")


@app.local_entrypoint()
def main(
    raw_args: str = "",
    datasets: str = "",
    ks: str = "",
    time_limit: int = 0,
    ablations: str = "",
    force: bool = False,
    force_opt: bool = False,
    resume: bool = False,
    verbose: bool = False,
    solver: str = "",
    cg_iters: int = 0,
    lb_time_limit: int = 0,
    pricing_time: int = 0,
    dry_run: bool = False,
    single: bool = False,
    single_dataset: str = "",
    single_k: int = 0,
    single_ablation: str = "",
    results_dir: str = "",
    list_storage: bool = False,
):
    """Local CLI entrypoint for running experiments on Modal.

    Usage Examples:
      # Detached full run (safe to close terminal):
      modal run --detach modal_app.py

      # Detached specific run:
      modal run --detach modal_app.py --datasets "Tarragona Census" --ks "3 4 5" --time-limit 3600

      # Pass any raw arguments directly:
      modal run --detach modal_app.py --raw-args "--datasets Tarragona --ks 3 --time-limit 300 -v"

      # Fast dry-run check:
      modal run modal_app.py --dry-run

      # Inspect persistent volume contents:
      modal run modal_app.py --list-storage
    """
    if list_storage:
        list_storage_remote.remote()
        return

    args: list[str] = []

    if raw_args.strip():
        args = shlex.split(raw_args.strip())
    else:
        if datasets.strip():
            args.extend(["--datasets"] + datasets.strip().split())
        if ks.strip():
            args.extend(["--ks"] + ks.strip().split())
        if time_limit > 0:
            args.extend(["--time-limit", str(time_limit)])
        if ablations.strip():
            args.extend(["--ablations"] + ablations.strip().split())
        if force:
            args.append("--force")
        if force_opt:
            args.append("--force-opt")
        if resume:
            args.append("--resume")
        if verbose:
            args.append("--verbose")
        if solver.strip():
            args.extend(["--solver", solver.strip()])
        if cg_iters > 0:
            args.extend(["--cg-iters", str(cg_iters)])
        if lb_time_limit > 0:
            args.extend(["--lb-time-limit", str(lb_time_limit)])
        if pricing_time > 0:
            args.extend(["--pricing-time", str(pricing_time)])
        if dry_run:
            args.append("--dry-run")
        if single:
            args.append("--single")
            if single_dataset:
                args.extend(["--single-dataset", single_dataset])
            if single_k > 0:
                args.extend(["--single-k", str(single_k)])
            if single_ablation:
                args.extend(["--single-ablation", single_ablation])
        if results_dir.strip():
            # If user provided a relative results-dir, map it inside /storage
            rdir = results_dir.strip()
            if not rdir.startswith("/"):
                rdir = f"{VOLUME_MOUNT_PATH}/{rdir}"
            args.extend(["--results-dir", rdir])

    print(f"Submitting remote run to Modal GPU with arguments: {args}")
    run_experiments.remote(args)

