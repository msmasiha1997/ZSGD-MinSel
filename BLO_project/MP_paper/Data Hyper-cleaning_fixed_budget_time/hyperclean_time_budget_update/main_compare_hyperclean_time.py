"""Time-budget benchmark driver for the MNIST data hyper-cleaning task.

This script runs each algorithm with the SAME wall-clock budget and produces
curves versus elapsed time.

It assumes the per-algorithm scripts implement:
  --time-budget <seconds>
  --save-dir <dir>
  --seed <int>
  --pollute-rate <float>
  --log-every-secs <float>

Example:

  python main_compare_hyperclean_time.py --time-budget 600 --pollute-rate 0.8 \
      --save-dir results/hyperclean_time

Notes:
- The timer inside each method starts AFTER dataset/model setup, so that MNIST
  download / preprocessing is not counted toward the budget.
- RHG depends on the local 'hypergrad' folder (as in your original code).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt


ALGORITHMS = {
    # name: (script, extra_args)
    "PSZO-MinSel": ("Data_hyper_clean_Zeroth_MLP.py", []),
    "V-PBGD": ("data_hyp_clean_VPGD_MLP.py", []),
    "G-PBGD": ("data_hyp_clean_gpbgd_MLP.py", []),
    "RHG": ("dat_hyp_cl_RHG_MLP.py", []),
    "IAPTT-GM": ("data_hyp_clean_MLP_IAPTT-GM.py", []),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MNIST data hyper-cleaning benchmark (time-budgeted).")
    p.add_argument("--time-budget", type=float, required=True, help="Wall-clock budget per method (seconds).")
    p.add_argument("--pollute-rate", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=2424)
    p.add_argument("--log-every-secs", type=float, default=10.0)
    p.add_argument("--outer-iters", type=int, default=10_000,
                   help="Safety cap on outer iterations (the time budget usually stops earlier).")
    p.add_argument("--save-dir", type=str, default="results/hyperclean_time")
    p.add_argument("--skip", type=str, nargs="*", default=[],
                   help="Optional list of method names to skip (e.g. RHG).")
    p.add_argument("--show-plots", action="store_true")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def run_one(
    name: str,
    script: str,
    extra_args: List[str],
    out_dir: Path,
    time_budget: float,
    pollute_rate: float,
    seed: int,
    log_every_secs: float,
    outer_iters: int,
    quiet: bool,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        script,
        "--time-budget",
        str(time_budget),
        "--save-dir",
        str(out_dir),
        "--seed",
        str(seed),
        "--pollute-rate",
        str(pollute_rate),
        "--log-every-secs",
        str(log_every_secs),
        "--outer-iters",
        str(outer_iters),
    ] + extra_args

    if not quiet:
        print("\n" + "=" * 80)
        print(f"Running {name}:")
        print(" ".join(cmd))
        print("=" * 80)

    subprocess.run(cmd, check=True)
    metrics_path = out_dir / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"{name} did not write {metrics_path}")
    return metrics_path


def load_metrics(metrics_path: Path) -> Dict:
    with metrics_path.open("r") as f:
        return json.load(f)


def plot_curves(all_metrics: Dict[str, Dict], save_dir: Path, show: bool) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)

    def _plot(y_key: str, ylabel: str, semilogy: bool = False) -> None:
        plt.figure(figsize=(8, 5))
        for name, met in all_metrics.items():
            t = met.get("time_sec", [])
            y = met.get(y_key, [])
            if not t or not y:
                continue
            if semilogy:
                plt.semilogy(t, y, label=name)
            else:
                plt.plot(t, y, label=name)
        plt.xlabel("Wall-clock time (s)")
        plt.ylabel(ylabel)
        plt.legend()
        plt.tight_layout()
        out = save_dir / f"{y_key}.png"
        plt.savefig(out, dpi=300)
        if show:
            plt.show()
        plt.close()

    _plot("test_acc", "Test accuracy (%)", semilogy=False)
    _plot("val_loss", "Validation loss", semilogy=True)
    _plot("f1", "F1-score (clean selection)", semilogy=False)


def main() -> None:
    args = parse_args()
    root = Path(args.save_dir)
    root.mkdir(parents=True, exist_ok=True)

    # Resolve scripts relative to this driver.
    script_dir = Path(__file__).resolve().parent

    all_metrics: Dict[str, Dict] = {}
    for name, (script, extra) in ALGORITHMS.items():
        if name in set(args.skip):
            if not args.quiet:
                print(f"Skipping {name} (requested).")
            continue
        script_path = script_dir / script
        if not script_path.exists():
            print(f"Skipping {name}: script not found at {script_path}")
            continue

        out_dir = root / name.replace("/", "-")
        metrics_path = run_one(
            name=name,
            script=str(script_path),
            extra_args=extra,
            out_dir=out_dir,
            time_budget=float(args.time_budget),
            pollute_rate=float(args.pollute_rate),
            seed=int(args.seed),
            log_every_secs=float(args.log_every_secs),
            outer_iters=int(args.outer_iters),
            quiet=bool(args.quiet),
        )
        all_metrics[name] = load_metrics(metrics_path)

    with (root / "metrics_all.json").open("w") as f:
        json.dump(all_metrics, f, indent=2)

    plot_curves(all_metrics, root, show=bool(args.show_plots))
    if not args.quiet:
        print(f"\nWrote plots + metrics to: {root}")


if __name__ == "__main__":
    main()
