"""Utilities to reproduce the optimistic toy experiment.

The script keeps the original defaults from the draft (d=2, outer_iters=500)
but now exposes a small CLI so that reviewers can regenerate the curves and
tables directly from the repository:

```bash
python main_compare.py --dim 2 --outer-iters 500 --save-dir results/toy
```

The command above runs every baseline, stores the per-iteration trajectories in
`results/toy/metrics.json`, and writes the two figures that appear in the paper.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Iterable, Tuple

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from GPBGD_Jax import run_g_pbgd
from IAPTT_GM_Jax import run_iaptt_gm
from RHG_Jax import run_rhg
from VPBGD_Jax import run_v_pbgd
from BLO_zeroth_order_Jax import run_zero_pbgd

# -----------------------------------------------------------------------------
# Shared helpers
# -----------------------------------------------------------------------------

def hyper_objective(theta: np.ndarray) -> np.ndarray:
    """The optimistic objective F_min(theta) = sqrt(1 + theta^2)."""
    theta = np.asarray(theta)
    return np.sqrt(1.0 + theta**2)


def ensure_with_init(theta_hist: np.ndarray, theta0: float, outer_iters: int, tol: float = 1e-12):
    """Guarantee that the history starts with the initialization."""
    theta_hist = np.asarray(theta_hist)
    if theta_hist.size == 0:
        return np.array([theta0], dtype=float)
    if abs(float(theta_hist[0]) - theta0) <= tol and theta_hist.size in (outer_iters, outer_iters + 1):
        return theta_hist
    return np.concatenate([[theta0], theta_hist])


def _abs_error(traj: np.ndarray) -> np.ndarray:
    return np.maximum(np.abs(traj), 1e-16)


def _objective_gap(traj: np.ndarray) -> np.ndarray:
    return np.maximum(hyper_objective(traj) - 1.0, 1e-16)


# -----------------------------------------------------------------------------
# Experiment driver
# -----------------------------------------------------------------------------

def run_algorithms(
    dim: int,
    outer_iters: int,
    seed: int,
    verbose: bool,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Run every baseline and return theta-trajectories + runtimes."""
    theta0 = 1.0
    beta0 = 0.1
    key = jax.random.PRNGKey(seed)
    key_x0, key_zero, key_rhg = jax.random.split(key, 3)
    x0 = jax.random.normal(key_x0, (dim,))
    z0 = jnp.ones(dim)

    print_every = 10 if verbose else outer_iters + 1

    runtimes: Dict[str, float] = {}

    start = time.perf_counter()
    hist_v = run_v_pbgd(
        key, theta0, x0, outer_iters,
        gamma0=1.0,
        T_inner=10,
        alpha0_theta=1e-4, k0_theta=50.0, p_theta=0.5,
        warmup_steps_theta=10, warmup_alpha0_theta=None, floor_theta=1e-4,
        alpha0_x=1e-4, k0_x=5.0, p_x=0.5,
        warmup_steps_x=10, warmup_alpha0_x=None, floor_x=1e-4,
        beta0=0.1, k0_beta=5.0, p_beta=0.5,
        warmup_steps_beta=0, warmup_beta0=None, floor_beta=1e-5,
        print_every=print_every,
    )
    runtimes["V-PBGD"] = time.perf_counter() - start

    start = time.perf_counter()
    hist_g = run_g_pbgd(
        theta0, x0, outer_iters,
        gamma_init=0.0, gamma_max=5.0, gamma_ramp=250,
        alpha0_theta=1e-5, k0_theta=20.0, p_theta=0.2,
        warmup_steps_theta=10, warmup_alpha0_theta=None, floor_theta=1e-5,
        alpha0_x=1e-5, k0_x=20.0, p_x=0.2,
        warmup_steps_x=10, warmup_alpha0_x=None, floor_x=1e-5,
        print_every=print_every,
    )
    runtimes["G-PBGD"] = time.perf_counter() - start

    start = time.perf_counter()
    hist_r = run_rhg(
        key_rhg, theta0, x0, outer_iters,
        T=200, K=200,
        alpha0=2e-3, p_alpha=0.5, alpha_floor=1e-5,
        beta0=0.1, p_beta=0.0, beta_floor=1e-4,
        print_every=print_every, eps=1e-8,
    )
    runtimes["RHG"] = time.perf_counter() - start

    start = time.perf_counter()
    hist_gm, _ = run_iaptt_gm(
        key, theta0, z0, outer_iters,
        T_inner=10,
        gamma_ul=0.0,
        alpha0_theta=0.005, k0_theta=50.0, p_theta=0.2,
        warmup_steps_theta=10, warmup_alpha0_theta=None, floor_theta=1e-4,
        alpha0_z=0.01, k0_z=50.0, p_z=0.2,
        warmup_steps_z=10, warmup_alpha0_z=None, floor_z=1e-4,
        beta0=0.1, k0_beta=50.0, p_beta=0.5,
        warmup_steps_beta=0, warmup_beta0=None, floor_beta=1e-5,
        print_every=print_every,
    )
    runtimes["IAPTT-GM"] = time.perf_counter() - start

    start = time.perf_counter()
    hist_zero = run_zero_pbgd(
        key_zero, theta0, beta0, dim,
        N_outer=outer_iters,
        h0=0.02, alpha_h=0.4, h_floor=1e-4, warmup_h=10, warmup_h0=None,
        a0=5e-3, alpha_a=0.4, a_floor=1e-5, warmup_a=20, warmup_a0=None,
        K=5,
        lambda_param=0.01, eta_lmc=1e-3,
        T_burnin=20, T_lmc=100, M=200, clip_norm=10.0,
        delta=0.1, L_beta=10.0, L_inner=20, eta_beta=0.01,
        theta_min=-jnp.pi, theta_max=jnp.pi,
        use_five_point=False, momentum=0.8, ema_rho=0.0,
        use_persistent_chains=True, use_crn=True,
    )
    runtimes["PSZO-MinSel"] = time.perf_counter() - start

    alg_histories = {
        "V-PBGD": hist_v,
        "G-PBGD": hist_g,
        "RHG": hist_r,
        "IAPTT-GM": hist_gm,
        "PSZO-MinSel": hist_zero,
    }

    for name, hist in alg_histories.items():
        alg_histories[name] = ensure_with_init(hist, theta0=theta0, outer_iters=outer_iters)

    return alg_histories, runtimes


def summarise(histories: Dict[str, np.ndarray], runtimes: Dict[str, float]) -> Dict[str, Dict[str, float]]:
    """Return final objective gaps and absolute errors for every algorithm."""
    summary = {}
    for name, traj in histories.items():
        summary[name] = {
            "final_theta": float(traj[-1]),
            "final_abs_error": float(np.abs(traj[-1])),
            "final_objective_gap": float(_objective_gap(traj[-1])),
            "runtime_sec": float(runtimes.get(name, float("nan"))),
        }
    return summary


def plot_histories(
    histories: Dict[str, np.ndarray],
    outer_iters: int,
    save_dir: Path | None,
    show_plots: bool,
) -> None:
    it = np.arange(outer_iters + 1)
    colors = {
        "V-PBGD": "C0",
        "G-PBGD": "C1",
        "RHG": "C2",
        "IAPTT-GM": "C3",
        "PSZO-MinSel": "C4",
    }

    plt.figure(figsize=(8, 5))
    for name, traj in histories.items():
        plt.semilogy(it, _abs_error(traj), label=name, color=colors.get(name))
    plt.xlabel("Iteration")
    plt.ylabel(r"$|\theta_n - \theta^\star|$")
    plt.legend()
    plt.tight_layout()
    if save_dir is not None:
        plt.savefig(save_dir / "optimistic_abs_error.png", dpi=300)
    if show_plots:
        plt.show()
    plt.close()

    plt.figure(figsize=(8, 5))
    for name, traj in histories.items():
        plt.semilogy(it, _objective_gap(traj), label=name, color=colors.get(name))
    plt.xlabel("Iteration")
    plt.ylabel(r"$F(\theta_n) - F^\star$")
    plt.legend()
    plt.tight_layout()
    if save_dir is not None:
        plt.savefig(save_dir / "optimistic_objective_gap.png", dpi=300)
    if show_plots:
        plt.show()
    plt.close()


def save_metrics(save_dir: Path, histories: Dict[str, np.ndarray],
                 summary: Dict[str, Dict[str, float]], runtimes: Dict[str, float]):
    save_dir.mkdir(parents=True, exist_ok=True)
    serialisable = {name: traj.tolist() for name, traj in histories.items()}
    data = {"trajectories": serialisable, "summary": summary, "runtimes": runtimes}
    with (save_dir / "metrics.json").open("w", encoding="utf-8") as fp:
        json.dump(data, fp, indent=2)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimistic synthetic BLO benchmark.")
    parser.add_argument("--dim", type=int, default=2, help="Ambient dimension d.")
    parser.add_argument("--outer-iters", type=int, default=500, help="Number of outer iterations.")
    parser.add_argument("--seed", type=int, default=0, help="PRNG seed for initialisations.")
    parser.add_argument("--save-dir", type=Path, default=None, help="Directory to store figures/metrics.")
    parser.add_argument("--show-plots", action="store_true", help="Display figures interactively.")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-iteration logging.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    histories, runtimes = run_algorithms(
        dim=args.dim,
        outer_iters=args.outer_iters,
        seed=args.seed,
        verbose=not args.quiet,
    )
    summary = summarise(histories, runtimes)
    save_dir = args.save_dir.resolve() if args.save_dir is not None else None
    if save_dir is not None:
        plot_histories(histories, args.outer_iters, save_dir, args.show_plots)
        save_metrics(save_dir, histories, summary, runtimes)
        print(f"[INFO] Stored figures and metrics in {save_dir}")
    else:
        plot_histories(histories, args.outer_iters, None, args.show_plots)
    for alg, stats in summary.items():
        err = stats["final_abs_error"]
        gap = stats["final_objective_gap"]
        runtime = stats.get("runtime_sec", float("nan"))
        print(f"{alg:>12s} | final |θ-θ*|={err:.3e} | F gap={gap:.3e} | runtime={runtime:.2f}s")


if __name__ == "__main__":
    main()
