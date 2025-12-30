"""Time- and oracle-cost-based benchmark driver for the optimistic toy problem.

This script complements :mod:`main_compare.py`, which plots progress versus
outer iterations.  Here we record progress versus:

  1) Wall-clock time (seconds)
  2) A coarse oracle-cost proxy (algorithm-specific; see README)

The implementations reuse the *_profile wrappers in each baseline module to:
  - warm up JAX compilation before timing
  - synchronise device computation via ``float(theta)``
  - stop early when a wall-clock budget is reached

Example:

```bash
python main_compare_time.py --dim 2 --outer-iters 500 --time-budget 10 \
  --save-dir results/toy_time
```
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from GPBGD_Jax import run_g_pbgd_profile
from IAPTT_GM_Jax import run_iaptt_gm_profile
from RHG_Jax import run_rhg_profile
from VPBGD_Jax import run_v_pbgd_profile
from BLO_zeroth_order_Jax import run_zero_pbgd_profile


# -----------------------------------------------------------------------------
# Shared helpers
# -----------------------------------------------------------------------------


def hyper_objective(theta: np.ndarray) -> np.ndarray:
    """The optimistic objective F_min(theta) = sqrt(1 + theta^2)."""
    theta = np.asarray(theta)
    return np.sqrt(1.0 + theta**2)


def abs_error(traj: np.ndarray) -> np.ndarray:
    return np.maximum(np.abs(np.asarray(traj)), 1e-16)


def objective_gap(traj: np.ndarray) -> np.ndarray:
    return np.maximum(hyper_objective(np.asarray(traj)) - 1.0, 1e-16)


def sample_at_times(times: np.ndarray, values: np.ndarray, checkpoints: List[float]) -> Dict[str, float]:
    """Left-continuous sampling of `values` at specified time checkpoints."""
    out: Dict[str, float] = {}
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    for t in checkpoints:
        t = float(t)
        if t <= 0:
            out[f"t={t:.3g}s"] = float(values[0])
            continue
        idx = np.searchsorted(times, t, side="right") - 1
        idx = int(np.clip(idx, 0, len(times) - 1))
        out[f"t={t:.3g}s"] = float(values[idx])
    return out


# -----------------------------------------------------------------------------
# Driver
# -----------------------------------------------------------------------------


def run_all(
    dim: int,
    outer_iters: int,
    seed: int,
    time_budget_s: float,
    quiet: bool,
    pszo_seeds: int = 10,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, List[Dict[str, np.ndarray]]]]:
    theta0 = 1.0
    beta0 = 0.1
    base_key = jax.random.PRNGKey(seed)
    key_v, key_gpbgd, key_rhg, key_iaptt, key_pszo = jax.random.split(base_key, 5)
    key_x0 = jax.random.PRNGKey(seed + 12345)
    x0 = jax.random.normal(key_x0, (dim,))
    z0 = jnp.ones(dim)

    print_every = 10_000 if quiet else 50

    results: Dict[str, Dict[str, np.ndarray]] = {}
    measurements: Dict[str, List[Dict[str, np.ndarray]]] = {name: [] for name in
                                                            ("V-PBGD", "G-PBGD", "RHG", "IAPTT-GM", "PSZO-MinSel")}

    results["V-PBGD"] = run_v_pbgd_profile(
        key_v, theta0, x0, outer_iters,
        time_budget_s=time_budget_s,
        quiet=quiet,
        print_every=print_every,
        gamma0=1.0,
        T_inner=10,
        alpha0_theta=1e-4, k0_theta=50.0, p_theta=0.5,
        warmup_steps_theta=10, warmup_alpha0_theta=None, floor_theta=1e-4,
        alpha0_x=1e-4, k0_x=5.0, p_x=0.5,
        warmup_steps_x=10, warmup_alpha0_x=None, floor_x=1e-4,
        beta0=0.1, k0_beta=5.0, p_beta=0.5,
        warmup_steps_beta=0, warmup_beta0=None, floor_beta=1e-5,
    )
    measurements["V-PBGD"].append(results["V-PBGD"])

    results["G-PBGD"] = run_g_pbgd_profile(
        theta0, x0, outer_iters,
        time_budget_s=time_budget_s,
        quiet=quiet,
        print_every=print_every,
        gamma_init=0.0, gamma_max=5.0, gamma_ramp=250,
        alpha0_theta=1e-5, k0_theta=20.0, p_theta=0.2,
        warmup_steps_theta=10, warmup_alpha0_theta=None, floor_theta=1e-5,
        alpha0_x=1e-5, k0_x=20.0, p_x=0.2,
        warmup_steps_x=10, warmup_alpha0_x=None, floor_x=1e-5,
    )
    measurements["G-PBGD"].append(results["G-PBGD"])

    results["RHG"] = run_rhg_profile(
        key_rhg, theta0, x0, outer_iters,
        time_budget_s=time_budget_s,
        quiet=quiet,
        print_every=print_every,
        T=200, K=200,
        alpha0=2e-3, p_alpha=0.5, alpha_floor=1e-5,
        beta0=0.1, p_beta=0.0, beta_floor=1e-4,
        eps=1e-8,
    )
    measurements["RHG"].append(results["RHG"])

    results["IAPTT-GM"] = run_iaptt_gm_profile(
        key_iaptt, theta0, z0, outer_iters,
        time_budget_s=time_budget_s,
        quiet=quiet,
        print_every=print_every,
        T_inner=10,
        gamma_ul=0.0,
        alpha0_theta=0.005, k0_theta=50.0, p_theta=0.2,
        warmup_steps_theta=10, warmup_alpha0_theta=None, floor_theta=1e-4,
        alpha0_z=0.01, k0_z=50.0, p_z=0.2,
        warmup_steps_z=10, warmup_alpha0_z=None, floor_z=1e-4,
        beta0=0.1, k0_beta=50.0, p_beta=0.5,
        warmup_steps_beta=0, warmup_beta0=None, floor_beta=1e-5,
    )
    measurements["IAPTT-GM"].append(results["IAPTT-GM"])

    pszo_runs = []
    for offset in range(max(1, pszo_seeds)):
        rng = jax.random.fold_in(key_pszo, offset)
        meas = run_zero_pbgd_profile(
            rng, theta0, beta0, dim,
            outer_iters=outer_iters,
            time_budget_s=time_budget_s,
            quiet=quiet,
            print_every=print_every,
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
        pszo_runs.append(meas)
    results["PSZO-MinSel"] = pszo_runs[0]
    measurements["PSZO-MinSel"] = pszo_runs

    return results, measurements


def aggregate_results(
    raw_results: Dict[str, List[Dict[str, np.ndarray]]],
    checkpoints: List[float],
) -> Dict[str, Dict[str, np.ndarray]]:
    aggregated: Dict[str, Dict[str, np.ndarray]] = {}
    for name, measurements in raw_results.items():
        times = np.stack([m["time_sec"] for m in measurements], axis=0)
        theta = np.stack([m["theta"] for m in measurements], axis=0)
        errs = abs_error(theta)

        sampled = []
        for t_arr, e_arr in zip(times, errs):
            sampled.append([sample_at_times(t_arr, e_arr, checkpoints)[f"t={c:.3g}s"] for c in checkpoints])
        sampled = np.asarray(sampled, dtype=float)
        mean_err = sampled.mean(axis=0)
        std_err = sampled.std(axis=0, ddof=1) if (name == "PSZO-MinSel" and sampled.shape[0] > 1) else np.zeros_like(mean_err)

        aggregated[name] = {
            "time_sec": np.asarray(checkpoints, dtype=float),
            "mean_abs_error": mean_err,
            "std_abs_error": std_err,
            "theta_histories": theta,
            "time_histories": times,
            "raw_measurements": measurements,
        }
    return aggregated


def plot_curves(
    results: Dict[str, Dict[str, np.ndarray]],
    x_key: str,
    y_key: str | None = None,
    ylabel: str | None = None,
    save_path: Path | None = None,
    show_plots: bool = False,
    mean_key: str | None = None,
    std_key: str | None = None,
) -> None:
    colors = {
        "V-PBGD": "C0",
        "G-PBGD": "C1",
        "RHG": "C2",
        "IAPTT-GM": "C3",
        "PSZO-MinSel": "C4",
    }

    plt.figure(figsize=(8, 5))
    for name, out in results.items():
        x = np.asarray(out[x_key], dtype=float)
        if mean_key is not None:
            y = np.asarray(out[mean_key], dtype=float)
            err = np.asarray(out.get(std_key, np.zeros_like(y)), dtype=float) if std_key else None
        elif y_key is not None:
            y = np.asarray(out[y_key], dtype=float)
            err = None
        else:
            raise ValueError("Either y_key or mean_key must be provided.")

        if x_key == "oracle_cost":
            plt.loglog(x, y, label=name, color=colors.get(name))
        else:
            plt.semilogy(x, y, label=name, color=colors.get(name))
        if err is not None and err.ndim == 1:
            plt.fill_between(x, y - err, y + err, color=colors.get(name), alpha=0.2)
    plt.xlabel("Wall-clock time (s)" if x_key == "time_sec" else "Oracle cost (proxy)")
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=300)
    if show_plots:
        plt.show()
    plt.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Optimistic toy BLO benchmark (time-based).")
    p.add_argument("--dim", type=int, default=2)
    p.add_argument("--outer-iters", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--time-budget", type=float, default=10.0, help="Wall-clock budget per method (seconds).")
    p.add_argument("--checkpoints", type=float, nargs="*", default=[1.0, 3.0, 10.0],
                   help="Time checkpoints (seconds) for summary table.")
    p.add_argument("--save-dir", type=Path, default=None)
    p.add_argument("--show-plots", action="store_true")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--pszo-seeds", type=int, default=10,
                   help="Number of Monte-Carlo seeds for PSZO-MinSel.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    save_dir = args.save_dir.resolve() if args.save_dir is not None else None

    plot_data, measurements = run_all(
        dim=args.dim,
        outer_iters=args.outer_iters,
        seed=args.seed,
        time_budget_s=float(args.time_budget),
        quiet=bool(args.quiet),
        pszo_seeds=max(1, int(args.pszo_seeds)),
    )

    # enrich with metrics
    for out in plot_data.values():
        out["abs_error"] = abs_error(out["theta"])
        out["objective_gap"] = objective_gap(out["theta"])

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    plot_curves(
        plot_data,
        x_key="time_sec",
        y_key="abs_error",
        ylabel=r"$|\theta(t) - \theta^\star|$",
        save_path=None if save_dir is None else save_dir / "optimistic_abs_error_vs_time.png",
        show_plots=bool(args.show_plots),
    )
    plot_curves(
        plot_data,
        x_key="time_sec",
        y_key="objective_gap",
        ylabel=r"$F(\theta(t)) - F^\star$",
        save_path=None if save_dir is None else save_dir / "optimistic_objective_gap_vs_time.png",
        show_plots=bool(args.show_plots),
    )

    plot_curves(
        plot_data,
        x_key="oracle_cost",
        y_key="abs_error",
        ylabel=r"$|\theta - \theta^\star|$",
        save_path=None if save_dir is None else save_dir / "optimistic_abs_error_vs_oracle.png",
        show_plots=bool(args.show_plots),
    )
    plot_curves(
        plot_data,
        x_key="oracle_cost",
        y_key="objective_gap",
        ylabel=r"$F(\theta) - F^\star$",
        save_path=None if save_dir is None else save_dir / "optimistic_objective_gap_vs_oracle.png",
        show_plots=bool(args.show_plots),
    )

    # Summary at fixed time checkpoints
    checkpoints = [float(t) for t in args.checkpoints]
    # Clip checkpoints to the budget to avoid confusion
    checkpoints = [min(float(args.time_budget), t) for t in checkpoints]
    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for name, runs in measurements.items():
        if not runs:
            continue
        abs_samples = []
        gap_samples = []
        final_errs = []
        final_gaps = []
        for run in runs:
            abs_err = abs_error(run["theta"])
            gaps = objective_gap(run["theta"])
            abs_samples.append([sample_at_times(run["time_sec"], abs_err, [c])[f"t={c:.3g}s"] for c in checkpoints])
            gap_samples.append([sample_at_times(run["time_sec"], gaps, [c])[f"t={c:.3g}s"] for c in checkpoints])
            final_errs.append(float(abs_err[-1]))
            final_gaps.append(float(gaps[-1]))
        abs_samples = np.asarray(abs_samples, dtype=float)
        gap_samples = np.asarray(gap_samples, dtype=float)
        final_errs = np.asarray(final_errs, dtype=float)
        final_gaps = np.asarray(final_gaps, dtype=float)
        is_random = name == "PSZO-MinSel"

        summary[name] = {
            "abs_error": {
                f"t={c:.3g}s": {
                    "mean": float(abs_samples[:, i].mean()),
                    "std": float(abs_samples[:, i].std(ddof=1)) if is_random and abs_samples.shape[0] > 1 else 0.0,
                }
                for i, c in enumerate(checkpoints)
            },
            "objective_gap": {
                f"t={c:.3g}s": {
                    "mean": float(gap_samples[:, i].mean()),
                    "std": float(gap_samples[:, i].std(ddof=1)) if is_random and gap_samples.shape[0] > 1 else 0.0,
                }
                for i, c in enumerate(checkpoints)
            },
            "final": {
                "abs_error_mean": float(final_errs.mean()),
                "abs_error_std": float(final_errs.std(ddof=1)) if is_random and final_errs.size > 1 else 0.0,
                "objective_gap_mean": float(final_gaps.mean()),
                "objective_gap_std": float(final_gaps.std(ddof=1)) if is_random and final_gaps.size > 1 else 0.0,
                "runtime_sec": float(runs[0]["time_sec"][-1]),
                "time_per_iter": float(runs[0]["time_sec"][-1] / max(1, len(runs[0]["theta"]) - 1)),
                "final_oracle_cost": float(runs[0]["oracle_cost"][-1]),
            },
        }

    # save
    if save_dir is not None:
        serialisable = {
            name: {k: np.asarray(v).tolist() for k, v in out.items()}
            for name, out in plot_data.items()
        }
        with (save_dir / "metrics_time.json").open("w", encoding="utf-8") as fp:
            json.dump({"results": serialisable, "summary": summary}, fp, indent=2)
        print(f"[INFO] Stored time/cost figures and metrics in {save_dir}")

    # console table
    print("\n=== Fixed-time summary (left-continuous sampling) ===")
    for name in ["PSZO-MinSel", "V-PBGD", "G-PBGD", "RHG", "IAPTT-GM"]:
        if name not in summary:
            continue
        line = f"{name:>12s} | "
        for t in checkpoints:
            k = f"t={t:.3g}s"
            stats = summary[name]["objective_gap"][k]
            line += f"gap@{t:.3g}s={stats['mean']:.5f}±{stats['std']:.5f}  "
        line += (f"| final t={summary[name]['final']['runtime_sec']:.2f}s, "
                 f"time/iter={summary[name]['final']['time_per_iter']:.8f}s, "
                 f"|θ-θ*|={summary[name]['final']['abs_error_mean']:.5f}"
                 f"±{summary[name]['final']['abs_error_std']:.5f}")
        print(line)


if __name__ == "__main__":
    main()
