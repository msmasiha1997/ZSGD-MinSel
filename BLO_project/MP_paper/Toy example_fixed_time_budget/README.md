# Toy Example (Optimistic BLO)

This directory contains the JAX implementations of the optimistic/pessimistic
toy problems used in the manuscript.

## Quick start

```bash
cd Toy\ example
python main_compare.py \
    --dim 2 \
    --outer-iters 500 \
    --save-dir ../results/toy
```

The command reproduces the optimistic benchmark in the paper.  It launches
PSZO-MinSel, V-PBGD, G-PBGD, RHG, and IAPTT-GM with the hyperparameters listed
in the experimental section and writes:

- `optimistic_abs_error.png` – log absolute error versus iteration.
- `optimistic_objective_gap.png` – log \(F(\theta_n)-F^\star\) versus iteration.
- `metrics.json` – trajectories and final summary values.

## Time-based (fixed runtime) comparisons

Comparing baselines purely by **outer iterations** can be misleading because
the per-iteration work differs across methods (especially when contrasting
zeroth-order samplers with first-order hypergradient baselines).  The script
`main_compare_time.py` compares all methods versus a **fixed wall-clock budget**
and also produces a coarse oracle-cost plot.

```bash
python main_compare_time.py \
  --dim 2 \
  --outer-iters 500 \
  --time-budget 10 \
  --save-dir ../results/toy_time
```

This generates:

- `optimistic_abs_error_vs_time.png`
- `optimistic_objective_gap_vs_time.png`
- `optimistic_abs_error_vs_oracle.png`
- `optimistic_objective_gap_vs_oracle.png`
- `metrics_time.json`

### Notes on the oracle-cost axis

The *oracle cost* is a **proxy** that is only meant for qualitative comparison.
Each module counts the dominant primitive it calls per outer iteration:

- **PSZO-MinSel**: number of per-particle evaluations of \(\nabla_x g\) used by LMC.
- **V-PBGD / RHG / IAPTT-GM**: a coarse count of explicit gradient/HVP/JVP calls.
- **G-PBGD**: counts the two top-level reverse-mode gradients of the penalised
  objective per iteration.

The wall-clock plots are the recommended primary comparison.

All algorithms share the same initialisation (`θ₀=1.0`, `x₀~𝒩(0,I_d)`), and the
random seed can be changed via `--seed`.

## Additional configuration

```
--dim <int>             Ambient dimension (d ≥ 2).
--outer-iters <int>     Number of outer iterations (default: 500).
--save-dir <path>       Directory used to store figures/metrics.
--quiet                 Disable per-iteration logging from the baselines.
--show-plots            Also display figures interactively.
```

The baseline modules (`VPBGD_Jax.py`, `GPBGD_Jax.py`, `RHG_Jax.py`,
`IAPTT_GM_Jax.py`, `BLO_zeroth_order_Jax.py`) keep their original `run_*`
entry points for backwards compatibility.  They now also include optional
`*_profile` helpers used by `main_compare_time.py`.
