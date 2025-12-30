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
`IAPTT_GM_Jax.py`, `BLO_zeroth_order_Jax.py`) are untouched to keep backwards
compatibility with earlier experiments.  Advanced users can edit those files or
re-import the functions in a custom notebook to explore other hyperparameters.
