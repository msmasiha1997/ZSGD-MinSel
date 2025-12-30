# MP\_paper Experiments

This folder contains the code that accompanies the manuscript experiments.
It is split into two independent parts:

1. **Toy example** – the optimistic/pessimistic synthetic BLO problems written in JAX.
2. **Data hyper-cleaning** – the MNIST corruption benchmark and the competing baselines.

The directories are self-contained so that reviewers can run only the part they
are interested in.  Both rely solely on open-source packages that can be
installed with:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Environment

All reported runs were executed on an Apple M1 Pro laptop (`CPU: 10 cores`,
`RAM: 16 GB`) using the integrated Apple GPU (Metal backend).  No CUDA devices
were used; both suites automatically fall back to CPU execution.

## 1. Toy example

- Location: [`Toy example/`](Toy%20example)
- Entry point: [`Toy example/main_compare.py`](Toy%20example/main_compare.py)
- Languages: Python + JAX

```bash
cd Toy\ example
python main_compare.py --dim 2 --outer-iters 500 --save-dir ../results/toy
```

The script runs PSZO-MinSel together with V-PBGD, G-PBGD, RHG, and IAPTT-GM,
stores the trajectories/timings in `../results/toy/metrics.json`, and exports
the two figures that appear in the paper.

Additional notes:

- The script accepts `--dim` for the ambient dimension, `--seed` for reproducible
  initialisations, and `--quiet` to silence per-iteration logging.
- The original modules (e.g. `VPBGD_Jax.py`, `RHG_Jax.py`) remain untouched,
  so the reviewer can fine-tune the inner hyperparameters if desired.

### Runtime sweep

For the wall-clock comparison mentioned in the appendix, use the helper stored
in [`Toy example/time_benchmark/`](Toy%20example/time_benchmark):

```bash
cd Toy\ example/time_benchmark
python time_vs_runtime.py --save-dir ../../results/time_sweep
```

This script sweeps several outer-iteration budgets, logs the runtime of every
baseline, and produces a scatter plot of absolute error versus wall-clock time.

## 2. Data hyper-cleaning

- Location: [`Data Hyper-cleaning/`](Data%20Hyper-cleaning)
- Entry points: the subdirectories contain the reference implementations from
  the literature (RHG, IAPTT-GM, V-PBGD, G-PBGD, Zeroth-order).
- Convenience script: [`G-PBGD_ERM.py`](Data%20Hyper-cleaning/G-PBGD_ERM.py)
  includes `run_compare()` which launches ERM++ and G-PBGD with matched seeds.

Because each baseline used in the MNIST experiments comes from a different
paper, they keep their original training scripts.  The accompanying
[`Data Hyper-cleaning/README.md`](Data%20Hyper-cleaning/README.md) describes the
recommended command lines and reports the pollute-rate settings
(\(p\in\{0.4,0.6,0.8\}\)) used in the paper.

### Fixed time-budget runs

For the experiments that fix the wall-clock budget, see
[`Data Hyper-cleaning_fixed_budget_time/hyperclean_time_budget_update/README_hyperclean_time.md`](Data%20Hyper-cleaning_fixed_budget_time/hyperclean_time_budget_update/README_hyperclean_time.md).
From that directory you can run:

```bash
cd Data\ Hyper-cleaning_fixed_budget_time/hyperclean_time_budget_update
python main_compare_hyperclean_time.py --time-budget 600 --pollute-rate 0.8 --save-dir ../../results/hyperclean_time
```

which sequentially launches the linear and MLP baselines under a 600 s budget
and stores the plots/metrics in `results/hyperclean_time`.

## Results directory

The repository ignores `results/` by default (see `.gitignore`).  Any plots or
CSV/JSON files produced by the commands above will be stored there and can be
safely deleted between runs.
