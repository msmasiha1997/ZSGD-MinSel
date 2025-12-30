# Data Hyper-cleaning Benchmark

This directory mirrors the MNIST corruption experiments used in the paper.  Each
subdirectory contains the reference implementation of a baseline:

- `RHG/` and `IAPTT-GM/` – reverse/implicit hypergradient methods.
- `V-PBGD/` and `G-PBGD/` – penalty-based bilevel optimisers.
- `Zeorth-order/` – PSZO-MinSel (the zeroth-order approach proposed in the paper).
- `Two-SCALE/` – auxiliary material for ablations.

All scripts automatically download MNIST via `torchvision.datasets.MNIST`.  A
virtual environment with the dependencies listed in `../requirements.txt` is
enough to run them.

## Running the baselines

Every folder contains the original training script used for the tables.  For
example, the V-PBGD MLP experiment can be reproduced with:

```bash
cd V-PBGD
python data_hyp_clean_VPGD.py --network mlp --pollute 0.6
```

The RHG and IAPTT-GM implementations mirror the ones released with their papers.
They expose the main hyperparameters (pollute-rate, number of inner steps,
network type) at the top of the file; edit them to match the desired setting.

## Convenience launcher

The file [`G-PBGD_ERM.py`](../Data%20Hyper-cleaning/G-PBGD_ERM.py) bundles two
helpers:

1. `run_ERM_clean` – ERM++ training with early stopping disabled to provide a
   strong upper bound baseline.
2. `run_compare` – runs ERM++ and G-PBGD with consistent seeds and reports the
   final metrics.

The script is self-contained.  From the `Data Hyper-cleaning` directory:

```bash
python G-PBGD_ERM.py
```

produces the comparison used in the paper.  Modify the dictionaries inside
`run_compare()` to sweep different pollute-rates (`p∈{0.4,0.6,0.8}`) or change
between the linear model and the two-layer MLP.

## Pollute-rates and reporting

For every algorithm we use the same MNIST split (5k train / 50 val / 10k test)
and pollute \(p = 40\%, 60\%, 80\%\) of the training labels.  The scripts log:

- validation loss,
- test accuracy,
- F1 score of the data cleaner (treating clean samples as the positive class).

These metrics are aggregated in the tables shown in the manuscript.

## Fixed-time scripts

For the experiments that equalise wall-clock time across methods, refer to
[`hyperclean_time_budget_update/README_hyperclean_time.md`](hyperclean_time_budget_update/README_hyperclean_time.md).
That directory contains the `main_compare_hyperclean_time.py` driver and the
time-aware versions of every baseline (linear + MLP) used in the main text.
