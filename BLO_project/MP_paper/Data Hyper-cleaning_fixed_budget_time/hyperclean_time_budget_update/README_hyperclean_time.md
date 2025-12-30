# Data hyper-cleaning (MNIST) — time-budget runs

This directory contains the MNIST hyper-cleaning scripts used in Section 6 of the paper.

The original code compared methods using a fixed number of **outer iterations**. The scripts have been updated to also support **fixed wall-clock budgets** (in seconds), so you can compare methods on equal runtime.

## Common CLI flags

Each method script now supports these arguments:

- `--time-budget <seconds>`: Optional. If set, the **training loop** stops once the elapsed wall-clock time reaches this budget. Dataset download / loading is not counted toward the budget.
- `--outer-iters <int>`: Safety cap on the number of outer iterations. If `--time-budget` is set, the time budget typically stops the method earlier.
- `--seed <int>`: Random seed.
- `--pollute-rate <float>`: Training label corruption rate.
- `--log-every-secs <float>`: Log/evaluate at most once every this many seconds.
- `--save-dir <path>`: If set, the script writes `metrics.json` under this directory.

## Run one method with a time budget

Example (60 seconds):

```bash
python Data_hyper_clean_Zeroth_MLP.py \
  --time-budget 60 \
  --pollute-rate 0.8 \
  --save-dir results/pszo_60s
```

## Run all methods and plot curves

Use the driver script `main_compare_hyperclean_time.py` to run all methods sequentially with the same budget and plot:

- `test_acc.png`
- `val_loss.png`
- `f1.png`
- `metrics_all.json` (aggregated)

Example:

```bash
python main_compare_hyperclean_time.py \
  --time-budget 600 \
  --pollute-rate 0.8 \
  --log-every-secs 10 \
  --save-dir results/hyperclean_time
```

### Note on RHG

`dat_hyp_cl_RHG_MLP.py` still relies on your local `hypergrad/` folder (as in the original code). If you want to skip RHG in the driver:

```bash
python main_compare_hyperclean_time.py --time-budget 600 --skip RHG
```
