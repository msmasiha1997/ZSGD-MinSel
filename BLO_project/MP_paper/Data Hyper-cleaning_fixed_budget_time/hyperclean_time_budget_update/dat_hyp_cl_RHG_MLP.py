import ssl
# Workaround for SSL certificate issues when downloading MNIST
ssl._create_default_https_context = ssl._create_unverified_context

import sys
import torch
import random
import copy
import numpy as np
import time
import json
import argparse
from pathlib import Path
import torch.nn.functional as F
from torchvision.datasets import MNIST
from torchvision import transforms

# Add hypergrad module from 'hypergrad' folder
sys.path.append('hypergrad')
import hypergrad as hg  # reverse-mode hypergradient computation

# -----------------------------
# Hyperparameters
# -----------------------------
seed = 2424
pollute_rate = 0.4
outer_itr = 100        # number of outer RHG steps
T = 500                # total inner GD steps
K = 500                # number of steps for reverse-mode (<= T)
lr = 1e-3              # step size for inner SGD on y
lr_inner = 0.1         # step size for hyperparameter x
reg = 0.0              # L2 regularization weight on model params

# -----------------------------
# Device setup
# -----------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _now(device: torch.device) -> float:
    """Wall-clock time that accounts for CUDA async execution."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RHG baseline on MNIST data hyper-cleaning (2-layer MLP).")
    p.add_argument("--seed", type=int, default=seed)
    p.add_argument("--pollute-rate", type=float, default=pollute_rate)
    p.add_argument("--outer-iters", type=int, default=outer_itr)
    p.add_argument("--time-budget", type=float, default=None,
                   help="Wall-clock budget in seconds for the outer loop (dataset download is excluded).")
    p.add_argument("--log-every-secs", type=float, default=10.0,
                   help="Log/evaluate at most once every this many seconds.")
    p.add_argument("--T", type=int, default=T)
    p.add_argument("--K", type=int, default=K)
    p.add_argument("--save-dir", type=str, default=None,
                   help="If set, write metrics.json under this directory.")
    return p.parse_args()

# -----------------------------
# Dataset class
# -----------------------------
class Dataset:
    def __init__(self, data, target):
        self.data = data.float() / 255.0
        self.clean_target = target.clone()
        self.dirty_target = None
        # mask of truly clean examples (1 = clean, 0 = corrupted)
        self.clean_mask = np.ones(len(target), dtype=np.float32)
        self.rho = None

    def pollute(self, rho):
        n = len(self.clean_target)
        idxs = list(range(n)); random.shuffle(idxs)
        self.dirty_target = self.clean_target.clone()
        for i in idxs[:int(rho * n)]:
            choices = list(range(10)); choices.remove(int(self.clean_target[i]))
            self.dirty_target[i] = random.choice(choices)
            self.clean_mask[i] = 0.0
        self.rho = rho

    def flatten(self):
        self.data = self.data.view(self.data.size(0), -1)

    def to(self, device):
        self.data = self.data.to(device)
        self.clean_target = self.clean_target.to(device)
        if self.dirty_target is not None:
            self.dirty_target = self.dirty_target.to(device)

# -----------------------------
# Utility functions
# -----------------------------
def split_data(dataset, train_n, val_n, test_n):
    idxs = list(range(len(dataset))); random.shuffle(idxs)
    data, labels = dataset.data, dataset.targets
    return (
        Dataset(data[idxs[:train_n]], labels[idxs[:train_n]]),
        Dataset(data[idxs[train_n:train_n+val_n]], labels[idxs[train_n:train_n+val_n]]),
        Dataset(data[idxs[train_n+val_n:train_n+val_n+test_n]], labels[idxs[train_n+val_n:train_n+val_n+test_n]])
    )

def compute_acc(logits, targets):
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()

# -----------------------------
# Main routine with closures for fp_map and val_loss
# -----------------------------
def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Load MNIST and split
    mnist = MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
    tr, val, test = split_data(mnist, 5000, 100, 10000)
    tr.pollute(args.pollute_rate)
    print(f"Pollute rate: {args.pollute_rate}")
    for ds in (tr, val, test):
        ds.flatten()
        ds.to(device)

    # Save clean-mask as tensor
    mask_clean = torch.tensor(tr.clean_mask, device=device)

    # Initialize hyperparameter x and its optimizer
    x = torch.zeros(len(tr.data), device=device, requires_grad=True)
    opt_x = torch.optim.SGD([x], lr=lr_inner)

    # Functional forward for two-layer MLP
    def yforward(params, data):
        # params: [w1, b1, w2, b2]
        w1, b1, w2, b2 = params
        h = torch.sigmoid(F.linear(data, w1, b1))
        return F.linear(h, w2, b2)

    # fp_map: one inner SGD step on y
    def fp_map(params, hparams):
        cur_x = hparams[0]
        logits = yforward(params, tr.data)
        ce = F.cross_entropy(logits, tr.dirty_target, reduction='none')
        loss_y = (torch.sigmoid(cur_x) * ce).mean() + reg * sum(torch.norm(p,2)**2 for p in params)
        grads = torch.autograd.grad(loss_y, params, create_graph=True)
        return [p - lr * g for p, g in zip(params, grads)]

    # val_loss for hypergradient and reporting
    def val_loss(params, hparams):
        logits = yforward(params, val.data)
        return F.cross_entropy(logits, val.clean_target)

    # Time-budgeted outer loop (timer starts AFTER data/x setup)
    start_t = _now(device)
    deadline = None if args.time_budget is None else (start_t + float(args.time_budget))
    next_log_t = 0.0

    history = {
        "algorithm": "RHG",
        "time_sec": [],
        "iter": [],
        "val_loss": [],
        "train_acc": [],
        "test_acc": [],
        "precision": [],
        "recall": [],
        "f1": [],
    }

    def evaluate_and_log(outer: int, cur_params, params_hist) -> None:
        with torch.no_grad():
            elapsed = _now(device) - start_t
            val_l = val_loss(cur_params, [x]).item()
            logits_tr = yforward(cur_params, tr.data)
            train_acc = compute_acc(logits_tr, tr.clean_target) * 100

            # test accuracy: max over last K steps (as in the original script)
            best_acc = 0.0
            params_for_eval = params_hist if len(params_hist) > 0 else [cur_params]
            for p in params_for_eval:
                logits_te = yforward(p, test.data)
                best_acc = max(best_acc, compute_acc(logits_te, test.clean_target) * 100)

            x_bin = (torch.sigmoid(x) >= 0.5).float()
            prec = (x_bin * mask_clean).sum() / (x_bin.sum() + 1e-8)
            rec = (x_bin * mask_clean).sum() / (mask_clean.sum() + 1e-8)
            f1 = 2 * prec * rec / (prec + rec + 1e-8)

        history["time_sec"].append(float(elapsed))
        history["iter"].append(int(outer))
        history["val_loss"].append(float(val_l))
        history["train_acc"].append(float(train_acc))
        history["test_acc"].append(float(best_acc))
        history["precision"].append(float(prec))
        history["recall"].append(float(rec))
        history["f1"].append(float(f1))

        print(
            f"[RHG] t={elapsed:7.1f}s | Outer {outer:4d} | "
            f"ValLoss={val_l:.4f} | TrainAcc={train_acc:.2f}% | TestAcc={best_acc:.2f}% | "
            f"P={float(prec):.3f}, R={float(rec):.3f}, F1={float(f1):.3f}"
        )

    # Outer loop
    K_eff = min(int(args.K), int(args.T))
    last_outer = -1
    for outer in range(int(args.outer_iters)):
        if deadline is not None and _now(device) >= deadline:
            break
        # init two-layer MLP y
        net = torch.nn.Sequential(
            torch.nn.Linear(tr.data.size(1), 300),
            torch.nn.Sigmoid(),
            torch.nn.Linear(300, 10)
        ).to(device)
        params = list(net.parameters())

        # inner GD to collect history
        params_hist = []
        cur = params
        for t in range(int(args.T)):
            cur = fp_map(cur, [x])
            if t >= int(args.T) - K_eff:
                params_hist.append(cur)

        # reverse-mode hypergradient update on x
        opt_x.zero_grad()
        hg.reverse(params_hist, [x], [fp_map]*len(params_hist), val_loss, set_grad=True)
        opt_x.step()

        last_outer = outer
        elapsed = _now(device) - start_t
        if outer == 0 or elapsed >= next_log_t:
            evaluate_and_log(outer, cur, params_hist)
            next_log_t = elapsed + max(1e-6, float(args.log_every_secs))

    # Final snapshot
    if not history["iter"]:
        # no progress; report the initial x and a fresh random init y
        net0 = torch.nn.Sequential(
            torch.nn.Linear(tr.data.size(1), 300),
            torch.nn.Sigmoid(),
            torch.nn.Linear(300, 10)
        ).to(device)
        params0 = list(net0.parameters())
        evaluate_and_log(0, params0, [params0])
    elif last_outer >= 0 and history["iter"][-1] != last_outer:
        evaluate_and_log(last_outer, cur, params_hist)

    history["total_time_sec"] = float(_now(device) - start_t)
    history["iters_completed"] = int(history["iter"][-1]) if history["iter"] else 0
    history["args"] = vars(args)

    if args.save_dir:
        out_dir = Path(args.save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "metrics.json"
        with out_path.open("w") as f:
            json.dump(history, f, indent=2)
        print(f"Saved metrics to {out_path}")

if __name__ == '__main__':
    main()
