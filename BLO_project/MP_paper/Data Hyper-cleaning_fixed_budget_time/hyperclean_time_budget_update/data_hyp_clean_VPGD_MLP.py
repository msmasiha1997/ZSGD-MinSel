import ssl
# Disable SSL certificate verification for MNIST download
ssl._create_default_https_context = ssl._create_unverified_context

import torch
import random
import copy  # needed for deep copying the model
import numpy as np
import time
import json
import argparse
from pathlib import Path
import torch.nn.functional as F
from torchvision.datasets import MNIST
from torchvision import transforms

# -----------------------------
# Hyperparameters
# -----------------------------
seed = 2424
pollute_rate = 0.4
lrx = 0.1            # step size for x (data weights)
lry = 0.1            # step size for y (model parameters)
lr_inner = 0.001      # step size for inner updates (omega)
gamma_init = 0.0     # initial penalty constant
gamma_max = 0.2      # maximum penalty constant
gamma_steps = 30000  # iterations to ramp gamma
outer_itr = 10000    # K (outer iterations)
inner_itr = 1        # T (inner iterations)
reg = 0.0            # L2 regularization on model parameters
# -----------------------------
# Device setup
# -----------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# -----------------------------
# Custom Dataset class
# -----------------------------
class Dataset:
    def __init__(self, data, target):
        # Normalize to [0,1]
        self.data = data.float() / 255.0
        self.clean_target = target.clone()
        self.dirty_target = None
        # mask of truly clean examples (1 = clean, 0 = corrupted)
        self.clean_mask = torch.ones(len(target), dtype=torch.float32)

    def pollute(self, rho):
        """Randomly corrupt rho fraction of labels."""
        n = len(self.clean_target)
        idxs = list(range(n))
        random.shuffle(idxs)
        self.dirty_target = self.clean_target.clone()
        for i in idxs[:int(rho * n)]:
            choices = list(range(10))
            choices.remove(int(self.clean_target[i]))
            self.dirty_target[i] = random.choice(choices)
            self.clean_mask[i] = 0.0

    def flatten(self):
        """Flatten image tensors to vectors."""
        self.data = self.data.view(self.data.size(0), -1)

    def to(self, device):
        """Move to device, guarding None targets."""
        self.data = self.data.to(device)
        self.clean_target = self.clean_target.to(device)
        if self.dirty_target is not None:
            self.dirty_target = self.dirty_target.to(device)
        self.clean_mask = self.clean_mask.to(device)

# -----------------------------
# Utility functions
# -----------------------------
def split_data(dataset, train_n, val_n, test_n):
    idxs = list(range(len(dataset)))
    random.shuffle(idxs)
    data, labels = dataset.data, dataset.targets
    return (
        Dataset(data[idxs[:train_n]], labels[idxs[:train_n]]),
        Dataset(data[idxs[train_n:train_n+val_n]], labels[idxs[train_n:train_n+val_n]]),
        Dataset(data[idxs[train_n+val_n:train_n+val_n+test_n]], labels[idxs[train_n+val_n:train_n+val_n+test_n]])
    )

def compute_acc(logits, targets):
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item() * 100

def l2_norm(params):
    return sum(torch.norm(p, 2)**2 for p in params)

# validation‐loss helper
def val_loss(model, data, targets):
    logits = model(data)
    return F.cross_entropy(logits, targets)


def _now(device: torch.device) -> float:
    """Wall-clock time that accounts for CUDA async execution."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="V-PBGD baseline on MNIST data hyper-cleaning (2-layer MLP).")
    p.add_argument("--seed", type=int, default=seed)
    p.add_argument("--pollute-rate", type=float, default=pollute_rate)
    p.add_argument("--outer-iters", type=int, default=outer_itr)
    p.add_argument("--time-budget", type=float, default=None,
                   help="Wall-clock budget in seconds for the training loop (dataset download is excluded).")
    p.add_argument("--log-every-secs", type=float, default=10.0,
                   help="Log/evaluate at most once every this many seconds.")
    p.add_argument("--save-dir", type=str, default=None,
                   help="If set, write metrics.json under this directory.")
    return p.parse_args()

# -----------------------------
# Main routine
# -----------------------------
def main():
    args = parse_args()
    # Seeds for reproducibility
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Load MNIST
    mnist = MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())

    # Split: 5k train, 5k val, 10k test
    tr, val, test = split_data(mnist, 5000, 50, 10000)
    tr.pollute(args.pollute_rate)
    print(f"Pollute rate: {args.pollute_rate}")

    # Flatten and move to device
    for ds in (tr, val, test):
        ds.flatten()
        ds.to(device)

    # Extract clean mask for F1 calculation
    mask_clean = tr.clean_mask

    # Initialize main model y (two-layer MLP) and data weights x
    input_dim = tr.data.size(1)
    net = torch.nn.Sequential(
        torch.nn.Linear(input_dim, 300),
        torch.nn.Sigmoid(),
        torch.nn.Linear(300, 10)
    ).to(device)

    x = torch.zeros(len(tr.data), device=device, requires_grad=True)

    # Create a deep copy of net for inner loop (omega updates)
    net_inner = copy.deepcopy(net)

    # Optimizers: outer (y, x) and inner (net_inner)
    opt_y = torch.optim.SGD(net.parameters(), lr=lry)
    opt_x = torch.optim.SGD([x], lr=lrx)
    opt_inner = torch.optim.SGD(net_inner.parameters(), lr=lr_inner)

    # Gamma schedule
    gamma = gamma_init
    gamma_step = (gamma_max - gamma_init) / gamma_steps

    # Training loops
    # Training loop (time-budgeted)
    start_t = _now(device)
    deadline = None if args.time_budget is None else (start_t + float(args.time_budget))
    next_log_t = 0.0

    history = {
        "algorithm": "V-PBGD",
        "time_sec": [],
        "iter": [],
        "val_loss": [],
        "train_acc": [],
        "test_acc": [],
        "precision": [],
        "recall": [],
        "f1": [],
    }

    def evaluate_and_log(itr: int) -> None:
        net.eval()
        with torch.no_grad():
            elapsed = _now(device) - start_t
            val_l = val_loss(net, val.data, val.clean_target).item()
            train_acc = compute_acc(net(tr.data), tr.clean_target)
            test_acc = compute_acc(net(test.data), test.clean_target)

            x_bin = (torch.sigmoid(x) >= 0.5).float()
            prec = (x_bin * mask_clean).sum() / (x_bin.sum() + 1e-8)
            rec = (x_bin * mask_clean).sum() / (mask_clean.sum() + 1e-8)
            f1 = 2 * prec * rec / (prec + rec + 1e-8)

        history["time_sec"].append(float(elapsed))
        history["iter"].append(int(itr))
        history["val_loss"].append(float(val_l))
        history["train_acc"].append(float(train_acc))
        history["test_acc"].append(float(test_acc))
        history["precision"].append(float(prec))
        history["recall"].append(float(rec))
        history["f1"].append(float(f1))

        print(
            f"[V-PBGD] t={elapsed:7.1f}s | Iter {itr:6d} | "
            f"ValLoss={val_l:.4f} | TrainAcc={train_acc:.2f}% | TestAcc={test_acc:.2f}% | "
            f"P={float(prec):.3f}, R={float(rec):.3f}, F1={float(f1):.3f}"
        )
        net.train()


    last_itr = -1
    for itr in range(int(args.outer_iters)):
        if deadline is not None and _now(device) >= deadline:
            break
        # --- Inner loop: refine net_inner ---
        with torch.no_grad():
            weights = torch.sigmoid(x)
        for _ in range(inner_itr):
            opt_inner.zero_grad()
            logits_tr_inner = net_inner(tr.data)
            ce_inner = F.cross_entropy(logits_tr_inner, tr.dirty_target, reduction='none')
            loss_inner = (weights * ce_inner).mean() + reg * l2_norm(net_inner.parameters())
            loss_inner.backward()
            opt_inner.step()

        # --- Outer loop: update net (y) and x ---
        opt_y.zero_grad()
        opt_x.zero_grad()

        # Validation loss f_y
        f_y = val_loss(net, val.data, val.clean_target)

        # Training loss g_xy
        logits_tr = net(tr.data)
        ce_tr = F.cross_entropy(logits_tr, tr.dirty_target, reduction='none')
        g_xy = (torch.sigmoid(x) * ce_tr).mean() + reg * l2_norm(net.parameters())

        # Virtual loss v_x from net_inner
        logits_v = net_inner(tr.data)
        ce_v = F.cross_entropy(logits_v, tr.dirty_target, reduction='none').detach()
        v_x = (torch.sigmoid(x) * ce_v).mean() + reg * l2_norm(net_inner.parameters()).detach()

        # Penalized objective and decay
        penalty = f_y + gamma * (g_xy - v_x)
        decay = min(1.0/(gamma + 1e-8), 1.0)
        loss = decay * penalty

        # Backpropagate and step
        loss.backward()
        opt_x.step()
        opt_y.step()

        # Update gamma
        gamma = min(gamma_max, gamma + gamma_step)

        last_itr = itr

        elapsed = _now(device) - start_t
        if itr == 0 or elapsed >= next_log_t:
            evaluate_and_log(itr)
            next_log_t = elapsed + max(1e-6, float(args.log_every_secs))

    # Final snapshot (guard outer_iters=0)
    if not history["iter"]:
        evaluate_and_log(0)
    elif last_itr >= 0 and history["iter"][-1] != last_itr:
        evaluate_and_log(last_itr)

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
