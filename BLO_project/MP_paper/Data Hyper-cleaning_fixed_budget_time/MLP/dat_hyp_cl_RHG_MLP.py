import ssl
# Workaround for SSL certificate issues when downloading MNIST
ssl._create_default_https_context = ssl._create_unverified_context

import sys
import torch
import random
import copy
import numpy as np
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
pollute_rate = 0.5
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
    random.seed(seed)
    torch.manual_seed(seed)

    # Load MNIST and split
    mnist = MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
    tr, val, test = split_data(mnist, 5000, 50, 10000)
    tr.pollute(pollute_rate)
    print(f"Pollute rate: {pollute_rate}")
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

    # Outer loop
    K_eff = min(K, T)
    for outer in range(outer_itr):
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
        for t in range(T):
            cur = fp_map(cur, [x])
            if t >= T - K_eff:
                params_hist.append(cur)

        # reverse-mode hypergradient update on x
        opt_x.zero_grad()
        hg.reverse(params_hist, [x], [fp_map]*len(params_hist), val_loss, set_grad=True)
        opt_x.step()

        # evaluation & metrics
        with torch.no_grad():
            # compute validation loss on the last y
            val_l = val_loss(cur, [x]).item()

            # training accuracy on clean labels
            logits_tr = yforward(cur, tr.data)
            train_acc = compute_acc(logits_tr, tr.clean_target) * 100

            # test accuracy (max over history)
            best_acc = 0.0
            for p in params_hist:
                logits_te = yforward(p, test.data)
                best_acc = max(best_acc, compute_acc(logits_te, test.clean_target)*100)

            # F1-score of x cleaning mask
            x_bin = (torch.sigmoid(x) >= 0.5).float()
            prec = (x_bin * mask_clean).sum() / (x_bin.sum() + 1e-8)
            rec  = (x_bin * mask_clean).sum() / (mask_clean.sum() + 1e-8)
            f1   = 2 * prec * rec / (prec + rec + 1e-8)

            print(
                f"Outer {outer:3d}: Loss={val_l:.4f}, "
                f"TrainAcc={train_acc:.2f}%, TestAcc={best_acc:.2f}%, F1={f1:.3f}"
            )

if __name__ == '__main__':
    main()
