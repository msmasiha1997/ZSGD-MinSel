import ssl
# Workaround for SSL certificate issues when downloading MNIST
ssl._create_default_https_context = ssl._create_unverified_context

import torch
import random
import numpy as np
import time
import torch.nn.functional as F
from torchvision.datasets import MNIST
from torchvision import transforms

# -----------------------------
# Hyperparameters (no argparse)
# -----------------------------
seed = 2424
pollute_rate = 0.5
lrx = 0.3              # learning rate for x (data weights)
lry = 0.5              # learning rate for y (model parameters)
gamma_init = 0.0       # initial penalty coefficient
gamma_max = 37.0       # maximum penalty coefficient
gamma_argmax_step = 5000  # iterations to ramp gamma
outer_itr = 10000      # number of training iterations
reg = 0.0              # L2 regularization weight

# -----------------------------
# Device setup
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Dataset handling
# -----------------------------
class Dataset:
    def __init__(self, data, target):
        # Normalize to [0,1]
        self.data = data.float() / 255.0
        self.clean_target = target.clone()
        self.dirty_target = None
        # mask of truly clean examples (1 = clean, 0 = corrupted)
        self.clean_mask = torch.ones(len(target), dtype=torch.float32, device=device)

    def pollute(self, rho):
        """Randomly corrupt `rho` fraction of labels."""
        n = len(self.clean_target)
        idxs = list(range(n))
        random.shuffle(idxs)
        self.dirty_target = self.clean_target.clone()
        for i in idxs[:int(rho * n)]:
            choices = list(range(10))
            choices.remove(int(self.clean_target[i]))
            self.dirty_target[i] = random.choice(choices)
            self.clean_mask[i] = 0.0
        self.dirty_target = self.dirty_target.to(device)

    def flatten(self):
        """Flatten images to vectors."""
        self.data = self.data.view(self.data.size(0), -1)

    def to(self, device):
        """Move data and clean_target to device."""
        self.data = self.data.to(device)
        self.clean_target = self.clean_target.to(device)

# -----------------------------
# Utility functions
# -----------------------------
def split_data(dataset, train_n, val_n, test_n, seed):
    random.seed(seed)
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

# -----------------------------
# Main routine
# -----------------------------
def main():
    # Set seeds
    random.seed(seed)
    torch.manual_seed(seed)

    # Load MNIST
    mnist = MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())

    # Split into 5k train, 5k val, 10k test
    tr, val, test = split_data(mnist, 5000, 50, 10000, seed)
    tr.pollute(pollute_rate)
    print(f"Label noise fraction: {pollute_rate}")

    # Flatten and move to device
    for ds in (tr, val, test):
        ds.flatten()
        ds.to(device)

    # Save mask of clean training examples
    mask_clean = tr.clean_mask   # torch tensor on device, 1=clean,0=noisy

    # Input dimension
    input_dim = tr.data.size(1)

    # Initialize two-layer MLP model y and data weights x
    net = torch.nn.Sequential(
        torch.nn.Linear(input_dim, 300),
        torch.nn.Sigmoid(),
        torch.nn.Linear(300, 10)
    ).to(device)

    # data weight parameters x (one per training example)
    x = torch.zeros(len(tr.data), device=device, requires_grad=True)

    # Optimizers
    opt_y = torch.optim.SGD(net.parameters(), lr=lry)
    opt_x = torch.optim.SGD([x], lr=lrx)

    # Gamma schedule
    gamma = gamma_init
    step_gamma = (gamma_max - gamma_init) / gamma_argmax_step

    # Training loop
    for itr in range(outer_itr):
        net.train()
        opt_y.zero_grad()
        opt_x.zero_grad()

        # 1) Validation loss f_y
        logits_val = net(val.data)
        f_y = F.cross_entropy(logits_val, val.clean_target)

        # 2) Weighted training loss g_xy
        logits_tr = net(tr.data)
        ce = F.cross_entropy(logits_tr, tr.dirty_target, reduction='none')
        weights = torch.sigmoid(x)
        g_xy = weights.dot(ce) / len(ce) + reg * l2_norm(net.parameters())

        # 3) Hypergradient norm term
        grads = torch.autograd.grad(g_xy, net.parameters(), create_graph=True)
        grad_norm2 = sum((g**2).sum() for g in grads)

        # 4) Penalized objective and decay
        penalty = f_y + (gamma/2) * grad_norm2
        decay = min(1.0/(gamma + 1e-8), 1.0)
        loss = decay * penalty

        # 5) Backpropagate & update
        loss.backward()
        opt_x.step()
        opt_y.step()

        # 6) Update gamma
        gamma = min(gamma_max, gamma + step_gamma)

        # Periodic logging
        if itr % 1000 == 0:
            net.eval()
            with torch.no_grad():
                # test accuracy
                test_acc = compute_acc(net(test.data), test.clean_target)
                # training accuracy on truly clean labels
                train_acc = compute_acc(net(tr.data), tr.clean_target)

                # binary mask from x
                x_bin = (torch.sigmoid(x) >= 0.5).float()
                # precision: selected ∧ clean / selected
                prec = (x_bin * mask_clean).sum() / (x_bin.sum() + 1e-8)
                # recall: selected ∧ clean / clean
                rec  = (x_bin * mask_clean).sum() / (mask_clean.sum() + 1e-8)
                f1   = 2 * prec * rec / (prec + rec + 1e-8)

                # current loss value
                cur_loss = loss.item()

            print(
                f"Iter {itr:5d}: Loss={cur_loss:.4f}, "
                f"TrainAcc={train_acc:.2f}%, TestAcc={test_acc:.2f}%, "
                f"Precision={prec:.3f}, Recall={rec:.3f}, F1={f1:.3f}"
            )

if __name__ == '__main__':
    main()
