import ssl
# Disable SSL certificate verification for MNIST download
ssl._create_default_https_context = ssl._create_unverified_context

import torch
import random
import copy  # needed for deep copying the model
import numpy as np
import torch.nn.functional as F
from torchvision.datasets import MNIST
from torchvision import transforms

# -----------------------------
# Hyperparameters
# -----------------------------
seed = 2424
pollute_rate = 0.5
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

# -----------------------------
# Main routine
# -----------------------------
def main():
    # Seeds for reproducibility
    random.seed(seed)
    torch.manual_seed(seed)

    # Load MNIST
    mnist = MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())

    # Split: 5k train, 5k val, 10k test
    tr, val, test = split_data(mnist, 5000, 50, 10000)
    tr.pollute(pollute_rate)
    print(f"Pollute rate: {pollute_rate}")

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
    for itr in range(outer_itr):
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

        # Periodic evaluation
        if itr % 1000 == 0:
            net.eval()
            with torch.no_grad():
                # validation‐loss using our helper
                val_l = val_loss(net, val.data, val.clean_target).item()

                # training and test accuracies
                train_acc = compute_acc(net(tr.data), tr.clean_target)
                test_acc = compute_acc(net(test.data), test.clean_target)

                # F1‐score on cleaning mask
                x_bin = (torch.sigmoid(x) >= 0.5).float()
                prec = (x_bin * mask_clean).sum() / (x_bin.sum() + 1e-8)
                rec  = (x_bin * mask_clean).sum() / (mask_clean.sum() + 1e-8)
                f1   = 2 * prec * rec / (prec + rec + 1e-8)

            print(
                f"Iter {itr:5d}: Loss={val_l:.4f}, "
                f"TrainAcc={train_acc:.2f}%, TestAcc={test_acc:.2f}%, "
                f"Precision={prec:.3f}, Recall={rec:.3f}, F1={f1:.3f}"
            )

if __name__ == '__main__':
    main()
