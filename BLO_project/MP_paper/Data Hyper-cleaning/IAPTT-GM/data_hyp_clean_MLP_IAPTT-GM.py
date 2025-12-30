# iaptt_gm_hyperclean.py
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import torch
import torch.nn.functional as F
import random
import numpy as np
from torchvision.datasets import MNIST
from torchvision import transforms

# -----------------------------
# Hyperparameters
# -----------------------------
seed = 2424

pollute_rate = 0.8          # training label noise (rho)
val_pollute_rate = 0        # optional: add noise to validation labels
use_noisy_val_for_y_loss = True

# Outer stepsizes for upper x and initialization z
lrx = 0.10                  # step for x (data weights, logits before sigmoid)
lrz = 0.10                  # step for z (init of follower y)

# Lower-level (follower) inner dynamics
K_inner = 5                 # number of GD steps for follower y (PTT scans 1..K)
lr_inner = 0.01             # step for follower y updates
reg = 0.0                   # L2 regularization on y

outer_itr = 5000            # number of outer iterations
eval_every = 100

# -----------------------------
# Device
# -----------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# -----------------------------
# Dataset utilities
# -----------------------------
class Dataset:
    def __init__(self, data, target):
        self.data = data.float() / 255.0
        self.clean_target = target.clone()
        self.dirty_target = None
        self.clean_mask = torch.ones(len(target), dtype=torch.float32)

    def pollute(self, rho):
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
        self.data = self.data.view(self.data.size(0), -1)

    def to(self, device):
        self.data = self.data.to(device)
        self.clean_target = self.clean_target.to(device)
        if self.dirty_target is not None:
            self.dirty_target = self.dirty_target.to(device)
        self.clean_mask = self.clean_mask.to(device)

def split_data(dataset, train_n, val_n, test_n):
    idxs = list(range(len(dataset)))
    random.shuffle(idxs)
    data, labels = dataset.data, dataset.targets
    return (
        Dataset(data[idxs[:train_n]], labels[idxs[:train_n]]),
        Dataset(data[idxs[train_n:train_n+val_n]], labels[idxs[train_n:train_n+val_n]]),
        Dataset(data[idxs[train_n+val_n:train_n+val_n+test_n]],
                labels[idxs[train_n+val_n:train_n+val_n+test_n]])
    )

def compute_acc(logits, targets):
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item() * 100.0

def targets_for_val(ds, use_noisy: bool):
    if use_noisy and (ds.dirty_target is not None):
        return ds.dirty_target
    return ds.clean_target

# -----------------------------
# Model & functional helpers
# -----------------------------
class TwoLayerMLP(torch.nn.Module):
    def __init__(self, d_in, d_hidden=300, d_out=10):
        super().__init__()
        self.fc1 = torch.nn.Linear(d_in, d_hidden)
        self.act = torch.nn.Sigmoid()
        self.fc2 = torch.nn.Linear(d_hidden, d_out)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))

def l2_norm(params_list):
    return sum((p**2).sum() for p in params_list)

def functional_forward(x, params):
    # params order: W1, b1, W2, b2
    W1, b1, W2, b2 = params
    h = torch.sigmoid(x @ W1.t() + b1)
    return h @ W2.t() + b2

def params_from_net(net):
    return [net.fc1.weight.detach().clone(),
            net.fc1.bias.detach().clone(),
            net.fc2.weight.detach().clone(),
            net.fc2.bias.detach().clone()]

def to_parameters(tensors):
    # wrap as leaf Parameters for optimizers
    return [torch.nn.Parameter(t.detach().clone(), requires_grad=True) for t in tensors]

def copy_into_net(net, params):
    with torch.no_grad():
        net.fc1.weight.copy_(params[0])
        net.fc1.bias.copy_(params[1])
        net.fc2.weight.copy_(params[2])
        net.fc2.bias.copy_(params[3])

# -----------------------------
# Losses f (LL) and F (UL)
# -----------------------------
def f_LL(x_logits, y_params, tr_data, tr_dirty):
    # follower objective: weighted CE over noisy train + L2
    w = torch.sigmoid(x_logits)              # weights in [0,1], shape [n_tr]
    logits = functional_forward(tr_data, y_params)
    ce = F.cross_entropy(logits, tr_dirty, reduction='none')
    loss = (w * ce).mean() + reg * l2_norm(y_params)
    return loss

def F_UL(y_params, val_data, val_targets):
    logits = functional_forward(val_data, y_params)
    return F.cross_entropy(logits, val_targets)

# -----------------------------
# IAPTT-GM main
# -----------------------------
def main():
    # seeds
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    # data
    mnist = MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
    tr, val, _ = split_data(mnist, 5000, 50, 10000)
    tr.pollute(pollute_rate)
    actual_noise_tr = float((tr.dirty_target != tr.clean_target).float().mean())
    print(f"Train noise req={pollute_rate}, actual={actual_noise_tr:.3f}")

    if val_pollute_rate > 0.0:
        val.pollute(val_pollute_rate)
        actual_noise_val = float((val.dirty_target != val.clean_target).float().mean())
        print(f"Val noise req={val_pollute_rate}, actual={actual_noise_val:.3f}")
    else:
        print("Validation kept clean.")

    test_ds = MNIST(root='./data', train=False, download=True, transform=transforms.ToTensor())
    test = Dataset(test_ds.data, test_ds.targets)

    for ds in (tr, val, test):
        ds.flatten(); ds.to(device)

    input_dim = tr.data.size(1)

    # Only used for evaluation copies
    eval_net = TwoLayerMLP(input_dim).to(device).train()

    # Upper variables: x (weights logits), z (init for y)
    x_logits = torch.nn.Parameter(torch.zeros(len(tr.data), device=device), requires_grad=True)
    z_params = to_parameters(params_from_net(eval_net))  # initialization auxiliary

    # Optimizers for x and z
    opt_x = torch.optim.SGD([x_logits], lr=lrx)
    opt_z = torch.optim.SGD(z_params, lr=lrz)

    # Precompute which val labels to use in F (UL)
    val_targets_for_F = targets_for_val(val, use_noisy_val_for_y_loss)

    # Training
    for itr in range(outer_itr):
        # ----- Build follower trajectory y_1..y_K starting from y_0 = z -----
        yk = [p for p in z_params]  # y_0 (list of Tensors with grad)
        traj_params = []
        traj_Fvals  = []

        for k in range(K_inner):
            # gradient step on f(x, y_k)
            loss_LL = f_LL(x_logits, yk, tr.data, tr.dirty_target)
            grads = torch.autograd.grad(loss_LL, yk, create_graph=True)
            # y_{k+1} = y_k - lr_inner * grad
            yk = [param - lr_inner * g for param, g in zip(yk, grads)]
            # pessimistic trajectory valuation: F(x, y_{k+1})
            F_val = F_UL(yk, val.data, val_targets_for_F)
            traj_params.append(yk)
            traj_Fvals.append(F_val)

        # ----- Pessimistic Trajectory Truncation: select worst (max F) -----
        with torch.no_grad():
            vals = torch.stack([v.detach() for v in traj_Fvals])
            kbar = int(torch.argmax(vals).item())   # index in [0..K_inner-1]
        y_star = traj_params[kbar]
        F_star = traj_Fvals[kbar]                   # scalar with graph to x & z via inner steps

        # ----- Upper updates: x_{t+1}, z_{t+1} by ∇F(x, y_{k̄})
        opt_x.zero_grad(); opt_z.zero_grad()
        F_star.backward()
        opt_x.step(); opt_z.step()

        # ----- Periodic evaluation (FIXED: make eval y-steps require grad) -----
        if itr % eval_every == 0:
            # Start from current z; do lightweight, no-graph-through-time eval
            yk_eval = [p.detach().clone().requires_grad_(True) for p in z_params]
            best_k, best_val = 0, None

            for k in range(K_inner):
                # LL loss (detach x so eval doesn't backprop to x)
                ll = f_LL(x_logits.detach(), yk_eval, tr.data, tr.dirty_target)

                # grads wrt current yk_eval
                grads_eval = torch.autograd.grad(ll, yk_eval, create_graph=False)

                # take one y-step WITHOUT building a full graph
                with torch.no_grad():
                    yk_eval = [p - lr_inner * g for p, g in zip(yk_eval, grads_eval)]

                # re-enable grad for next step
                yk_eval = [p.detach().clone().requires_grad_(True) for p in yk_eval]

                # compute UL value at this truncated step
                cur_val = F_UL(yk_eval, val.data, val_targets_for_F).item()
                if (best_val is None) or (cur_val > best_val):
                    best_val = cur_val
                    best_k = k
                    y_best_eval = [p.detach().clone() for p in yk_eval]

            # materialize a net from the worst-step params and evaluate metrics
            copy_into_net(eval_net, y_best_eval)
            eval_net.eval()
            with torch.no_grad():
                tr_acc  = compute_acc(eval_net(tr.data), tr.clean_target)
                te_acc  = compute_acc(eval_net(test.data), test.clean_target)
                val_clean = F.cross_entropy(eval_net(val.data), val.clean_target).item()
                val_noisy = (F.cross_entropy(eval_net(val.data),
                                             val.dirty_target).item()
                             if val.dirty_target is not None else float('nan'))

                w = torch.sigmoid(x_logits)
                mask_clean = tr.clean_mask
                x_bin = (w >= 0.5).float()
                tp = (x_bin * mask_clean).sum()
                prec = tp / (x_bin.sum() + 1e-8)
                rec  = tp / (mask_clean.sum() + 1e-8)
                f1   = 2 * prec * rec / (prec + rec + 1e-8)
                clean = mask_clean; corr = 1.0 - clean
                w_clean = (w * clean).sum() / (clean.sum() + 1e-8)
                w_corr  = (w * corr ).sum() / (corr.sum()  + 1e-8)

            print(
                f"[IAPTT-GM] Iter {itr:5d} | "
                f"val_clean={val_clean:.4f}, val_noisy={val_noisy:.4f}, "
                f"k_bar={best_k+1}/{K_inner} | "
                f"TrainAcc={tr_acc:.2f}%, TestAcc={te_acc:.2f}%, "
                f"Precision={prec:.3f}, Recall={rec:.3f}, F1={f1:.3f}, "
                f"w_clean={w_clean:.3f}, w_corr={w_corr:.3f}"
            )
            eval_net.train()

if __name__ == "__main__":
    main()
