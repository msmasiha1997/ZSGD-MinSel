import ssl
ssl._create_default_https_context = ssl._create_default_https_context

import torch
import torch.nn.functional as F
import random
from torchvision.datasets import MNIST
from torchvision import transforms
import copy

# -----------------------------
# Hyperparameters
# -----------------------------
seed         = 2424
n_tr, n_val, n_te = 5000, 5000, 10000
k_subset    = n_tr // 2    # select half of the training examples

lry         = 0.1          # learning rate for y (model)
lrx         = 0.1          # (unused, x never moves)
lr_inner    = 0.01         # learning rate for inner net_inner
outer_itr   = 5000
inner_itr   = 1
reg         = 0.0

gamma_init  = 0.0
gamma_max   = 0.2
gamma_steps = 30000

# -----------------------------
# Device
# -----------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# -----------------------------
# Helpers
# -----------------------------
def compute_acc(model, X, y):
    return (model(X).argmax(dim=1) == y).float().mean().item() * 100

def l2_norm(params):
    return sum(torch.norm(p,2)**2 for p in params)

def val_loss(model, X, y):
    return F.cross_entropy(model(X), y)

def topk_mask(x, k):
    """Return a binary mask of size x.shape[0] with ones at the top-k entries of x."""
    _, idx = torch.topk(x, k)
    m = torch.zeros_like(x)
    m[idx] = 1.0
    return m

# -----------------------------
# Build a 2-layer MLP
# -----------------------------
def make_mlp(input_dim, hidden=300):
    return torch.nn.Sequential(
        torch.nn.Linear(input_dim, hidden),
        torch.nn.Sigmoid(),
        torch.nn.Linear(hidden, 10)
    ).to(device)

# -----------------------------
# V-PBGD with discrete top-k subset
# -----------------------------
def main():
    random.seed(seed)
    torch.manual_seed(seed)

    # 1) Load MNIST and split indices
    mn = MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
    idxs = torch.randperm(len(mn.data))
    tr_idx  = idxs[:n_tr]
    val_idx = idxs[n_tr:n_tr+n_val]
    te_idx  = idxs[n_tr+n_val:n_tr+n_val+n_te]

    X_tr = mn.data[tr_idx].float().view(n_tr, -1).to(device)/255.0
    y_tr = mn.targets[tr_idx].to(device)
    X_val= mn.data[val_idx].float().view(n_val, -1).to(device)/255.0
    y_val= mn.targets[val_idx].to(device)
    X_te = mn.data[te_idx].float().view(n_te, -1).to(device)/255.0
    y_te = mn.targets[te_idx].to(device)

    # 2) Initialize models and hyperparameter x
    input_dim = X_tr.size(1)
    net       = make_mlp(input_dim)
    net_inner = copy.deepcopy(net)

    x     = torch.zeros(n_tr, device=device, requires_grad=True)
    opt_y = torch.optim.SGD(net.parameters(), lr=lry)
    opt_x = torch.optim.SGD([x], lr=lrx)
    opt_i = torch.optim.SGD(net_inner.parameters(), lr=lr_inner)

    gamma      = gamma_init
    step_gamma = (gamma_max - gamma_init) / gamma_steps

    # 3) Bilevel training
    for itr in range(outer_itr):
        # --- Inner loop: train net_inner on the selected subset ---
        m = topk_mask(x, k_subset).detach()  # discrete mask
        with torch.no_grad():
            w = m  # weights are 0/1 mask, no gradient flows
        for _ in range(inner_itr):
            opt_i.zero_grad()
            logits_i = net_inner(X_tr)
            ce_i     = F.cross_entropy(logits_i, y_tr, reduction='none')
            loss_i   = (w * ce_i).sum() / k_subset + reg * l2_norm(net_inner.parameters())
            loss_i.backward()
            opt_i.step()

        # --- Outer loop: update net (y) and x ---
        opt_y.zero_grad()
        opt_x.zero_grad()

        # f_y on validation
        f_y = val_loss(net, X_val, y_val)

        # g_xy on training subset
        logits_tr = net(X_tr)
        ce_tr     = F.cross_entropy(logits_tr, y_tr, reduction='none')
        g_xy      = (m * ce_tr).sum() / k_subset + reg * l2_norm(net.parameters())

        # virtual loss v_x from net_inner
        logits_v = net_inner(X_tr)
        ce_v     = F.cross_entropy(logits_v, y_tr, reduction='none').detach()
        v_x      = (m * ce_v).sum() / k_subset + reg * l2_norm(net_inner.parameters()).detach()

        # penalized objective
        penalty = f_y + gamma * (g_xy - v_x)
        decay   = min(1.0/(gamma+1e-8), 1.0)
        loss    = decay * penalty
        loss.backward()

        # step
        opt_x.step()  # but ∇_x loss = 0 almost everywhere → x stays fixed
        opt_y.step()
        gamma = min(gamma_max, gamma + step_gamma)

        # logging
        if itr % 1000 == 0:
            net.eval()
            with torch.no_grad():
                vloss   = val_loss(net, X_val, y_val).item()
                train_a = compute_acc(net, X_tr, y_tr)
                test_a  = compute_acc(net, X_te, y_te)
            print(f"[{itr:5d}] ValLoss={vloss:.4f}  "
                  f"TrainAcc={train_a:.2f}%  TestAcc={test_a:.2f}%")

    print("Done.")

if __name__ == '__main__':
    main()
