# import ssl
# # Disable SSL certificate verification for MNIST download
# ssl._create_default_https_context = ssl._create_unverified_context

# import torch
# import torch.nn.functional as F
# import random
# import math
# from torchvision.datasets import MNIST
# from torchvision import transforms

# # ----------------------------------------
# # Zeroth-Order Two-Time-Scale PSGD with Gibbs Sampling
# # Data Hyper-Cleaning using original CVaR (max) and 4-point FD outer updates
# # ----------------------------------------

# # ----------------------------------------
# # Zeroth-Order Two-Time-Scale PSGD with Gibbs Sampling
# # Data Hyper-Cleaning using original CVaR (max) and 4-point FD outer updates
# # ----------------------------------------

# # Hyperparameters (tuned)
# seed         = 2424
# device       = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# # data splits
# n_tr         = 5000
# n_val        = 5000
# n_te         = 10000
# pollute_rate = 0.5

# # LMC sampling
# M            = 5        # ↑ more chains gives a better Gibbs approximation
# T_lmc        = 200       # ↓ fewer steps per chain (but more chains)
# eta_lmc0     = 1      # ↓ initial LMC step–size
# gamma_lmc    = 0.2       # slower decay of eta_lmc
# lam          = 0.001       # small temperature to stabilize noise

# # CVaR surrogate
# delta        = 0.1       # keep tail fraction
# # two-time-scale step schedules
# a0           = 1       # ↓ outer x step is smaller
# h0           = 1e-1      # ↑ FD width a bit larger
# alpha        = 0.2       # faster decay of h_n
# beta_exp     = 0.2       # decay outer step after warm-up
# n0           = 1       # no decay for first 100 iters
# eta_beta     = 0.1       # ↑ inner β step–size
# inner_beta   = 20        # ↑ more β-updates per outer

# outer_steps  = 200      # run longer for more convergence
# net_type     = 'linear'
# reg          = 0.0       # no weight decay
# # ----------------------------------------
# # Accuracy helper
# # ----------------------------------------
# def compute_acc(logits, targets):
#     return (logits.argmax(dim=1) == targets).float().mean().item() * 100

# # ----------------------------------------
# # Functional forward for linear model
# # ----------------------------------------
# def forward_theta(theta, data):
#     D_out = 10
#     D_in = data.size(1)
#     w_len = D_out * D_in
#     w = theta[:w_len].view(D_out, D_in)
#     b = theta[w_len:]
#     return data.matmul(w.t()) + b

# # ----------------------------------------
# # Gibbs sampler via Langevin MC on theta
# # ----------------------------------------
# def gibbs_sampler(x, theta0, data_tr, labels_tr, eta_lmc):
#     P = theta0.numel()
#     theta = theta0.unsqueeze(0).repeat(M, 1) + 0.01 * torch.randn(M, P, device=device)
#     theta.requires_grad_(True)
#     for _ in range(T_lmc):
#         grads = torch.zeros_like(theta)
#         for i in range(M):
#             vec = theta[i]
#             logits = forward_theta(vec, data_tr)
#             ce = F.cross_entropy(logits, labels_tr, reduction='none')
#             g_val = (torch.sigmoid(x) * ce).mean()
#             grads[i] = torch.autograd.grad(g_val, vec, retain_graph=True)[0]
#         noise = torch.randn_like(theta) * math.sqrt(2 * eta_lmc * lam)
#         theta = theta - eta_lmc * grads + noise
#         theta = theta.detach().requires_grad_(True)
#     return theta  # shape [M, P]

# # ----------------------------------------
# # Evaluate surrogate φ(x) via Gibbs and original CVaR
# # φ(x) = β + (1/δ) E[max(f_vals - β, 0)]
# # ----------------------------------------
# def eval_phi(x, theta0, data_tr, labels_tr, data_val, labels_val, eta_lmc):
#     y_samps = gibbs_sampler(x.sigmoid(), theta0, data_tr, labels_tr, eta_lmc)
#     f_vals = torch.zeros(M, device=device)
#     for i in range(M):
#         vec = y_samps[i]
#         logits = forward_theta(vec, data_val)
#         f_vals[i] = F.cross_entropy(logits, labels_val)
#     beta = torch.zeros((), device=device)
#     for _ in range(inner_beta):
#         indicator = (f_vals > beta).float()
#         grad_b = 1 - (1 / delta) * indicator.mean()
#         beta = beta - eta_beta * grad_b
#     cvar = beta + (1 / delta) * torch.clamp(f_vals - beta, min=0.0).mean()
#     #cvar=f_vals
#     return cvar

# # ----------------------------------------
# # Main two-scale zero-order optimization
# # ----------------------------------------
# def main():
#     random.seed(seed)
#     torch.manual_seed(seed)

#     # Load MNIST and split
#     mn = MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
#     data, labels = mn.data.float() / 255.0, mn.targets
#     idxs = torch.randperm(len(data), device=device)
#     tr_i, val_i, te_i = idxs[:n_tr], idxs[n_tr:n_tr + n_val], idxs[n_tr + n_val:n_tr + n_val + n_te]
#     data_tr, labels_tr = data[tr_i].view(n_tr, -1).to(device), labels[tr_i].to(device)
#     data_val, labels_val = data[val_i].view(n_val, -1).to(device), labels[val_i].to(device)
#     data_te, labels_te = data[te_i].view(n_te, -1).to(device), labels[te_i].to(device)

#     # Pollute training labels
#     dirty = labels_tr.clone()
#     perm = torch.randperm(n_tr, device=device)
#     k = int(pollute_rate * n_tr)
#     dirty[perm[:k]] = torch.randint(0, 10, (k,), device=device)
#     mask_clean = torch.ones(n_tr, device=device)
#     mask_clean[perm[:k]] = 0
#     labels_dirty = dirty

#     # Initialize model parameters vector θ₀ and data weights x
#     net0 = torch.nn.Linear(data_tr.size(1), 10).to(device)
#     theta0 = torch.cat([net0.weight.view(-1), net0.bias]).detach().to(device)
#     x = torch.zeros(n_tr, device=device)

#     # Define original validation loss function
#     def val_loss(theta, _):
#         logits = forward_theta(theta, data_val)
#         return F.cross_entropy(logits, labels_val)

#     for n in range(outer_steps):
#         # adaptive LMC step-size
#         eta_lmc = eta_lmc0 / (n + 1) ** gamma_lmc
#         # adaptive FD and x step-sizes
#         h_n = h0 / (n + 1) ** alpha
#         a_n = a0 if n < n0 else a0 / (n + 1) ** beta_exp
#         # random direction
#         s = torch.randint(0, 2, (n_tr,), device=device).float() * 2 - 1

#         # 4-point FD of φ at x
#         phis = []
#         for mult in (2, 1, -1, -2):
#             x_c = x + mult * h_n * s
#             phis.append(eval_phi(x_c, theta0, data_tr, labels_dirty, data_val, labels_val, eta_lmc))
#         ψ_m2, ψ_m1, ψ_p1, ψ_p2 = phis[3], phis[2], phis[1], phis[0]
#         d_est = (ψ_m2 - 8 * ψ_m1 + 8 * ψ_p1 - ψ_p2) / (12 * h_n)
#         grad_x = d_est * s
#         #print("d_est:",d_est)
#         # update x
#         x = x - a_n * grad_x

#         if n % 5 == 0:
#             # compute original validation loss via val_loss
#             y_samps = gibbs_sampler(x.sigmoid(), theta0, data_tr, labels_dirty, eta_lmc)
#             val_losses = [val_loss(vec, None).item() for vec in y_samps]
#             orig_val_loss = sum(val_losses) / len(val_losses)
#             #print("len(val_losses):",len(val_losses))

#             # compute train/test accuracy over sampled y
#             best_test_acc = best_train_acc = 0.0
#             for vec in y_samps:
#                 best_test_acc = max(best_test_acc,
#                                     compute_acc(forward_theta(vec, data_te), labels_te))
#                 best_train_acc = max(best_train_acc,
#                                      compute_acc(forward_theta(vec, data_tr), labels_tr))

#             # compute mask metrics
#             x_bin = (x.sigmoid() >= 0.5).float()
#             prec = (x_bin * mask_clean).sum() / (x_bin.sum() + 1e-8)
#             rec  = (x_bin * mask_clean).sum() / (mask_clean.sum() + 1e-8)
#             f1   = 2 * prec * rec / (prec + rec + 1e-8)

#             # report original loss using val_loss
#             print(
#                 f"Iter {n}: Loss={orig_val_loss:.4f}, "
#                 f"TrainAcc={best_train_acc:.2f}%, TestAcc={best_test_acc:.2f}%, "
#                 f"Prec={prec:.3f}, Rec={rec:.3f}, F1={f1:.3f}, "
#                 f"a_n={a_n:.1e}, h_n={h_n:.1e}, eta_lmc={eta_lmc:.1e}"
#             )

# if __name__ == '__main__':
#     main()

# import ssl
# # Disable SSL certificate verification for MNIST download
# ssl._create_default_https_context = ssl._create_unverified_context

# import torch
# import torch.nn.functional as F
# import random
# import math
# from torchvision.datasets import MNIST
# from torchvision import transforms

# # ----------------------------------------
# # Zeroth-Order Two-Time-Scale PSGD with Gibbs Sampling
# # on MNIST with mask x initialized to ground-truth
# # ----------------------------------------

# # Hyperparameters
# seed         = 2424
# device       = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# n_tr, n_val, n_te = 5000, 5000, 10000
# pollute_rate      = 0.5

# # LMC sampling
# M         = 10
# T_lmc     = 200
# eta_lmc0  = 1
# gamma_lmc = 0.2
# lam       = 0

# # CVaR surrogate
# delta      = 0.1
# # Two-time-scale FD schedules
# a0         = 0.1
# h0         = 1e-1
# alpha      = 0.2
# beta_exp   = 0.2
# n0         = 1
# eta_beta   = 0.1
# inner_beta = 20

# outer_steps = 200

# # ----------------------------------------
# # Helpers
# # ----------------------------------------
# def compute_acc(logits, targets):
#     return (logits.argmax(dim=1) == targets).float().mean().item() * 100

# def forward_theta(theta, data):
#     D_out = 10
#     D_in  = data.size(1)
#     w_len = D_out * D_in
#     w = theta[:w_len].view(D_out, D_in)
#     b = theta[w_len:]
#     return data.matmul(w.t()) + b

# def gibbs_sampler(x, theta0, X, Y, eta_lmc):
#     P = theta0.numel()
#     theta = theta0.unsqueeze(0).repeat(M,1) + 0.01*torch.randn(M,P,device=device)
#     theta.requires_grad_(True)
#     for _ in range(T_lmc):
#         grads = torch.zeros_like(theta)
#         for i in range(M):
#             vec    = theta[i]
#             logits = forward_theta(vec, X)
#             ce     = F.cross_entropy(logits, Y, reduction='none')
#             loss_w = (torch.sigmoid(x) * ce).mean()
#             grads[i] = torch.autograd.grad(loss_w, vec, retain_graph=True)[0]
#         noise = torch.randn_like(theta) * math.sqrt(2 * eta_lmc * lam)
#         theta = theta - eta_lmc * grads + noise
#         theta = theta.detach().requires_grad_(True)
#     return theta

# def eval_phi(x, theta0, X_tr, Y_tr, X_val, Y_val, eta_lmc):
#     samps = gibbs_sampler(x, theta0, X_tr, Y_tr, eta_lmc)
#     fvals = torch.zeros(M, device=device)
#     for i in range(M):
#         fvals[i] = F.cross_entropy(forward_theta(samps[i], X_val), Y_val)
#     beta = torch.zeros((), device=device)
#     for _ in range(inner_beta):
#         ind   = (fvals > beta).float()
#         gradb = 1 - (1/delta)*ind.mean()
#         beta  = beta - eta_beta * gradb
#     return beta + (1/delta)*torch.clamp(fvals - beta, min=0.0).mean()

# # ----------------------------------------
# # Main
# # ----------------------------------------
# def main():
#     random.seed(seed)
#     torch.manual_seed(seed)

#     # Load & split MNIST
#     mn = MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
#     idxs    = torch.randperm(len(mn.data))
#     tr_i    = idxs[:n_tr]
#     val_i   = idxs[n_tr:n_tr+n_val]
#     te_i    = idxs[n_tr+n_val:n_tr+n_val+n_te]

#     data_tr   = mn.data[tr_i].float().view(n_tr,-1).to(device)/255.0
#     labels_tr = mn.targets[tr_i].to(device)
#     data_val  = mn.data[val_i].float().view(n_val,-1).to(device)/255.0
#     labels_val= mn.targets[val_i].to(device)
#     data_te   = mn.data[te_i].float().view(n_te,-1).to(device)/255.0
#     labels_te = mn.targets[te_i].to(device)

#     # Pollute training labels & build ground-truth mask
#     dirty = labels_tr.clone()
#     mask_clean = torch.ones(n_tr, device=device)
#     perm = torch.randperm(n_tr, device=device)
#     k = int(pollute_rate * n_tr)
#     dirty[perm[:k]] = torch.randint(0,10,(k,),device=device)
#     mask_clean[perm[:k]] = 0
#     labels_dirty = dirty

#     # Initialize θ₀ from a linear model
#     net0 = torch.nn.Linear(data_tr.size(1), 10).to(device)
#     theta0 = torch.cat([net0.weight.view(-1), net0.bias]).detach().to(device)

#     # **Ground-truth initialization** of x:
#     # x ≈ +5 on clean examples, ≈ −5 on corrupted ones
#     x = torch.empty(n_tr, device=device)
#     x[mask_clean.bool()]  = +5.0
#     x[~mask_clean.bool()] = -5.0
#     x.requires_grad_(True)

#     # Define original validation loss
#     def val_loss(theta):
#         logits = forward_theta(theta, data_val)
#         return F.cross_entropy(logits, labels_val)

#     # Two-time-scale zero-order updates
#     for n in range(outer_steps):

#         eta_lmc = eta_lmc0 / (n+1)**gamma_lmc
#         h_n     = h0      / (n+1)**alpha
#         a_n     = a0 if n < n0 else a0/(n+1)**beta_exp
#         s       = torch.randint(0,2,(n_tr,),device=device).float()*2 - 1

#         # logging
#         if n % 10 == 0:
#             # compute validation loss on a fresh Gibbs sample
#             y_samp = gibbs_sampler(x, theta0, data_tr, labels_dirty, eta_lmc)[0]
#             loss_val = val_loss(y_samp).item()

#             # best train/test acc over M chains
#             y_chains = gibbs_sampler(x, theta0, data_tr, labels_dirty, eta_lmc)
#             train_acc = max(compute_acc(forward_theta(v, data_tr), labels_tr) for v in y_chains)
#             test_acc  = max(compute_acc(forward_theta(v, data_te), labels_te)   for v in y_chains)

#             # mask metrics
#             x_sig = torch.sigmoid(x)
#             prec = ( (x_sig>=0.5).float() * mask_clean ).sum() / ((x_sig>=0.5).float().sum()+1e-8)
#             rec  = ( (x_sig>=0.5).float() * mask_clean ).sum() / (mask_clean.sum()+1e-8)
#             f1   = 2*prec*rec/(prec+rec+1e-8)

#             print(f"Iter {n:3d} | ValLoss={loss_val:.4f} | "
#                   f"TrainAcc={train_acc:.2f}% | TestAcc={test_acc:.2f}% | "
#                   f"P={prec:.3f}, R={rec:.3f}, F1={f1:.3f}")
        

#         # 4-point FD on φ
#         phis = []
#         for m in (2,1,-1,-2):
#             xc = x + m * h_n * s
#             phis.append(eval_phi(xc, theta0, data_tr, labels_dirty, data_val, labels_val, eta_lmc))
#         ψ_m2,ψ_m1,ψ_p1,ψ_p2 = phis[3],phis[2],phis[1],phis[0]
#         d_est = (ψ_m2 - 8*ψ_m1 + 8*ψ_p1 - ψ_p2) / (12*h_n)

#         # update x
#         x = x - a_n * d_est * s
#         x = x.detach().requires_grad_(True)

        

# if __name__=='__main__':
#     main()




import ssl
# Disable SSL certificate verification
ssl._create_default_https_context = ssl._create_unverified_context

import torch
import torch.nn.functional as F
import random
import math
from torchvision.datasets import MNIST
from torchvision import transforms

# ----------------------------------------
# Zeroth‐Order Two‐Time‐Scale PSGD with Gibbs Sampling
# Lower‐Tail CVaR (min‐approx) version
# ----------------------------------------

# Hyperparameters
seed         = 2424
device       = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

n_tr, n_val, n_te = 5000, 50, 10000
pollute_rate      = 0.6

# LMC sampling
M         = 10
T_lmc     = 200
eta_lmc0  = 1.0
gamma_lmc = 0.2
lam       = 0.0

# CVaR surrogate (lower‐tail)
delta      = 0.1
# Two‐time‐scale FD schedules
a0         = 0.1
h0         = 1e-1
alpha      = 0.2
beta_exp   = 0.2
n0         = 1
eta_beta   = 0.1
inner_beta = 20

outer_steps = 200

# ----------------------------------------
# Helpers
# ----------------------------------------
def compute_acc(logits, targets):
    return (logits.argmax(dim=1) == targets).float().mean().item() * 100

def forward_theta(theta, data):
    D_out = 10
    D_in  = data.size(1)
    w_len = D_out * D_in
    w = theta[:w_len].view(D_out, D_in)
    b = theta[w_len:]
    return data.matmul(w.t()) + b

# ----------------------------------------
# Gibbs sampler via Langevin MC on θ
# ----------------------------------------
def gibbs_sampler(x, theta0, X, Y, eta_lmc):
    P = theta0.numel()
    theta = theta0.unsqueeze(0).repeat(M,1) + 0.01*torch.randn(M,P,device=device)
    theta.requires_grad_(True)
    for _ in range(T_lmc):
        grads = torch.zeros_like(theta)
        for i in range(M):
            vec    = theta[i]
            logits = forward_theta(vec, X)
            ce     = F.cross_entropy(logits, Y, reduction='none')
            # loss_w = (torch.sigmoid(x) * ce).mean()
            w = torch.sigmoid(x)
            loss_w = (w * ce).sum() / (w.sum() + 1e-8)
            g = torch.autograd.grad(loss_w, vec, retain_graph=True, allow_unused=True)[0]
            grads[i] = g if g is not None else torch.zeros_like(vec)
        noise = torch.randn_like(theta) * math.sqrt(2 * eta_lmc * lam)
        theta = theta - eta_lmc * grads + noise
        theta = theta.detach().requires_grad_(True)
    return theta

# ----------------------------------------
# Lower‐Tail CVaR surrogate (min‐approx)
# φ(x) = sup_β { β − (1/δ) E[ max(β − f, 0) ] }
# ----------------------------------------
def eval_phi(x, theta0, X_tr, Y_tr, X_val, Y_val, eta_lmc):
    samps = gibbs_sampler(x, theta0, X_tr, Y_tr, eta_lmc)
    fvals = torch.zeros(M, device=device)
    for i in range(M):
        fvals[i] = F.cross_entropy(forward_theta(samps[i], X_val), Y_val)

    # β-update for lower‐tail CVaR
    β = torch.zeros((), device=device)
    for _ in range(inner_beta):
        ind   = (fvals < β).float()              # lower‐tail indicator
        gradb = 1.0 - (1.0/delta) * ind.mean()   # ∂φ/∂β
        β     = β + eta_beta * gradb

    # final surrogate: β − (1/δ) E[max(β − f,0)]
    return β - (1.0/delta) * torch.clamp(β - fvals, min=0.0).mean()


@torch.no_grad()
def cleaner_metrics_topk(x, clean_mask, rho: float):
    """
    Select the top (1-rho) fraction by sigmoid(x) as predicted 'clean' and compute
    precision/recall/F1. Returns (precision, recall, f1, predicted_clean_rate).
    """
    s = torch.sigmoid(x).detach()            # [N] in [0,1]
    n = s.numel()
    k = max(1, min(n, int(round((1.0 - float(rho)) * n))))

    # exact top-k selection (avoids tie-induced >k positives)
    vals, idxs = torch.topk(s, k, largest=True, sorted=True)
    y_pred = torch.zeros_like(s)
    y_pred[idxs] = 1.0

    y_true = clean_mask.float().to(s.device)

    tp = (y_pred * y_true).sum()
    fp = (y_pred * (1.0 - y_true)).sum()
    fn = ((1.0 - y_pred) * y_true).sum()

    precision = (tp / (tp + fp + 1e-8)).item()
    recall    = (tp / (tp + fn + 1e-8)).item()
    f1        = (2.0 * precision * recall / (precision + recall + 1e-8)) if (precision + recall) > 0 else 0.0
    pred_rate = y_pred.mean().item()
    return precision, recall, f1, pred_rate


# ----------------------------------------
# Main
# ----------------------------------------
def main():
    random.seed(seed)
    torch.manual_seed(seed)

    # Load & split MNIST
    mn    = MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
    idxs  = torch.randperm(len(mn.data), device=device)
    tr_i    = idxs[:n_tr]
    val_i   = idxs[n_tr:n_tr+n_val]
    te_i    = idxs[n_tr+n_val:n_tr+n_val+n_te]

    data_tr    = mn.data[tr_i].float().view(n_tr,-1).to(device)/255.0
    labels_tr  = mn.targets[tr_i].to(device)
    data_val   = mn.data[val_i].float().view(n_val,-1).to(device)/255.0
    labels_val = mn.targets[val_i].to(device)
    data_te    = mn.data[te_i].float().view(n_te,-1).to(device)/255.0
    labels_te  = mn.targets[te_i].to(device)

    # Pollute training labels & build ground‐truth mask
    dirty      = labels_tr.clone()
    perm       = torch.randperm(n_tr, device=device)
    k          = int(pollute_rate * n_tr)
    dirty[perm[:k]] = torch.randint(0,10,(k,),device=device)
    mask_clean = torch.ones(n_tr,device=device)
    mask_clean[perm[:k]] = 0.0
    labels_dirty = dirty

    # Initialize θ₀ from a linear model
    net0   = torch.nn.Linear(data_tr.size(1), 10).to(device)
    theta0 = torch.cat([net0.weight.view(-1), net0.bias]).detach().to(device)

    # **Random** init of x around zero
    x = torch.randn(n_tr, device=device) * 0.1
    x.requires_grad_(True)

    # Original validation loss
    def val_loss(theta):
        return F.cross_entropy(forward_theta(theta, data_val), labels_val)

    # Two‐time‐scale zero‐order updates
    for n in range(outer_steps):
        η = eta_lmc0 / (n+1)**gamma_lmc
        h = h0       / (n+1)**alpha
        a = a0 if n<n0 else a0/(n+1)**beta_exp
        s = torch.randint(0,2,(n_tr,),device=device).float()*2 - 1

        # Logging every 10 iters
        if n % 10 == 0:
            # one Gibbs sample for val‐loss
            samp   = gibbs_sampler(x, theta0, data_tr, labels_dirty, η)[0]
            loss_v = val_loss(samp).item()
            # best acc over M samples
            chains = gibbs_sampler(x, theta0, data_tr, labels_dirty, η)
            tr_acc = max(compute_acc(forward_theta(ch,data_tr),labels_tr) for ch in chains)
            te_acc = max(compute_acc(forward_theta(ch,data_te), labels_te) for ch in chains)
            # mask metrics
            # xb   = (torch.sigmoid(x)>=0.5).float()
            # prec = (xb*mask_clean).sum()/(xb.sum()+1e-8)
            # rec  = (xb*mask_clean).sum()/(mask_clean.sum()+1e-8)
            # f1   = 2*prec*rec/(prec+rec+1e-8)
            prec, rec, f1, pred_rate = cleaner_metrics_topk(x, mask_clean, pollute_rate)

            print(
                f"Iter {n:3d} | ValLoss={loss_v:.4f} "
                f"| TrainAcc={tr_acc:.2f}% TestAcc={te_acc:.2f}% "
                f"| P={prec:.3f} R={rec:.3f} F1={f1:.3f}"
            )

        # 4‐point FD for φ
        φs = []
        for m in (2,1,-1,-2):
            φs.append(eval_phi(x + m*h*s,
                               theta0,
                               data_tr, labels_dirty,
                               data_val, labels_val,
                               η))
        ψ_m2,ψ_m1,ψ_p1,ψ_p2 = φs[3],φs[2],φs[1],φs[0]
        d_est = (ψ_m2 - 8*ψ_m1 + 8*ψ_p1 - ψ_p2)/(12*h)

        # update x
        x = (x - a * d_est * s).detach().requires_grad_(True)

if __name__ == '__main__':
    main()
