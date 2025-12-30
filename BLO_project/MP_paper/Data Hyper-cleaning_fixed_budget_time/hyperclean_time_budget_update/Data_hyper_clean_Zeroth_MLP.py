import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import math, random
import time
import json
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from torchvision.datasets import MNIST
from torchvision import transforms

# ----------------------------------------
# Zeroth-Order Two-Time-Scale PSGD with SGLD (minima selection, CRN)
# 2-layer MLP, momentum on x, optional sharpening and clean-ratio constraint
# ----------------------------------------

seed         = 2424
device       = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _now(device: torch.device) -> float:
    """Wall-clock time that accounts for CUDA async execution."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Zeroth-order PSGD (minima selection) on MNIST data hyper-cleaning (2-layer MLP).")
    p.add_argument("--seed", type=int, default=seed)
    p.add_argument("--pollute-rate", type=float, default=pollute_rate)
    p.add_argument("--outer-iters", type=int, default=outer_steps)
    p.add_argument("--time-budget", type=float, default=None,
                   help="Wall-clock budget in seconds for the outer loop (dataset download is excluded).")
    p.add_argument("--log-every-secs", type=float, default=10.0,
                   help="Log/evaluate at most once every this many seconds.")
    p.add_argument("--save-dir", type=str, default=None,
                   help="If set, write metrics.json under this directory.")
    return p.parse_args()

# splits
n_tr, n_val  = 5000, 100
pollute_rate = 0.4

# Chains / inner SGLD
M            = 5         # number of chains for better minima selection
T_lmc        = 50          # SGLD inner steps (mini-batch)
batch_size   = 5000
eta_lmc0     = 0.08
gamma_lmc    = 0.4         # step decay exponent for inner solver
lam          = 0.0        # SGLD noise

# φ(x): lower-tail (minima selection) control
delta_lower  = 0.1        # smooth selection of best chains
selection_temp = 0.1       # softmin temperature for combining candidate thetas

# Zeroth-order x-updates (NES with CRN)
a0           = 20        # x step size
h0           = 0.02       # NES perturbation radius
alpha        = 0.15       # decay exponent for h_n
beta_exp     = 0.7       # decay exponent for a_n after n0
n0           = 100          # steps before a_n decay starts
β1           = 0.75       # momentum on x
num_directions = 4        # NES directions per iteration

# Optional priors/regularizers on x (weights)
tau_sharp    = 1e-3        # encourages sigmoid(x) near endpoints
target_clean = 1.0 - pollute_rate
rho_dual     = 0.25        # softly enforce mean(sigmoid(x))≈target_clean
grad_clip_x  = 3.0         # clip momentum for stability

outer_steps  = 200
hidden_dim   = 300
reg          = 0.0         # (kept for completeness; not used in this variant)

# ----------------------------------------
# Helpers
# ----------------------------------------
def set_seeds(s):
    random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

def compute_acc(logits, targets):
    return (logits.argmax(dim=1) == targets).float().mean().item() * 100

def forward_mlp(theta, data):
    """Single-θ forward (for metrics, etc.)."""
    D_in   = data.size(1)
    H      = hidden_dim
    D_out  = 10
    idx    = 0
    w1     = theta[idx:idx + D_in*H].view(H, D_in); idx += D_in*H
    b1     = theta[idx:idx + H];                   idx += H
    w2     = theta[idx:idx + H*D_out].view(D_out, H); idx += H*D_out
    b2     = theta[idx:idx + D_out]
    h      = torch.sigmoid(data.matmul(w1.t()) + b1)
    return h.matmul(w2.t()) + b2

# --- Batched forward over M chains (vectorized) ---
def forward_mlp_batched(theta, X, D_in=None, H=None, D_out=10):
    """
    theta: [M, P]
    X:     [B, D_in]
    returns logits: [M, B, D_out]
    """
    M_, P = theta.shape
    if D_in is None:
        D_in = X.size(1)
    if H is None:
        H = hidden_dim

    idx = 0
    w1 = theta[:, idx:idx + D_in*H].view(M_, H, D_in); idx += D_in*H
    b1 = theta[:, idx:idx + H].view(M_, 1, H);         idx += H
    w2 = theta[:, idx:idx + H*D_out].view(M_, D_out, H); idx += H*D_out
    b2 = theta[:, idx:idx + D_out].view(M_, 1, D_out)

    # [M,B,H] = X @ w1^T + b1
    h = torch.sigmoid(torch.einsum('bd,mhd->mbh', X, w1) + b1)
    # [M,B,10] = h @ w2^T + b2
    return torch.einsum('mbh,mdh->mbd', h, w2) + b2

def random_theta0(D_in, H, D_out, device):
    a1 = math.sqrt(6.0 / (D_in + H))
    w1 = torch.empty(H, D_in, device=device).uniform_(-a1, a1)
    b1 = torch.zeros(H, device=device)
    a2 = math.sqrt(6.0 / (H + D_out))
    w2 = torch.empty(D_out, H, device=device).uniform_(-a2, a2)
    b2 = torch.zeros(D_out, device=device)
    return torch.cat([w1.reshape(-1), b1, w2.reshape(-1), b2])

# ---------- Mini-batch SGLD over θ, vectorized over M, with CRN ----------
def sgld_sampler_batched(
    x, theta_init, X, Y, eta_lmc, steps=None, lam=0.0, batch_size=512,
    M_chains=8, gen_noise=None, gen_batch=None
):
    """
    x:          raw weights over train (n_tr,)
    theta_init: [P] flattened params (warm start)
    returns:    [M_chains, P] θ samples
    """
    if steps is None:
        steps = T_lmc
    P = theta_init.numel()
    dev = X.device

    # Generators for CRN (per φ call)
    if gen_noise is None:
        gen_noise = torch.Generator(device='cuda' if dev.type == 'cuda' else 'cpu')
        gen_noise.manual_seed(torch.randint(0, 2**31-1, (1,), device='cpu').item())
    if gen_batch is None:
        gen_batch = torch.Generator(device='cpu')
        gen_batch.manual_seed(torch.randint(0, 2**31-1, (1,), device='cpu').item())

    # replicate across chains, add tiny noise so chains diverge
    theta = theta_init.view(1, -1).repeat(M_chains, 1).contiguous().to(dev)
    noise_for_init = torch.randn(theta.shape, generator=gen_noise, device=dev) * 0.01
    theta = (theta + noise_for_init).detach()

    w = torch.sigmoid(x).detach()            # fixed x during inner solve
    N = X.size(0)
    inv_norm = 1.0 / (w.sum() + 1e-8)        # normalize weighted loss

    use_amp = (dev.type == 'cuda')
    if use_amp:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    for _ in range(steps):
        # sample a mini-batch with CRN
        idx = torch.randint(0, N, (batch_size,), generator=gen_batch, device='cpu')
        idx = idx.to(dev)
        Xb, Yb = X[idx], Y[idx]
        wb = w[idx]

        theta.requires_grad_(True)
        ctx = torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp)
        with ctx:
            logits = forward_mlp_batched(theta, Xb)                # [M,B,10]
            logp   = logits.log_softmax(-1).view(-1, 10)
            Yrep   = Yb.repeat(theta.size(0))                      # [M*B]
            nll    = F.nll_loss(logp, Yrep, reduction='none').view(theta.size(0), -1)  # [M,B]
            loss_m = (nll * wb[None, :]).sum(-1) * inv_norm        # [M]
            loss   = loss_m.sum()

        # grad for each chain is isolated in its own row
        g = torch.autograd.grad(loss, theta, retain_graph=False)[0]  # [M,P]

        if lam > 0.0:
            z = torch.randn(theta.shape, generator=gen_noise, device=dev)
            theta = (theta - eta_lmc * g + math.sqrt(2.0 * lam * eta_lmc) * z).detach()
        else:
            theta = (theta - eta_lmc * g).detach()

    return theta  # [M,P]

# ---------- φ(x): LOWER-tail CVaR (minima selection) ----------
@torch.no_grad()
def eval_phi_lower(
    x, theta_start, X_tr, Y_tr, X_val, Y_val, eta_lmc,
    delta=0.0, steps=None, lam=0.0, batch_size=512, M_chains=8,
    noise_seed: int | None = None, batch_seed: int | None = None,
):
    # Re-enable grads for the inner sampler
    dev = X_tr.device
    gen_noise = None
    gen_batch = None
    if noise_seed is not None:
        gen_noise = torch.Generator(device='cuda' if dev.type == 'cuda' else 'cpu')
        gen_noise.manual_seed(int(noise_seed))
    if batch_seed is not None:
        gen_batch = torch.Generator(device='cpu')
        gen_batch.manual_seed(int(batch_seed))

    with torch.enable_grad():
        samps = sgld_sampler_batched(
            x, theta_start, X_tr, Y_tr, eta_lmc, steps=steps, lam=lam,
            batch_size=batch_size, M_chains=M_chains,
            gen_noise=gen_noise, gen_batch=gen_batch
        )  # [M,P]

    # Validation losses don't need grads
    with torch.no_grad():
        M_ = samps.size(0)
        logits = forward_mlp_batched(samps, X_val)  # [M,n_val,10]
        logp   = logits.log_softmax(-1).view(-1, 10)
        Yrep   = Y_val.repeat(M_)
        nll    = F.nll_loss(logp, Yrep, reduction='none').view(M_, -1).mean(-1)  # [M]

        if delta <= 0.0:
            return nll.min()

        k = max(1, int(math.ceil(delta * M_)))
        bestk = torch.topk(-nll, k, largest=True).values  # negatives → smallest losses
        return (-bestk).mean()


# ---------- Label corruption that GUARANTEES a change ----------
def corrupt_labels(labels, rate, num_classes=10):
    n = labels.size(0)
    k = int(rate * n)
    idx = torch.randperm(n, device=labels.device)[:k]
    r = torch.randint(1, num_classes, (k,), device=labels.device)
    new = labels.clone()
    new[idx] = (labels[idx] + r) % num_classes
    mask_clean = torch.ones(n, device=labels.device)
    mask_clean[idx] = 0.0
    return new, mask_clean

# ----------------------------------------
# Main
# ----------------------------------------
def main():
    args = parse_args()
    set_seeds(args.seed)

    # 1) load MNIST splits
    mn_train = MNIST(root='./data', train=True,  download=True, transform=transforms.ToTensor())
    mn_test  = MNIST(root='./data', train=False, download=True, transform=transforms.ToTensor())

    data_tr_full = (mn_train.data.float()/255.0).to(device)
    lab_tr_full  = mn_train.targets.to(device)

    idxs = torch.randperm(len(data_tr_full), device=device)
    tr_i, val_i = idxs[:n_tr], idxs[n_tr:n_tr+n_val]

    data_tr  = data_tr_full[tr_i].view(n_tr,-1)
    labels_tr_clean = lab_tr_full[tr_i]
    data_val = data_tr_full[val_i].view(n_val,-1)
    labels_val = lab_tr_full[val_i]

    data_te  = (mn_test.data.float()/255.0).view(-1, 28*28).to(device)
    labels_te = mn_test.targets.to(device)

    # 2) pollute train labels (guarantee change)
    labels_dirty, mask_clean = corrupt_labels(labels_tr_clean, args.pollute_rate, num_classes=10)
    actual_noise = (labels_dirty != labels_tr_clean).float().mean().item()
    print(f"Requested pollute_rate = {args.pollute_rate:.2f} | Actual corrupted fraction = {actual_noise:.3f}")

    # 3) θ (model params): RANDOM INIT + persistent warm-start state
    D_in, D_out = data_tr.size(1), 10
    theta_curr = random_theta0(D_in, hidden_dim, D_out, device).detach()

    # --- Baseline at init (no inner steps) ---
    with torch.no_grad():
        base_val    = F.cross_entropy(forward_mlp(theta_curr, data_val), labels_val).item()
        base_tr_acc = compute_acc(forward_mlp(theta_curr, data_tr), labels_tr_clean)
        base_te_acc = compute_acc(forward_mlp(theta_curr, data_te), labels_te)
    print(f"[Baseline @ init] ValLoss={base_val:.4f} | TrainAcc={base_tr_acc:.2f}%, TestAcc={base_te_acc:.2f}%")

    # 4) initialize x & momentum
    x   = torch.zeros(n_tr, device=device)
    m_x = torch.zeros_like(x)

    # Outer loop
    # time-budgeted outer loop
    start_t = _now(device)
    deadline = None if args.time_budget is None else (start_t + float(args.time_budget))
    next_log_t = 0.0

    history = {
        "algorithm": "PSZO-MinSel",
        "time_sec": [],
        "iter": [],
        "val_loss": [],
        "train_acc": [],
        "test_acc": [],
        "precision": [],
        "recall": [],
        "f1": [],
        "w_clean": [],
        "w_corr": [],
    }

    target_clean_local = (1.0 - float(args.pollute_rate)) if (target_clean is not None) else None

    def evaluate_and_log(n: int, eta_lmc: float, a_n: float, h_n: float) -> None:
        with torch.no_grad():
            elapsed = _now(device) - start_t
            val_loss_now = F.cross_entropy(forward_mlp(theta_curr, data_val), labels_val).item()
            tr_acc = compute_acc(forward_mlp(theta_curr, data_tr), labels_tr_clean)
            te_acc = compute_acc(forward_mlp(theta_curr, data_te), labels_te)

            x_sig = torch.sigmoid(x)
            # dynamic top-k thresholding for diagnostics
            k_clean = int((1.0 - float(args.pollute_rate)) * n_tr)
            if k_clean > 0:
                _, topk = torch.topk(x_sig, k_clean)
                x_bin = torch.zeros_like(x_sig)
                x_bin[topk] = 1.0
            else:
                x_bin = torch.zeros_like(x_sig)

            prec = (x_bin * mask_clean).sum() / (x_bin.sum() + 1e-8)
            rec = (x_bin * mask_clean).sum() / (mask_clean.sum() + 1e-8)
            f1 = 2 * prec * rec / (prec + rec + 1e-8)

            w_clean = (x_sig * mask_clean).sum() / (mask_clean.sum() + 1e-8)
            w_corr = (x_sig * (1.0 - mask_clean)).sum() / ((1.0 - mask_clean).sum() + 1e-8)

        history["time_sec"].append(float(elapsed))
        history["iter"].append(int(n))
        history["val_loss"].append(float(val_loss_now))
        history["train_acc"].append(float(tr_acc))
        history["test_acc"].append(float(te_acc))
        history["precision"].append(float(prec))
        history["recall"].append(float(rec))
        history["f1"].append(float(f1))
        history["w_clean"].append(float(w_clean))
        history["w_corr"].append(float(w_corr))

        print(
            f"[PSZO-MinSel] t={elapsed:7.1f}s | Iter {n:4d} | ValLoss={val_loss_now:.4f} | "
            f"TrainAcc={tr_acc:.2f}%, TestAcc={te_acc:.2f}% | "
            f"P={float(prec):.3f}, R={float(rec):.3f}, F1={float(f1):.3f} | "
            f"w_clean={w_clean:.3f}, w_corr={w_corr:.3f} | "
            f"eta_lmc={eta_lmc:.3f}, a_n={a_n:.3f}, h_n={h_n:.3f}"
        )

    last_n = -1
    for n in range(int(args.outer_iters)):
        if deadline is not None and _now(device) >= deadline:
            break
        η_lmc = eta_lmc0/(n+1)**gamma_lmc
        h_n   = h0     /(n+1)**alpha
        a_n   = a0     if n < n0 else a0/(n+1)**beta_exp

        # ---- (A) Inner: update θ on weighted dirty train (vectorized chains) ----
        thetas = sgld_sampler_batched(
            x, theta_curr, data_tr, labels_dirty, η_lmc,
            steps=T_lmc, lam=lam, batch_size=batch_size, M_chains=M
        )  # [M,P]

        # pick the best chain (or soft combination) on validation to warm-start next round
        with torch.no_grad():
            logitsM = forward_mlp_batched(thetas, data_val)     # [M, n_val, 10]
            logpM   = logitsM.log_softmax(-1).view(-1, 10)
            Yrep    = labels_val.repeat(M)
            nllM    = F.nll_loss(logpM, Yrep, reduction='none').view(M, -1).mean(-1)  # [M]
            if selection_temp is None or selection_temp <= 0.0:
                best_id = torch.argmin(nllM)
                theta_curr = thetas[best_id].detach()
            else:
                temp = max(1e-3, float(selection_temp))
                weights = torch.softmax(-nllM / temp, dim=0)
                theta_curr = torch.sum(weights[:, None] * thetas, dim=0).detach()

        # ---- (B) Zeroth-order NES (antithetic) with CRN on φ_lower ----
        g_acc = torch.zeros_like(x)
        for d_idx in range(num_directions):
            u = torch.randn_like(x)
            u = u / (u.norm() + 1e-12)
            noise_seed = 123456 + n * 7919 + d_idx * 101
            batch_seed = 654321 + n * 6863 + d_idx * 131

            phi_plus  = eval_phi_lower(
                x + h_n * u, theta_curr, data_tr, labels_dirty, data_val, labels_val,
                η_lmc, delta=delta_lower, steps=T_lmc, lam=lam, batch_size=batch_size, M_chains=M,
                noise_seed=noise_seed, batch_seed=batch_seed
            )
            phi_minus = eval_phi_lower(
                x - h_n * u, theta_curr, data_tr, labels_dirty, data_val, labels_val,
                η_lmc, delta=delta_lower, steps=T_lmc, lam=lam, batch_size=batch_size, M_chains=M,
                noise_seed=noise_seed, batch_seed=batch_seed
            )

            d_est = (phi_plus - phi_minus) / (2.0 * h_n)
            g_acc = g_acc + d_est * u

        g_x = g_acc / float(num_directions)

        # optional sharpening: pushes sigmoid(x) toward {0,1}
        if tau_sharp > 0.0:
            sig = torch.sigmoid(x)
            # d/dx [sig*(1-sig)] = (1 - 2*sig) * sig*(1-sig)
            g_sharp = tau_sharp * (1 - 2*sig) * sig * (1 - sig) * 4.0
            g_x = g_x + g_sharp

        # optional mean-weight constraint: mean(sigmoid(x)) ≈ target_clean
        if rho_dual > 0.0 and target_clean_local is not None:
            sig = torch.sigmoid(x)
            mu  = sig.mean()
            g_cons = (mu - target_clean_local) * (sig * (1 - sig))
            g_x = g_x + rho_dual * g_cons

        # momentum + step
        m_x = β1*m_x + (1-β1)*g_x
        if grad_clip_x is not None:
            m_x = m_x.clamp_(-grad_clip_x, grad_clip_x)
        x   = x - a_n * m_x

        last_n = n
        elapsed = _now(device) - start_t
        if n == 0 or elapsed >= next_log_t:
            evaluate_and_log(n, float(η_lmc), float(a_n), float(h_n))
            next_log_t = elapsed + max(1e-6, float(args.log_every_secs))

    # Final snapshot
    if not history["iter"]:
        evaluate_and_log(0, float(eta_lmc0), float(a0), float(h0))
    elif last_n >= 0 and history["iter"][-1] != last_n:
        # approximate schedule values for the last recorded iterate
        eta_last = eta_lmc0 / (last_n + 1) ** gamma_lmc
        h_last = h0 / (last_n + 1) ** alpha
        a_last = a0 if last_n < n0 else a0 / (last_n + 1) ** beta_exp
        evaluate_and_log(last_n, float(eta_last), float(a_last), float(h_last))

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

if __name__=='__main__':
    main()





# import ssl
# ssl._create_default_https_context = ssl._create_unverified_context

# import torch
# import torch.nn.functional as F
# import random, math
# from torchvision.datasets import MNIST
# from torchvision import transforms

# # ----------------------------------------
# # Zeroth‐Order Two-Time-Scale PSGD with LMC (leakage-free, warm-started)
# # 2-layer MLP, dynamic thresholding, momentum on x
# # ----------------------------------------

# seed        = 2424
# device      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# # splits
# n_tr, n_val = 5000, 50
# pollute_rate     = 0.8

# # LMC sampling (inner y-updates on weighted dirty train)
# M         = 5        # FIX: >1 chains so CVaR tail is estimable
# T_lmc     = 100       # a bit smaller; we call sampler multiple times
# eta_lmc0  = 0.2      # FIX: smaller initial inner step (was 2.0)
# gamma_lmc = 0.5      # FIX: stronger decay of inner step
# lam       = 0     # FIX: small Langevin noise for exploration

# # CVaR surrogate over validation loss for phi(x)
# delta        = 0.1
# # two-time-scale schedules for zeroth-order x-updates
# a0           = 1     # FIX: gentler x step (was 1.0)
# h0           = 0.05     # FIX: smaller FD step (was 0.2)
# alpha        = 0.1
# beta_exp     = 0.2
# n0           = 1
# eta_beta     = 0.2
# inner_beta   = 20

# outer_steps  = 100
# hidden_dim   = 300
# reg          = 0.0

# # ----------------------------------------
# # Helpers
# # ----------------------------------------
# def compute_acc(logits, targets):
#     return (logits.argmax(dim=1) == targets).float().mean().item() * 100

# def forward_mlp(theta, data):
#     D_in   = data.size(1)
#     H      = hidden_dim
#     D_out  = 10
#     idx    = 0
#     w1     = theta[idx:idx + D_in*H].view(H, D_in); idx += D_in*H
#     b1     = theta[idx:idx + H];                   idx += H
#     w2     = theta[idx:idx + H*D_out].view(D_out, H); idx += H*D_out
#     b2     = theta[idx:idx + D_out]
#     h      = torch.sigmoid(data.matmul(w1.t()) + b1)
#     return h.matmul(w2.t()) + b2

# def random_theta0(D_in, H, D_out, device):
#     a1 = math.sqrt(6.0 / (D_in + H))
#     w1 = torch.empty(H, D_in, device=device).uniform_(-a1, a1)
#     b1 = torch.zeros(H, device=device)
#     a2 = math.sqrt(6.0 / (H + D_out))
#     w2 = torch.empty(D_out, H, device=device).uniform_(-a2, a2)
#     b2 = torch.zeros(D_out, device=device)
#     return torch.cat([w1.reshape(-1), b1, w2.reshape(-1), b2])

# # ---------- Langevin/gradient sampler over θ on weighted dirty train ----------
# def gibbs_sampler(x, theta_init, X, Y, eta_lmc, steps=None, lam=lam):
#     """
#     x: raw weight vector over training examples
#     theta_init: starting MLP params (flattened) -- WARM-STARTED
#     X, Y: training data + dirty labels
#     """
#     if steps is None:
#         steps = T_lmc
#     P     = theta_init.numel()
#     # replicate init across chains (add small noise if M>1)
#     theta = theta_init.unsqueeze(0).repeat(M,1)
#     if M > 1:
#         theta = theta + 0.01*torch.randn_like(theta)
#     theta = theta.to(device).requires_grad_(True)

#     w = torch.sigmoid(x).detach()  # fixed weights for this inner solve

#     for _ in range(steps):
#         grads = torch.zeros_like(theta)
#         for i in range(M):
#             vec    = theta[i]
#             logits = forward_mlp(vec, X)
#             ce     = F.cross_entropy(logits, Y, reduction='none')
#             loss_w = (w * ce).mean() + 0.0*reg
#             grads[i] = torch.autograd.grad(loss_w, vec, retain_graph=False)[0]

#         noise = (2.0 * lam * eta_lmc) ** 0.5 * torch.randn_like(theta) if lam > 0.0 else 0.0
#         theta = (theta - eta_lmc * grads + noise).detach().requires_grad_(True)

#     return theta  # shape: [M, P]

# # ---------- φ(x): correct CVaR of validation loss over θ ~ sampler(x) ----------
# def eval_phi(x, theta_start, X_tr, Y_tr, X_val, Y_val, eta_lmc):
#     """
#     φ(x) = min_β [ β + (1/δ) E[(ℓ_val(θ) - β)_+] ],  θ ~ sampler(x; warm-start=theta_start)
#     """
#     samps = gibbs_sampler(x, theta_start, X_tr, Y_tr, eta_lmc)  # T_lmc steps by default
#     # validation losses across M chains
#     with torch.no_grad():
#         fvals = torch.stack([
#             F.cross_entropy(forward_mlp(samps[i], X_val), Y_val)
#             for i in range(M)
#         ])

#     # initialize β near (1-δ)-quantile (robust & fast)
#     beta = torch.quantile(fvals, 1 - delta)

#     # gradient descent on β: ψ'(β) = 1 - (1/δ) * P(f > β)
#     for _ in range(inner_beta):
#         tail_prob = (fvals > beta).float().mean()
#         gradb = 1.0 - (1.0/delta) * tail_prob
#         beta = beta - eta_beta * gradb

#     # return CVaR value at the final β
#     return beta + (1.0/delta) * torch.relu(fvals - beta).mean()

# # ---------- Label corruption that GUARANTEES a change ----------
# def corrupt_labels(labels, rate, num_classes=10):
#     n = labels.size(0)
#     k = int(rate * n)
#     idx = torch.randperm(n)[:k]
#     r = torch.randint(1, num_classes, (k,), device=labels.device)
#     new = labels.clone()
#     new[idx] = (labels[idx] + r) % num_classes
#     mask_clean = torch.ones(n, device=labels.device)
#     mask_clean[idx] = 0.0
#     return new, mask_clean

# # ----------------------------------------
# # Main
# # ----------------------------------------
# def main():
#     random.seed(seed)
#     torch.manual_seed(seed)

#     # 1) load MNIST splits
#     mn_train = MNIST(root='./data', train=True,  download=True, transform=transforms.ToTensor())
#     mn_test  = MNIST(root='./data', train=False, download=True, transform=transforms.ToTensor())

#     data_tr_full = mn_train.data.float()/255.0
#     lab_tr_full  = mn_train.targets

#     idxs = torch.randperm(len(data_tr_full))
#     tr_i, val_i = idxs[:n_tr], idxs[n_tr:n_tr+n_val]

#     data_tr  = data_tr_full[tr_i].view(n_tr,-1).to(device)
#     labels_tr_clean = lab_tr_full[tr_i].to(device)
#     data_val = data_tr_full[val_i].view(n_val,-1).to(device)
#     labels_val = lab_tr_full[val_i].to(device)

#     data_te  = mn_test.data.float().view(-1, 28*28).to(device)/255.0
#     labels_te = mn_test.targets.to(device)

#     # 2) pollute train labels (guarantee change)
#     labels_dirty, mask_clean = corrupt_labels(labels_tr_clean, pollute_rate, num_classes=10)
#     actual_noise = (labels_dirty != labels_tr_clean).float().mean().item()
#     print(f"Requested pollute_rate = {pollute_rate:.2f} | Actual corrupted fraction = {actual_noise:.3f}")

#     # 3) θ (model params): RANDOM INIT + persistent warm-start state
#     D_in, D_out = data_tr.size(1), 10
#     theta_curr = random_theta0(D_in, hidden_dim, D_out, device).detach()

#     # --- Baseline at init (no inner steps) ---
#     with torch.no_grad():
#         base_val = F.cross_entropy(forward_mlp(theta_curr, data_val), labels_val).item()
#         base_tr_acc = compute_acc(forward_mlp(theta_curr, data_tr), labels_tr_clean)
#         base_te_acc = compute_acc(forward_mlp(theta_curr, data_te), labels_te)
#     print(f"[Baseline @ init] ValLoss={base_val:.4f} | TrainAcc={base_tr_acc:.2f}%, TestAcc={base_te_acc:.2f}%")

#     # 4) initialize x & momentum
#     x   = torch.zeros(n_tr, device=device)
#     m_x = torch.zeros_like(x)
#     β1  = 0.9

#     # outer loop
#     for n in range(outer_steps):
#         η_lmc = eta_lmc0/(n+1)**gamma_lmc
#         h_n   = h0     /(n+1)**alpha
#         a_n   = a0     if n<n0 else a0/(n+1)**beta_exp

#         # ---- (A) Inner: update θ on weighted dirty train ONLY (warm-started) ----
#         theta_curr = gibbs_sampler(
#             x, theta_curr, data_tr, labels_dirty, η_lmc, steps=T_lmc, lam=lam
#         )[0].detach()

#         # ---- (B) Zeroth-order FD on φ(x) (validation guides x, NEVER θ) ----
#         s = (torch.randint(0,2,(n_tr,),device=device).float()*2 - 1)

#         # 4-point central difference of φ with separate sampler runs (warm-start at current θ)
#         phis = []
#         for m in (2,1,-1,-2):
#             xc = x + m*h_n*s
#             phis.append(eval_phi(xc, theta_curr, data_tr, labels_dirty, data_val, labels_val, η_lmc))
#         ψm2,ψm1,ψp1,ψp2 = phis[3], phis[2], phis[1], phis[0]
#         d_est = (ψm2 - 8*ψm1 + 8*ψp1 - ψp2)/(12*h_n)   # directional derivative d/dt φ(x+ts)|_{t=0}

#         # momentum update for x
#         g_x = d_est * s
#         m_x = β1*m_x + (1-β1)*g_x
#         x   = x - a_n * m_x

#         # ---- (C) Metrics ----
#         if n % 5 == 0:
#             with torch.no_grad():
#                 val_loss_now = F.cross_entropy(forward_mlp(theta_curr, data_val), labels_val).item()
#                 tr_acc       = compute_acc(forward_mlp(theta_curr, data_tr), labels_tr_clean)
#                 te_acc       = compute_acc(forward_mlp(theta_curr, data_te), labels_te)

#                 x_sig   = torch.sigmoid(x)
#                 # dynamic top-k thresholding for diagnostics
#                 k_clean = int((1 - pollute_rate) * n_tr)
#                 if k_clean > 0:
#                     _, topk = torch.topk(x_sig, k_clean)
#                     x_bin = torch.zeros_like(x_sig); x_bin[topk] = 1.0
#                 else:
#                     x_bin = torch.zeros_like(x_sig)

#                 prec = (x_bin * mask_clean).sum() / (x_bin.sum() + 1e-8)
#                 rec  = (x_bin * mask_clean).sum() / (mask_clean.sum() + 1e-8)
#                 f1   = 2*prec*rec / (prec + rec + 1e-8)

#                 w_clean = (x_sig * mask_clean).sum() / (mask_clean.sum() + 1e-8)
#                 w_corr  = (x_sig * (1.0 - mask_clean)).sum() / ((1.0 - mask_clean).sum() + 1e-8)

#             print(
#                 f"Iter {n:4d} | ValLoss={val_loss_now:.4f} | "
#                 f"TrainAcc={tr_acc:.2f}%, TestAcc={te_acc:.2f}% | "
#                 f"P={prec:.3f}, R={rec:.3f}, F1={f1:.3f} | "
#                 f"w_clean={w_clean:.3f}, w_corr={w_corr:.3f} | "
#                 f"eta_lmc={η_lmc:.3f}, a_n={a_n:.3f}, h_n={h_n:.3f}"
#             )

# if __name__=='__main__':
#     main()










# import ssl
# ssl._create_default_https_context = ssl._create_unverified_context

# import torch
# import torch.nn.functional as F
# import random, math
# from torchvision.datasets import MNIST
# from torchvision import transforms
# # from torch.nn.utils import parameters_to_vector   # no longer needed

# # ----------------------------------------
# # Zeroth‐Order Two-Time-Scale PSGD with Gibbs Sampling
# # 2-layer MLP, dynamic thresholding, momentum on x
# # ----------------------------------------

# seed        = 2424
# device      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# # splits
# n_tr, n_val, n_te = 5000, 5000, 10000
# pollute_rate     = 0.5

# # LMC sampling
# M         = 1        # number of chains
# T_lmc     = 100      # steps per chain
# eta_lmc0  = 2.0      # initial LMC stepsize
# gamma_lmc = 0.2      # decay exponent
# lam       = 0.0      # Langevin temperature (0 => pure GD)

# # CVaR surrogate
# delta        = 0.1
# # two-time-scale schedules
# a0           = 2.0      # initial x step
# h0           = 0.1      # FD width
# alpha        = 0.1      # h_n ∝ (n+1)^−α
# beta_exp     = 0.1      # a_n ∝ (n+1)^−β
# n0           = 100      # no a_n decay warm-up
# eta_beta     = 0.2      # inner β step
# inner_beta   = 50       # inner β updates

# outer_steps  = 500
# hidden_dim   = 300
# reg          = 0.0

# # ----------------------------------------
# # Helpers
# # ----------------------------------------
# def compute_acc(logits, targets):
#     return (logits.argmax(dim=1) == targets).float().mean().item() * 100

# def forward_mlp(theta, data):
#     D_in   = data.size(1)
#     H      = hidden_dim
#     D_out  = 10
#     idx    = 0
#     w1     = theta[idx:idx + D_in*H].view(H, D_in); idx += D_in*H
#     b1     = theta[idx:idx + H];                   idx += H
#     w2     = theta[idx:idx + H*D_out].view(D_out, H); idx += H*D_out
#     b2     = theta[idx:idx + D_out]
#     h      = torch.sigmoid(data.matmul(w1.t()) + b1)
#     return h.matmul(w2.t()) + b2

# # ---------- patched: steps + optional Langevin noise ----------
# def gibbs_sampler(x, theta0, X, Y, eta_lmc, steps=None, lam=lam):
#     """
#     x: raw weight vector
#     theta0: initial MLP params (flattened)
#     X, Y: training data+dirty labels
#     eta_lmc: stepsize
#     steps: number of inner steps (defaults to T_lmc)
#     lam: Langevin temperature (0 => pure GD)
#     """
#     if steps is None:
#         steps = T_lmc

#     P     = theta0.numel()
#     theta = theta0.unsqueeze(0).repeat(M,1) + 0.01*torch.randn(M,P,device=device)
#     theta.requires_grad_(True)

#     for _ in range(steps):
#         grads = torch.zeros_like(theta)
#         for i in range(M):
#             vec    = theta[i]
#             logits = forward_mlp(vec, X)
#             ce     = F.cross_entropy(logits, Y, reduction='none')
#             # single sigmoid inside
#             loss_w = (torch.sigmoid(x) * ce).mean() + 0.0*reg  # reg not used here (kept structure)
#             grads[i] = torch.autograd.grad(loss_w, vec, retain_graph=True)[0]

#         if lam > 0.0:
#             noise = (2.0 * lam * eta_lmc) ** 0.5 * torch.randn_like(theta)
#         else:
#             noise = 0.0

#         theta = (theta - eta_lmc * grads + noise).detach().requires_grad_(True)
#     return theta

# def eval_phi(x, theta0, X_tr, Y_tr, X_val, Y_val, eta_lmc):
#     """
#     φ(x) = β + (1/δ) E[max(ℓ_val - β, 0)]
#     """
#     samps = gibbs_sampler(x, theta0, X_tr, Y_tr, eta_lmc)  # default steps=T_lmc
#     fvals = torch.zeros(M, device=device)
#     for i in range(M):
#         fvals[i] = F.cross_entropy(
#             forward_mlp(samps[i], X_val), Y_val
#         )
#     beta = torch.zeros((), device=device)
#     for _ in range(inner_beta):
#         ind   = (fvals > beta).float()
#         gradb = 1 - (1/delta)*ind.mean()
#         beta -= eta_beta * gradb
#     return beta + (1/delta)*torch.clamp(fvals - beta, min=0.0).mean()

# # ---------- random Xavier/Glorot init for theta0 ----------
# def random_theta0(D_in, H, D_out, device):
#     a1 = math.sqrt(6.0 / (D_in + H))
#     w1 = torch.empty(H, D_in, device=device).uniform_(-a1, a1)
#     b1 = torch.zeros(H, device=device)

#     a2 = math.sqrt(6.0 / (H + D_out))
#     w2 = torch.empty(D_out, H, device=device).uniform_(-a2, a2)
#     b2 = torch.zeros(D_out, device=device)

#     return torch.cat([w1.reshape(-1), b1, w2.reshape(-1), b2])

# # ----------------------------------------
# # Main
# # ----------------------------------------
# def main():
#     random.seed(seed)
#     torch.manual_seed(seed)

#     # 1) load & split MNIST
#     mn    = MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
#     data, lab = mn.data.float()/255.0, mn.targets
#     idxs = torch.randperm(len(data), device=device)
#     tr_i, val_i, te_i = idxs[:n_tr], idxs[n_tr:n_tr+n_val], idxs[n_tr+n_val:n_tr+n_val+n_te]

#     data_tr,labels_tr = data[tr_i].view(n_tr,-1).to(device), lab[tr_i].to(device)
#     data_val,labels_val = data[val_i].view(n_val,-1).to(device), lab[val_i].to(device)
#     data_te, labels_te  = data[te_i].view(n_te,-1).to(device), lab[te_i].to(device)

#     # 2) pollute train labels
#     dirty = labels_tr.clone()
#     perm  = torch.randperm(n_tr, device=device); k=int(pollute_rate*n_tr)
#     dirty[perm[:k]] = torch.randint(0,10,(k,),device=device)
#     mask_clean      = torch.ones(n_tr,device=device); mask_clean[perm[:k]]=0
#     labels_dirty    = dirty

#     # 3) θ₀: RANDOM INITIALIZATION
#     D_in = data_tr.size(1); D_out = 10
#     theta0 = random_theta0(D_in, hidden_dim, D_out, device).detach()

#     # --- Baseline at random init (no inner steps) ---
#     with torch.no_grad():
#         base_val = F.cross_entropy(forward_mlp(theta0, data_val), labels_val).item()
#         base_tr_acc = compute_acc(forward_mlp(theta0, data_tr), labels_tr)
#         base_te_acc = compute_acc(forward_mlp(theta0, data_te), labels_te)
#     print(f"[Baseline @ init] ValLoss={base_val:.4f} | "
#           f"TrainAcc={base_tr_acc:.2f}%, TestAcc={base_te_acc:.2f}%")

#     # 4) initialize x & momentum
#     x   = torch.zeros(n_tr,device=device)
#     m_x = torch.zeros_like(x)
#     β1  = 0.9

#     # 5) define val_loss in scope
#     def val_loss(theta,_):
#         return F.cross_entropy(forward_mlp(theta, data_val), labels_val)

#     # 6) outer loop
#     for n in range(outer_steps):
#         η_lmc = eta_lmc0/(n+1)**gamma_lmc
#         h_n   = h0     /(n+1)**alpha
#         a_n   = a0     if n<n0 else a0/(n+1)**beta_exp
#         # random ±1 probe
#         s     = torch.randint(0,2,(n_tr,),device=device).float()*2-1

#         # 4-point FD on φ
#         phis=[]
#         for m in (2,1,-1,-2):
#             xc   = x + m*h_n*s
#             phis.append(eval_phi(xc, theta0,
#                                   data_tr,labels_dirty,
#                                   data_val,labels_val,
#                                   η_lmc))
#         ψm2,ψm1,ψp1,ψp2 = phis[3],phis[2],phis[1],phis[0]
#         d_est = (ψm2 - 8*ψm1 + 8*ψp1 - ψp2)/(12*h_n)

#         # momentum + update
#         g_x   = d_est * s
#         m_x   = β1*m_x + (1-β1)*g_x
#         x    -= a_n * m_x

#         # metrics every 5
#         if n%5==0:
#             # sample one θ (explicitly state steps=T_lmc; can also pass lam>0)
#             θsamp = gibbs_sampler(x, theta0,
#                                   data_tr, labels_dirty,
#                                   η_lmc, steps=T_lmc, lam=lam)[0]

#             # validation loss & accuracies
#             l_val    = val_loss(θsamp,None).item()
#             tr_acc   = compute_acc(forward_mlp(θsamp,data_tr),labels_tr)
#             te_acc   = compute_acc(forward_mlp(θsamp,data_te), labels_te)

#             # dynamic top-k on sigmoid(x)
#             x_sig     = torch.sigmoid(x)
#             k_clean   = int((1-pollute_rate)*n_tr)
#             _, topk  = torch.topk(x_sig, k_clean)
#             x_bin     = torch.zeros_like(x_sig); x_bin[topk]=1
#             prec      = (x_bin*mask_clean).sum()/(x_bin.sum()+1e-8)
#             rec       = (x_bin*mask_clean).sum()/(mask_clean.sum()+1e-8)
#             f1        = 2*prec*rec/(prec+rec+1e-8)

#             print(
#                 f"Iter {n:4d} | Loss={l_val:.4f} | "
#                 f"TrainAcc={tr_acc:.2f}%, TestAcc={te_acc:.2f}% | "
#                 f"P={prec:.3f}, R={rec:.3f}, F1={f1:.3f}"
#             )

# if __name__=='__main__':
#     main()
