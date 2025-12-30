import ssl
ssl._create_default_https_context = ssl._create_unverified_context

import torch
import torch.nn.functional as F
import random, math, time, copy
from torchvision.datasets import MNIST
from torchvision import transforms
from torch.nn.utils import parameters_to_vector

# -----------------------------
# Hyperparameters
# -----------------------------
seed         = 2424
pollute_rate = 0.5
n_tr, n_val, n_te = 5000, 5000, 10000
hidden_dim   = 300

# --- G-PBGD (first phase) ---
lry              = 0.5     # y‐lr
lrx              = 0.3     # x‐lr
gamma_init       = 0.0
gamma_max        = 37.0
gamma_argmax_step= 5000
outer_itr_gpbgd  = 10000
reg              = 0.0

# --- Zeroth-Order PSGD (second phase) ---
M            = 5
T_lmc        = 200
eta_lmc0     = 1.0
gamma_lmc    = 0.2
lam          = 0.0
delta        = 0.1
a0           = 1.0
h0           = 1e-1
alpha        = 0.2
beta_exp     = 0.2
n0           = 1
eta_beta     = 0.1
inner_beta   = 20
outer_steps_z= 200

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# -----------------------------
# Load & corrupt data
# -----------------------------
def load_data():
    mn = MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
    idxs = torch.randperm(len(mn.data), device=device)
    tr_i  = idxs[:n_tr]
    val_i = idxs[n_tr:n_tr+n_val]
    te_i  = idxs[n_tr+n_val:n_tr+n_val+n_te]

    X_tr = mn.data[tr_i].float().view(n_tr,-1).to(device)/255.0
    y_tr = mn.targets[tr_i].to(device)
    X_val= mn.data[val_i].float().view(n_val,-1).to(device)/255.0
    y_val= mn.targets[val_i].to(device)
    X_te = mn.data[te_i].float().view(n_te,-1).to(device)/255.0
    y_te = mn.targets[te_i].to(device)

    # keep true clean labels
    y_tr_clean = y_tr.clone()
    # corrupt a fraction
    y_tr_dirty = y_tr.clone()
    perm = torch.randperm(n_tr, device=device)
    k    = int(pollute_rate * n_tr)
    y_tr_dirty[perm[:k]] = torch.randint(0,10,(k,),device=device)
    # mask of actually clean
    mask_clean = torch.ones(n_tr,device=device)
    mask_clean[perm[:k]] = 0.0

    return X_tr,y_tr_clean,y_tr_dirty,mask_clean, X_val,y_val, X_te,y_te

# -----------------------------
# Helpers
# -----------------------------
def compute_acc(model_or_logits, A, B=None):
    if B is None:
        logits, targets = model_or_logits, A
    else:
        logits, targets = model_or_logits(A), B
    return (logits.argmax(dim=1)==targets).float().mean().item()*100

def l2_norm(params):
    return sum(torch.norm(p,2)**2 for p in params)

def val_loss_model(model,X,y):
    return F.cross_entropy(model(X),y)

# -----------------------------
# Build a 2-layer MLP
# -----------------------------
def make_mlp(input_dim):
    return torch.nn.Sequential(
        torch.nn.Linear(input_dim, hidden_dim),
        torch.nn.Sigmoid(),
        torch.nn.Linear(hidden_dim, 10)
    ).to(device)

# -----------------------------
# Phase 1: G-PBGD
# -----------------------------
def run_gpbgd(X_tr,y_tr_clean,y_tr_dirty,mask_clean,X_val,y_val,X_te,y_te):
    net       = make_mlp(X_tr.size(1))
    x         = torch.zeros(n_tr, device=device, requires_grad=True)
    opt_y     = torch.optim.SGD(net.parameters(), lr=lry)
    opt_x     = torch.optim.SGD([x],                lr=lrx)

    gamma      = gamma_init
    step_gamma = (gamma_max - gamma_init)/gamma_argmax_step

    print("=== Phase 1: G-PBGD ===")
    for itr in range(outer_itr_gpbgd):
        net.train()
        opt_y.zero_grad(); opt_x.zero_grad()

        # validation loss
        f_y   = val_loss_model(net, X_val, y_val)
        # training loss weighted
        logits= net(X_tr)
        ce    = F.cross_entropy(logits, y_tr_dirty, reduction='none')
        g_xy  = (torch.sigmoid(x)*ce).mean() + reg*l2_norm(net.parameters())
        # hypergrad norm
        grads = torch.autograd.grad(g_xy, net.parameters(), create_graph=True)
        gn2   = sum((g**2).sum() for g in grads)
        # penalized objective
        penalty = f_y + (gamma/2)*gn2
        decay   = min(1.0/(gamma+1e-8),1.0)
        loss    = decay*penalty
        loss.backward()

        opt_x.step(); opt_y.step()
        gamma = min(gamma_max, gamma+step_gamma)

        if itr % 1000 == 0:
            net.eval()
            with torch.no_grad():
                vl  = val_loss_model(net,X_val,y_val).item()
                ta  = compute_acc(net,X_tr,y_tr_clean)
                te  = compute_acc(net,X_te, y_te)
                xb  = (torch.sigmoid(x)>=0.5).float()
                prec= (xb*mask_clean).sum()/(xb.sum()+1e-8)
                rec = (xb*mask_clean).sum()/(mask_clean.sum()+1e-8)
                f1  = 2*prec*rec/(prec+rec+1e-8)
            print(f"[G {itr:5d}] ValLoss={vl:.4f}  "
                  f"TrainAcc={ta:.2f}%  TestAcc={te:.2f}%  "
                  f"P={prec:.3f} R={rec:.3f} F1={f1:.3f}")

    θ0 = parameters_to_vector(net.parameters()).detach()
    x0 = x.detach().clone()
    return x0, θ0

# -----------------------------
# Phase 2: Zeroth-Order PSGD with Gibbs
# -----------------------------
def forward_mlp(theta, data):
    D_in = data.size(1)
    idx  = 0
    w1   = theta[idx:idx+D_in*hidden_dim].view(hidden_dim,D_in); idx+=D_in*hidden_dim
    b1   = theta[idx:idx+hidden_dim];                   idx+=hidden_dim
    w2   = theta[idx:idx+hidden_dim*10].view(10,hidden_dim); idx+=hidden_dim*10
    b2   = theta[idx:idx+10]
    h    = torch.sigmoid(data.matmul(w1.t())+b1)
    return h.matmul(w2.t())+b2

def gibbs_sampler(x, θ0, X, Y, η):
    θ = θ0.unsqueeze(0).repeat(M,1) + 0.01*torch.randn(M,θ0.numel(),device=device)
    θ.requires_grad_(True)
    for _ in range(T_lmc):
        G = torch.zeros_like(θ)
        for i in range(M):
            loss_w = (torch.sigmoid(x)*F.cross_entropy(
                forward_mlp(θ[i],X), Y, reduction='none')).mean()
            g = torch.autograd.grad(loss_w, θ[i],
                                    retain_graph=True,
                                    allow_unused=True)[0]
            if g is None: g = torch.zeros_like(θ[i])
            G[i] = g
        noise = torch.randn_like(θ)*math.sqrt(2*η*lam)
        θ     = θ - η*G + noise
        θ     = θ.detach().requires_grad_(True)
    return θ

def eval_phi(x,θ0,X_tr,y_tr_dirty,X_val,y_val,η):
    S = gibbs_sampler(torch.sigmoid(x),θ0,X_tr,y_tr_dirty,η)
    f = torch.zeros(M,device=device)
    for i in range(M):
        f[i] = F.cross_entropy(forward_mlp(S[i],X_val), y_val)
    β = torch.zeros((),device=device)
    for _ in range(inner_beta):
        ind   = (f>β).float()
        gradb = 1 - (1/delta)*ind.mean()
        β     = β - eta_beta*gradb
    return β + (1/delta)*torch.clamp(f-β,min=0.0).mean()

def run_zeroorder(x0,θ0,X_tr,y_tr_clean,y_tr_dirty,mask_clean,X_val,y_val,X_te,y_te):
    x = x0.clone().detach().requires_grad_(True)
    print("\n=== Phase 2: Zero-Order init from G-PBGD ===")
    for n in range(outer_steps_z):
        η_lmc = eta_lmc0/(n+1)**gamma_lmc
        h_n   = h0/(n+1)**alpha
        a_n   = a0 if n<n0 else a0/(n+1)**beta_exp
        s     = torch.randint(0,2,(n_tr,),device=device).float()*2-1

        φs=[]
        for m in (2,1,-1,-2):
            φs.append(eval_phi(x + m*h_n*s,
                              θ0,
                              X_tr,y_tr_dirty,
                              X_val,y_val,
                              η_lmc))
        ψ_m2,ψ_m1,ψ_p1,ψ_p2 = φs[3],φs[2],φs[1],φs[0]
        d_est = (ψ_m2 - 8*ψ_m1 + 8*ψ_p1 - ψ_p2)/(12*h_n)
        x     = (x - a_n*(d_est*s)).detach().requires_grad_(True)

        if n%20==0:
            samp = gibbs_sampler(torch.sigmoid(x),
                                 θ0,
                                 X_tr,y_tr_dirty,
                                 η_lmc)[0]
            val_l=F.cross_entropy(forward_mlp(samp,X_val), y_val).item()
            chains = gibbs_sampler(torch.sigmoid(x),
                                   θ0,
                                   X_tr,y_tr_dirty,
                                   η_lmc)
            tr_a = max(compute_acc(forward_mlp(ch,X_tr), y_tr_clean) for ch in chains)
            te_a = max(compute_acc(forward_mlp(ch,X_te),  y_te)       for ch in chains)
            xb   = (torch.sigmoid(x)>=0.5).float()
            prec = (xb*mask_clean).sum()/(xb.sum()+1e-8)
            rec  = (xb*mask_clean).sum()/(mask_clean.sum()+1e-8)
            f1   = 2*prec*rec/(prec+rec+1e-8)
            print(f"[Z {n:4d}] ValLoss={val_l:.4f}  "
                  f"TrainAcc={tr_a:.2f}%  TestAcc={te_a:.2f}%  "
                  f"P={prec:.3f} R={rec:.3f} F1={f1:.3f}")

# -----------------------------
# Main entry
# -----------------------------
def main():
    (X_tr,  y_tr_clean, y_tr_dirty, mask_clean,
     X_val, y_val,
     X_te,  y_te) = load_data()

    x0, θ0 = run_gpbgd(X_tr, y_tr_clean, y_tr_dirty, mask_clean,
                       X_val, y_val, X_te, y_te)

    run_zeroorder(x0, θ0,
                  X_tr, y_tr_clean, y_tr_dirty, mask_clean,
                  X_val, y_val,
                  X_te,  y_te)

if __name__=='__main__':
    main()
