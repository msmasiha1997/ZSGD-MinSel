import ssl
# Workaround for SSL certificate issues when downloading MNIST
ssl._create_default_https_context = ssl._create_unverified_context

import sys
import torch
import random
import copy
import numpy as np
import time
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
net_type = 'MLP'       # 'linear' or 'MLP'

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
        self.clean_mask = np.ones(len(target), dtype=np.float32)  # 1=clean, 0=noisy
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
        if self.clean_target is not None:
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

# === NEW === cleaner metrics (precision/recall/F1 on identifying clean points)
@torch.no_grad()
def cleaner_metrics_from_x(x_scores_sigmoid, clean_mask_np, rho):
    """
    x_scores_sigmoid: tensor of shape [n], already passed through sigmoid (in [0,1])
    clean_mask_np: numpy array of 0/1 indicating ground-truth clean (1) vs noisy (0)
    rho: pollution rate in [0,1]
    Returns: precision (%), recall (%), F1 (%), predicted_clean_rate (%)
    """
    scores = x_scores_sigmoid.detach().float()
    n = scores.numel()
    k = max(1, min(n - 1, int(round((1.0 - float(rho)) * n))))  # number predicted clean
    # Threshold by top-(1-rho) fraction
    thresh = torch.topk(scores, k=k, largest=True).values.min()
    y_pred = (scores >= thresh).float()

    y_true = torch.from_numpy(clean_mask_np).to(scores.device).float()
    tp = (y_pred * y_true).sum().item()
    fp = (y_pred * (1.0 - y_true)).sum().item()
    fn = ((1.0 - y_pred) * y_true).sum().item()

    precision = tp / (tp + fp + 1e-12)
    recall    = tp / (tp + fn + 1e-12)
    f1        = 2.0 * precision * recall / (precision + recall + 1e-12)
    pred_rate = y_pred.mean().item()

    return 100*precision, 100*recall, 100*f1, 100*pred_rate

# -----------------------------
# Main routine with closures for fp_map and val_loss
# -----------------------------
def main():
    random.seed(seed); torch.manual_seed(seed)

    # Load MNIST
    mnist = MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
    tr, val, test = split_data(mnist, 5000, 50, 10000)
    tr.pollute(pollute_rate)
    print(f"Pollute rate: {pollute_rate}")
    for ds in (tr, val, test): ds.flatten(); ds.to(device)

    # Initialize hyperparameter x and its optimizer
    x = torch.zeros(len(tr.data), device=device, requires_grad=True)
    opt_x = torch.optim.SGD([x], lr=lr_inner)

    # Define forward for arbitrary params
    def yforward(params, data):
        if net_type == 'linear':
            w, b = params
            return F.linear(data, w, b)
        else:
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

    # val_loss for hypergradient
    def val_loss(params, hparams):
        logits = yforward(params, val.data)
        return F.cross_entropy(logits, val.clean_target)

    # outer loop
    K_eff = min(K, T)
    for outer in range(outer_itr):
        # init model y
        if net_type=='linear':
            net = torch.nn.Linear(tr.data.size(1),10).to(device)
        else:
            net = torch.nn.Sequential(
                torch.nn.Linear(tr.data.size(1),300),
                torch.nn.Sigmoid(),
                torch.nn.Linear(300,10)
            ).to(device)
        params = list(net.parameters())

        # inner GD to collect history
        params_hist = []
        cur = params
        for t in range(T):
            cur = fp_map(cur, [x])
            if t >= T-K_eff: params_hist.append(cur)

        # reverse-mode hypergradient update
        opt_x.zero_grad()
        hg.reverse(params_hist, [x], [fp_map]*len(params_hist), val_loss, set_grad=True)
        opt_x.step()

        # evaluation & metrics
        with torch.no_grad():
            # best test accuracy across history
            best_acc = 0.0
            for p in params_hist:
                logits_te = yforward(p, test.data)
                best_acc = max(best_acc, compute_acc(logits_te, test.clean_target)*100)

            # training accuracy on clean labels for the last y
            logits_train = yforward(cur, tr.data)
            train_acc = compute_acc(logits_train, tr.clean_target)*100

            # validation loss (last y)
            val_loss_val = val_loss(cur, [x]).item()

            # === NEW === cleaner metrics from x on the training set
            x_sig = torch.sigmoid(x)
            prec, rec, f1, pred_rate = cleaner_metrics_from_x(
                x_sig, tr.clean_mask, tr.rho if tr.rho is not None else pollute_rate
            )

            # print everything
            print(
                f"Outer {outer:3d}: "
                f"ValLoss={val_loss_val:.4f} | "
                f"TrainAcc={train_acc:.2f}% | TestAcc(best)={best_acc:.2f}% | "
                f"Cleaner P/R/F1={prec:.2f}/{rec:.2f}/{f1:.2f}% "
                f"(pred_clean_rate={pred_rate:.1f}%, true={(1.0 - tr.rho)*100:.1f}%)"
            )

if __name__=='__main__':
    main()



# import ssl
# # Workaround for SSL certificate issues when downloading MNIST
# ssl._create_default_https_context = ssl._create_unverified_context

# import sys
# import torch
# import random
# import copy
# import numpy as np
# import time
# import torch.nn.functional as F
# from torchvision.datasets import MNIST
# from torchvision import transforms

# # Add hypergrad module from 'hypergrad' folder
# sys.path.append('hypergrad')
# import hypergrad as hg  # reverse-mode hypergradient computation

# # -----------------------------
# # Hyperparameters
# # -----------------------------
# seed = 2424
# pollute_rate = 0.4
# outer_itr = 100        # number of outer RHG steps
# T = 500                # total inner GD steps
# K = 500                # number of steps for reverse-mode (<= T)
# lr = 1e-3             # step size for inner SGD on y
# lr_inner = 0.1         # step size for hyperparameter x
# reg = 0.0              # L2 regularization weight on model params
# net_type = 'MLP'    # 'linear' or 'MLP'

# # -----------------------------
# # Device setup
# # -----------------------------
# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# # -----------------------------
# # Dataset class
# # -----------------------------
# class Dataset:
#     def __init__(self, data, target):
#         self.data = data.float() / 255.0
#         self.clean_target = target.clone()
#         self.dirty_target = None
#         self.clean_mask = np.ones(len(target), dtype=np.float32)
#         self.rho = None

#     def pollute(self, rho):
#         n = len(self.clean_target)
#         idxs = list(range(n)); random.shuffle(idxs)
#         self.dirty_target = self.clean_target.clone()
#         for i in idxs[:int(rho * n)]:
#             choices = list(range(10)); choices.remove(int(self.clean_target[i]))
#             self.dirty_target[i] = random.choice(choices)
#             self.clean_mask[i] = 0.0
#         self.rho = rho

#     def flatten(self):
#         self.data = self.data.view(self.data.size(0), -1)

#     def to(self, device):
#         self.data = self.data.to(device)
#         if self.clean_target is not None:
#             self.clean_target = self.clean_target.to(device)
#         if self.dirty_target is not None:
#             self.dirty_target = self.dirty_target.to(device)

# # -----------------------------
# # Utility functions
# # -----------------------------
# def split_data(dataset, train_n, val_n, test_n):
#     idxs = list(range(len(dataset))); random.shuffle(idxs)
#     data, labels = dataset.data, dataset.targets
#     return (
#         Dataset(data[idxs[:train_n]], labels[idxs[:train_n]]),
#         Dataset(data[idxs[train_n:train_n+val_n]], labels[idxs[train_n:train_n+val_n]]),
#         Dataset(data[idxs[train_n+val_n:train_n+val_n+test_n]], labels[idxs[train_n+val_n:train_n+val_n+test_n]])
#     )

# def compute_acc(logits, targets):
#     preds = logits.argmax(dim=1)
#     return (preds == targets).float().mean().item()

# # -----------------------------
# # Main routine with closures for fp_map and val_loss
# # -----------------------------
# def main():
#     random.seed(seed); torch.manual_seed(seed)

#     # Load MNIST
#     mnist = MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
#     tr, val, test = split_data(mnist, 5000, 50, 10000)
#     tr.pollute(pollute_rate)
#     print(f"Pollute rate: {pollute_rate}")
#     for ds in (tr, val, test): ds.flatten(); ds.to(device)

#     # Initialize hyperparameter x and its optimizer
#     x = torch.zeros(len(tr.data), device=device, requires_grad=True)
#     opt_x = torch.optim.SGD([x], lr=lr_inner)

#     # Define forward for arbitrary params
#     def yforward(params, data):
#         if net_type == 'linear':
#             w, b = params
#             return F.linear(data, w, b)
#         else:
#             w1, b1, w2, b2 = params
#             h = torch.sigmoid(F.linear(data, w1, b1))
#             return F.linear(h, w2, b2)

#     # fp_map: one inner SGD step on y
#     def fp_map(params, hparams):
#         cur_x = hparams[0]
#         logits = yforward(params, tr.data)
#         ce = F.cross_entropy(logits, tr.dirty_target, reduction='none')
#         loss_y = (torch.sigmoid(cur_x) * ce).mean() + reg * sum(torch.norm(p,2)**2 for p in params)
#         grads = torch.autograd.grad(loss_y, params, create_graph=True)
#         return [p - lr * g for p, g in zip(params, grads)]

#     # val_loss for hypergradient
#     def val_loss(params, hparams):
#         logits = yforward(params, val.data)
#         return F.cross_entropy(logits, val.clean_target)

#     # outer loop
#     K_eff = min(K, T)
#     for outer in range(outer_itr):
#         # init model y
#         if net_type=='linear': net = torch.nn.Linear(tr.data.size(1),10).to(device)
#         else: net = torch.nn.Sequential(torch.nn.Linear(tr.data.size(1),300),torch.nn.Sigmoid(),torch.nn.Linear(300,10)).to(device)
#         params = list(net.parameters())

#         # inner GD to collect history
#         params_hist = []
#         cur = params
#         for t in range(T):
#             cur = fp_map(cur, [x])
#             if t >= T-K_eff: params_hist.append(cur)

#         # reverse-mode hypergradient update
#         opt_x.zero_grad()
#         hg.reverse(params_hist, [x], [fp_map]*len(params_hist), val_loss, set_grad=True)
#         opt_x.step()

#         # evaluation & metrics
#         with torch.no_grad():
#             # test accuracy & best g
#             best_acc, best_g = 0.0, float('inf')
#             for p in params_hist:
#                 logits_tr = yforward(p, tr.data)
#                 ce_tr = F.cross_entropy(logits_tr, tr.dirty_target, reduction='none')
#                 g_val = (torch.sigmoid(x)*ce_tr).mean().item()
#                 best_g = min(best_g, g_val)
#                 logits_te = yforward(p, test.data)
#                 best_acc = max(best_acc, compute_acc(logits_te, test.clean_target)*100)
#             # training accuracy on clean labels
#             # evaluate last y
#             logits_train = yforward(cur, tr.data)
#             train_acc = compute_acc(logits_train, tr.clean_target)*100
#             # loss on validation
#             val_loss_val = val_loss(cur, [x]).item()
#             print(f"Outer {outer:3d}: Loss={val_loss_val:.4f}, TrainAcc={train_acc:.2f}%, TestAcc={best_acc:.2f}%", \
#                   f"g={best_g:.4f}")

# if __name__=='__main__':
#     main()
