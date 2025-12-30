# rhg_toy_jax.py  — RHG with power-law (a0/(t+1)^alpha) step-size schedules
import time

import jax
import jax.numpy as jnp
from jax import grad, jit
from functools import partial
import numpy as np
from typing import Optional, Dict

DIM_K = 2

# ---------------- Toy objectives ----------------
def safe_norm(x, eps=1e-8):
    return jnp.sqrt(jnp.dot(x, x) + eps)

def f(theta, x, eps=1e-8):
    """
    f_wiggle(θ, x) = ||x|| - <x, u(θ)>,  u(θ) = [cosθ, sinθ, 0, …]
    (smoothed norm for stability at x≈0; set eps=0.0 for exact norm)
    """
    d = x.shape[-1]
    u = jnp.zeros(d).at[0].set(jnp.cos(theta)).at[1].set(jnp.sin(theta))
    return safe_norm(x, eps=eps) - jnp.dot(x, u)

def g(theta, x):
    sub_dim = min(DIM_K + 1, x.shape[-1])
    sum_sq = jnp.sum(x[..., :sub_dim] ** 2, axis=-1)
    norm_sq = jnp.sum(x ** 2, axis=-1)
    return 0.25 * (sum_sq - theta**2)**2 - 0.5 * norm_sq

# grads used repeatedly
grad_x_g     = jit(grad(g, argnums=1))
grad_theta_f = jit(grad(f, argnums=0))
grad_x_f     = jit(grad(f, argnums=1))

# ---------------- Inner unroll: x_{t+1} = x_t - beta * ∇_x g ----------------
@partial(jit, static_argnames=("T",))
def inner_unroll(theta, x0, beta, T):
    def step(x, _):
        gx = grad_x_g(theta, x)
        x_next = x - beta * gx
        return x_next, x_next
    _, traj = jax.lax.scan(step, x0, xs=None, length=T)   # traj: [T, d], contains x_1..x_T
    return traj

# ---------------- RHG hypergradient (truncate to last K steps) ----------------
@partial(jit, static_argnames=("T","K"))
def rhg_hypergrad(theta, x_traj, beta, T, K, eps=1e-8):
    """
    Returns ∇_θ f(θ, x_T) + RHG correction from last K inner steps.
    x_traj: [T, d] with x_1..x_T
    """
    x_T = x_traj[-1]
    v = grad_x_f(theta, x_T, eps=eps)          # v_T
    g_theta = grad_theta_f(theta, x_T, eps=eps)

    def body(i, carry):
        v_curr, gth = carry
        t = T - 1 - i
        x_t = jax.lax.dynamic_slice_in_dim(x_traj, start_index=t, slice_size=1, axis=0).squeeze(0)

        # cross term: v_{t+1}^T * ∂^2 g / ∂x ∂θ = ∂/∂θ [ v_{t+1}^T ∇_x g(θ, x_t) ]
        def dot_gradx(th):
            return jnp.dot(v_curr, grad_x_g(th, x_t))
        cross = grad(dot_gradx)(theta)
        gth = gth - beta * cross

        # HVP: (∂^2 g/∂x^2) v_{t+1} via jvp on ∇_x g wrt x
        hvp = jax.jvp(lambda xx: grad_x_g(theta, xx), (x_t,), (v_curr,))[1]
        v_next = v_curr - beta * hvp
        return (v_next, gth)

    K_eff = jnp.minimum(K, T)
    (_, g_theta_final) = jax.lax.fori_loop(0, K_eff, body, (v, g_theta))
    return g_theta_final

# ---------------- One RHG outer step ----------------
@partial(jit, static_argnames=("T","K"))
def rhg_step(theta, x0, *, beta, alpha, T, K, eps=1e-8):
    traj = inner_unroll(theta, x0, beta, T)          # [T, d]
    hypergrad = rhg_hypergrad(theta, traj, beta, T, K, eps=eps)
    theta_new = theta - alpha * hypergrad
    return theta_new, traj

# ---------------- Power-law schedule a_t = a0 / (t+1)^p ----------------
def power_decay(t: int, a0: float, p: float, floor: float = 0.0) -> float:
    return max(a0 / ((t + 1.0) ** p), floor)

# ---------------- Driver with time-decreasing α_t and β_t ----------------
def run_rhg(
    key, theta0, x0, outer_iters,
    T=200, K=200,
    # outer step-size schedule α_t
    alpha0=1e-2, p_alpha=0.5, alpha_floor=0.0,
    # inner step-size schedule β_t (per outer iteration)
    beta0=0.1,  p_beta=0.0,  beta_floor=0.0,
    print_every=10, eps=1e-8
):
    """
    RHG with power-law decays:
      α_t = alpha0 / (t+1)^p_alpha
      β_t = beta0  / (t+1)^p_beta   (applied uniformly across the T inner steps at outer iter t)
    Returns: np.array of θ history with θ0 at index 0
    """
    del key
    theta = jnp.asarray(theta0)
    x0    = jnp.asarray(x0)

    hist_theta = [float(theta)]  # include initialization

    for k in range(outer_iters):
        alpha_k = power_decay(k, alpha0, p_alpha, alpha_floor)
        beta_k  = power_decay(k, beta0,  p_beta,  beta_floor)

        theta, traj = rhg_step(theta, x0, beta=beta_k, alpha=alpha_k, T=T, K=K, eps=eps)
        hist_theta.append(float(theta))

        if (k % print_every) == 0:
            x_T = np.array(traj[-1])
            print(f"RHG[toy]: iter={k:03d}  θ={float(theta): .6f}  "
                  f"α={alpha_k:.3e}  β={beta_k:.3e}  ||x_T||={float(np.linalg.norm(x_T)):.3e}")

    return np.array(hist_theta)


# -----------------------------------------------------------------------------
# Benchmark helpers (time / oracle-cost curves)
# -----------------------------------------------------------------------------

def _oracle_cost_increment_rhg(T: int, K: int) -> int:
    """Coarse per-outer-iteration oracle cost.

    RHG performs:
      - T inner steps with ∇_x g
      - up to K truncated reverse steps, each involving (i) a cross derivative
        computation and (ii) an HVP/JVP through ∇_x g.

    We count this coarsely as: T + 2*K_eff + 2, where the +2 covers the
    terminal ∇_x f and ∇_θ f evaluations.
    """
    K_eff = min(int(T), int(K))
    return int(T) + 2 * K_eff + 2


def run_rhg_profile(
    key, theta0, x0, outer_iters,
    *,
    time_budget_s: Optional[float] = None,
    record_every: int = 1,
    jit_warmup: bool = True,
    quiet: bool = True,
    # mirror run_rhg kwargs
    T=200, K=200,
    alpha0=1e-2, p_alpha=0.5, alpha_floor=0.0,
    beta0=0.1,  p_beta=0.0,  beta_floor=0.0,
    eps=1e-8,
    print_every: int = 50,
) -> Dict[str, np.ndarray]:
    """Time/Cost profiling wrapper around :func:`run_rhg`.

    Returns a dict with keys: theta, time_sec, oracle_cost.
    """
    del key
    theta = jnp.asarray(theta0)
    x0 = jnp.asarray(x0)

    def step_sizes(k: int):
        alpha_k = power_decay(k, alpha0, p_alpha, alpha_floor)
        beta_k = power_decay(k, beta0, p_beta, beta_floor)
        return alpha_k, beta_k

    # JIT warmup (exclude compilation from timings)
    if jit_warmup and outer_iters > 0:
        a0k, b0k = step_sizes(0)
        th_tmp, _traj = rhg_step(theta, x0, beta=b0k, alpha=a0k, T=T, K=K, eps=eps)
        _ = float(th_tmp)

    t0 = time.perf_counter()
    theta_hist = [float(theta)]
    time_hist = [0.0]
    cost_hist = [0]
    cost = 0

    for k in range(outer_iters):
        if time_budget_s is not None and (time.perf_counter() - t0) >= float(time_budget_s):
            break

        alpha_k, beta_k = step_sizes(k)
        theta, _traj = rhg_step(theta, x0, beta=beta_k, alpha=alpha_k, T=T, K=K, eps=eps)
        th_val = float(theta)
        elapsed = time.perf_counter() - t0

        cost += _oracle_cost_increment_rhg(T=T, K=K)
        if (k + 1) % int(record_every) == 0:
            theta_hist.append(th_val)
            time_hist.append(elapsed)
            cost_hist.append(cost)

        if (not quiet) and (k % print_every) == 0:
            print(f"RHG[profile]: [Iter {k:03d}] θ={th_val:.4f}  t={elapsed:.3f}s")

    return {
        "theta": np.asarray(theta_hist, dtype=float),
        "time_sec": np.asarray(time_hist, dtype=float),
        "oracle_cost": np.asarray(cost_hist, dtype=float),
    }

# ---------------- Example usage ----------------
if __name__ == "__main__":
    key = jax.random.PRNGKey(0)
    d = 10
    theta0 = 1.0
    x0 = 1e-3 * jax.random.normal(key, (d,))  # small nonzero init helps avoid x=0 corner

    hist_theta = run_rhg(
        key, theta0, x0, outer_iters=200,
        T=200, K=200,
        alpha0=2e-3, p_alpha=0.5, alpha_floor=1e-5,
        beta0=0.1,  p_beta=0.0,  beta_floor=1e-4,
        print_every=10, eps=1e-8
    )


# ---------------- Example usage ----------------
# if __name__ == "__main__":
#     key = jax.random.PRNGKey(0)
#     d = 10
#     theta0 = 1.0
#     # small nonzero init to avoid x=0 corner (optional)
#     x0 = 1e-3 * jax.random.normal(key, (d,))

#     hist_theta = run_rhg(
#         key, theta0, x0, outer_iters=200,
#         T=200, K=200, alpha0=2, p_alpha=0.5, alpha_floor=1e-5,
#         beta0=1,  p_beta=0.0,  beta_floor=1e-4,
#         print_every=10, eps=1e-8
#     )




# # rhg.py
# import jax
# import jax.numpy as jnp
# from jax import grad, jit
# from functools import partial
# import numpy as np

# # def f(theta, x):
# #     norm = jnp.linalg.norm(x)
# #     u = jnp.zeros_like(x).at[0].set(jnp.cos(theta)).at[1].set(jnp.sin(theta))
# #     return norm - jnp.dot(x, u)

# # def f(theta, x):
# #     norm = jnp.linalg.norm(x, axis=-1)
# #     # build u(theta) = [cos, sin, 0, …, 0]
# #     u = jnp.zeros(x.shape[-1])
# #     u = u.at[0].set(jnp.cos(theta))
# #     u = u.at[1].set(jnp.sin(theta))
# #     base = norm - jnp.dot(x, u)
# #     # high-frequency oscillation
# #     return base + 0.3 * jnp.sin(8.0 * theta)
# def f(theta, x):
#     """
#     f_wiggle(θ, x) = ||x|| - <x, u(θ)> + A * sin(M θ)
#     where u(θ) = [cos θ, sin θ, 0, …, 0]^T in R^d.
#     """
#     A=0.2
#     M=20.0
#     # Euclidean norm of x
#     norm_x = jnp.linalg.norm(x, axis=-1)
#     # build u(theta) = [cos, sin, 0, …, 0]
#     d = x.shape[-1]
#     u = jnp.zeros(d)
#     u = u.at[0].set(jnp.cos(theta))
#     u = u.at[1].set(jnp.sin(theta))
#     # projection term
#     proj = jnp.dot(x, u)
#     # sinusoidal wiggle
#     #wiggle = A * (jnp.sin(M * theta))**2
#     return norm_x - proj #+ wiggle
# def g(theta, x):
#     nsq = jnp.dot(x, x)
#     return 0.25 * (nsq - theta**2)**2 - 0.5 * nsq

# grad_theta_g = jit(grad(g, argnums=0))

# def inner_step(theta, x, lr_inner):
#     return theta - lr_inner * grad_theta_g(theta, x)

# def truncated_forward(theta0, x, lr_inner, T, K):
#     # T-K steps no grad
#     th_mid = jax.lax.fori_loop(0, T-K,
#         lambda i, th: inner_step(th, x, lr_inner),
#         theta0)
#     th_mid = jax.lax.stop_gradient(th_mid)
#     # K steps with grad
#     th_last = jax.lax.fori_loop(0, K,
#         lambda i, th: inner_step(th, x, lr_inner),
#         th_mid)
#     return th_last

# @partial(jit, static_argnames=('T','K'))
# def rhg_step(x, theta0, lr_inner, lr_x, T, K):
#     th_T = truncated_forward(theta0, x, lr_inner, T, K)
#     def val_loss(xx):
#         th = truncated_forward(theta0, xx, lr_inner, T, K)
#         return f(th, xx)
#     grad_x = grad(val_loss)(x)
#     return x - lr_x * grad_x, th_T

# def run_rhg(theta0, x0, outer_iters,
#             lr_inner=1e-2, lr_x=5e-2, T=500, K=200):
#     x = x0
#     hist = []
#     for i in range(outer_iters):
#         x, th_T = rhg_step(x, theta0, lr_inner, lr_x, T, K)
#         hist.append(float(th_T))
#         if i % 10 == 0:
#             print(f"RHG: [Iter {i:03d}] θ={float(th_T):.4f}")
#     return np.array(hist)








# import jax
# import jax.numpy as jnp
# from jax import grad, jit
# from functools import partial
# import numpy as np
# import matplotlib.pyplot as plt

# # --- now f and g work for any d ---
# def f(theta, x):
#     norm = jnp.linalg.norm(x)
#     u = jnp.zeros_like(x)
#     u = u.at[0].set(jnp.cos(theta))
#     u = u.at[1].set(jnp.sin(theta))
#     return norm - jnp.dot(x, u)

# def g(theta, x):
#     nsq = jnp.dot(x, x)
#     return 0.25 * (nsq - theta**2)**2 - 0.5 * nsq

# # gradient of g w.r.t. theta
# grad_theta_g = jit(grad(g, argnums=0))

# def inner_step(theta, x, lr_inner):
#     return theta - lr_inner * grad_theta_g(theta, x)

# def truncated_forward(theta0, x, lr_inner, T, K):
#     # 1) T-K steps without grad
#     th_mid = jax.lax.fori_loop(
#         0, T - K,
#         lambda i, th: inner_step(th, x, lr_inner),
#         theta0
#     )
#     th_mid = jax.lax.stop_gradient(th_mid)

#     # 2) K steps with grad
#     th_last = jax.lax.fori_loop(
#         0, K,
#         lambda i, th: inner_step(th, x, lr_inner),
#         th_mid
#     )
#     return th_last

# @partial(jit, static_argnames=('T','K'))
# def rhg_step(x, theta0, lr_inner, lr_x, T, K):
#     # forward pass to get θ_T
#     th_T = truncated_forward(theta0, x, lr_inner, T, K)

#     # define val_loss( x ) = f(θ_T(x), x)
#     def val_loss(xx):
#         th = truncated_forward(theta0, xx, lr_inner, T, K)
#         return f(th, xx)

#     # hypergradient ∂/∂x val_loss
#     grad_x = grad(val_loss)(x)

#     # hyper‐SGD step on x
#     x_new = x - lr_x * grad_x
#     return x_new, th_T

# if __name__ == "__main__":
#     # choose dimension d
#     d        = 2
#     theta0   = 1.0
#     key      = jax.random.PRNGKey(0)
#     # initialize hyperparameter x in R^d
#     x        = jax.random.normal(key, (d,))
#     lr_inner = 1e-2
#     lr_x     = 5e-2
#     T        = 500
#     K        = 200
#     outer_it = 1000

#     theta_hist = []
#     for i in range(outer_it):
#         x, th_T = rhg_step(x, theta0, lr_inner, lr_x, T, K)
#         theta_hist.append(float(th_T))
#         if i % 10 == 0:
#             print(f"[{i:4d}] θ_T={th_T:.4f}, ||x||={jnp.linalg.norm(x):.4f}")

#     # plotting
#     theta_vals = np.array(theta_hist)
#     iters      = np.arange(len(theta_vals))

#     plt.figure(figsize=(10,4))
#     plt.subplot(1,2,1)
#     plt.plot(iters, theta_vals, label='θ_T')
#     plt.hlines(0, 0, len(iters), colors='k', linestyles='--', label='θ*')
#     plt.xlabel('Hyper‐iteration'); plt.ylabel('θ_T'); plt.legend()

#     plt.subplot(1,2,2)
#     plt.plot(iters, np.abs(theta_vals), label='|θ_T−θ*|')
#     plt.yscale('log'); plt.xlabel('Hyper‐iteration'); plt.title('θ‐error')

#     plt.tight_layout()
#     plt.show()
