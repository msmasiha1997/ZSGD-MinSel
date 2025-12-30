# v_pbgd_poly_steps.py
import time

import jax
import jax.numpy as jnp
from jax import grad, jit
import numpy as np
from typing import Optional, Dict

DIM_K = 2

# ---------------- Objective (unchanged) ----------------
def f(theta, x):
    """
    Your current f: 2*||x|| + <x, u(θ)> with u(θ) = [cosθ, sinθ, 0, …].
    """
    norm_x = jnp.linalg.norm(x, axis=-1)
    d = x.shape[-1]
    u = jnp.zeros(d)
    u = u.at[0].set(jnp.cos(theta))
    u = u.at[1].set(jnp.sin(theta))
    proj = jnp.dot(x, u)
    return 2 * norm_x + proj

def g(theta, x):
    sub_dim = min(DIM_K + 1, x.shape[-1])
    sum_sq = jnp.sum(x[..., :sub_dim] ** 2, axis=-1)
    norm_sq = jnp.sum(x ** 2, axis=-1)
    return 0.25 * (sum_sq - theta**2) ** 2 - 0.5 * norm_sq

grad_theta_g = jit(grad(g, argnums=0))

# ---------------- One V-PBGD step (now with per-variable alphas) ----------------
@jit
def v_pbgd_step(theta, x, gamma, alpha_t, alpha_x, beta, T_inner):
    # inner GD on x: x_hat = GD_x^T_inner (g; step beta)
    def body(i, xx):
        return xx - beta * jax.grad(g, argnums=1)(theta, xx)
    x_hat = jax.lax.fori_loop(0, T_inner, body, x)

    # compute grads at (theta, x) (and x_hat for the contrast term)
    dtheta_f = jax.grad(f, argnums=0)(theta, x)
    dtheta_gv = grad_theta_g(theta, x)
    dx_f     = jax.grad(f, argnums=1)(theta, x)
    dx_g     = jax.grad(g, argnums=1)(theta, x)
    dx_g_hat = jax.grad(g, argnums=1)(theta, x_hat)

    theta_new = theta - alpha_t * (dtheta_f + gamma * dtheta_gv)             # descent in θ
    x_new     = x     - alpha_x * (dx_f + gamma * (dx_g - dx_g_hat))         # descent in x (per your formula)
    return theta_new, x_new

# ---------------- Polynomial decay schedule ----------------
def poly_decay(k, *, alpha0, k0=50.0, p=0.5, warmup_steps=0, warmup_alpha0=None, floor=0.0):
    """
    alpha_k = alpha0 / (1 + kk / k0)^p, with optional warmup and floor.
    kk = max(0, k - warmup_steps)
    """
    if warmup_steps > 0 and k < warmup_steps:
        if warmup_alpha0 is None:
            warmup_alpha0 = 0.25 * alpha0
        w = (k + 1) / float(warmup_steps)
        a = (1 - w) * warmup_alpha0 + w * alpha0
        return max(a, floor)
    kk = max(0, k - warmup_steps)
    a = alpha0 / ((1.0 + kk / k0) ** p)
    return max(a, floor)

# ---------------- Driver with polynomially decaying step sizes ----------------
def run_v_pbgd(
    key, theta0, x0, outer_iters,
    # constant gamma (as in your original code)
    gamma0=1.0,
    T_inner=10,
    # θ step-size schedule
    alpha0_theta=0.01, k0_theta=50.0, p_theta=0.2,
    warmup_steps_theta=10, warmup_alpha0_theta=None, floor_theta=1e-4,
    # x step-size schedule
    alpha0_x=0.01, k0_x=50.0, p_x=0.2,
    warmup_steps_x=10, warmup_alpha0_x=None, floor_x=1e-4,
    # inner-loop β schedule
    beta0=0.1, k0_beta=50.0, p_beta=0.5,
    warmup_steps_beta=0, warmup_beta0=None, floor_beta=1e-5,
    # printing
    print_every=10
):
    """
    V-PBGD with polynomially decaying step sizes for θ, x, and the inner-loop β.
    """
    del key  # not used; kept for drop-in compatibility

    theta, x = theta0, x0
    hist = []
    for k in range(outer_iters):
        # per-iteration step sizes
        alpha_t = float(poly_decay(k, alpha0=alpha0_theta, k0=k0_theta, p=p_theta,
                                   warmup_steps=warmup_steps_theta, warmup_alpha0=warmup_alpha0_theta,
                                   floor=floor_theta))
        alpha_x = float(poly_decay(k, alpha0=alpha0_x, k0=k0_x, p=p_x,
                                   warmup_steps=warmup_steps_x, warmup_alpha0=warmup_alpha0_x,
                                   floor=floor_x))
        beta_k  = float(poly_decay(k, alpha0=beta0, k0=k0_beta, p=p_beta,
                                   warmup_steps=warmup_steps_beta, warmup_alpha0=warmup_beta0,
                                   floor=floor_beta))

        theta, x = v_pbgd_step(theta, x, gamma0, alpha_t, alpha_x, beta_k, T_inner)
        hist.append(float(theta))
        if (k % print_every) == 0:
            print(f"VPBGD[poly]: [Iter {k:03d}] θ={float(theta):.4f}  "
                  f"αt={alpha_t:.4e}  αx={alpha_x:.4e}  β={beta_k:.4e}  γ={gamma0:.3f}")
    return np.array(hist)


# -----------------------------------------------------------------------------
# Benchmark helpers (time / oracle-cost curves)
# -----------------------------------------------------------------------------

def _oracle_cost_increment_vpbgd(T_inner: int) -> int:
    """Coarse per-outer-iteration oracle cost.

    We count *explicit* derivative calls appearing in `v_pbgd_step`:
      - inner loop: T_inner times ∇_x g
      - outer: ∇_θ f, ∇_θ g, ∇_x f, and two ∇_x g evaluations (at x and x_hat)
    This is intentionally a coarse proxy for "oracle work".
    """
    return int(T_inner) + 5


def run_v_pbgd_profile(
    key,
    theta0,
    x0,
    outer_iters: int,
    *,
    time_budget_s: Optional[float] = None,
    jit_warmup: bool = True,
    record_every: int = 1,
    # mirror `run_v_pbgd` args
    gamma0=1.0,
    T_inner=10,
    alpha0_theta=0.01, k0_theta=50.0, p_theta=0.2,
    warmup_steps_theta=10, warmup_alpha0_theta=None, floor_theta=1e-4,
    alpha0_x=0.01, k0_x=50.0, p_x=0.2,
    warmup_steps_x=10, warmup_alpha0_x=None, floor_x=1e-4,
    beta0=0.1, k0_beta=50.0, p_beta=0.5,
    warmup_steps_beta=0, warmup_beta0=None, floor_beta=1e-5,
    print_every: int = 10,
    quiet: bool = True,
) -> Dict[str, np.ndarray]:
    """Time/Cost profiled V-PBGD outer loop.

    Returns a dict with keys: `theta`, `time_sec`, `oracle_cost`.
    The returned arrays include the initialization at index 0.
    """
    del key  # kept for API compatibility

    theta = jnp.asarray(theta0)
    x = jnp.asarray(x0)

    def step_sizes(k: int):
        alpha_t = float(poly_decay(k, alpha0=alpha0_theta, k0=k0_theta, p=p_theta,
                                   warmup_steps=warmup_steps_theta, warmup_alpha0=warmup_alpha0_theta,
                                   floor=floor_theta))
        alpha_xk = float(poly_decay(k, alpha0=alpha0_x, k0=k0_x, p=p_x,
                                    warmup_steps=warmup_steps_x, warmup_alpha0=warmup_alpha0_x,
                                    floor=floor_x))
        beta_k = float(poly_decay(k, alpha0=beta0, k0=k0_beta, p=p_beta,
                                  warmup_steps=warmup_steps_beta, warmup_alpha0=warmup_beta0,
                                  floor=floor_beta))
        return alpha_t, alpha_xk, beta_k

    # JIT warmup (exclude compilation from timings)
    if jit_warmup and outer_iters > 0:
        a_t0, a_x0, b0 = step_sizes(0)
        th_tmp, x_tmp = v_pbgd_step(theta, x, gamma0, a_t0, a_x0, b0, T_inner)
        _ = float(th_tmp)  # blocks until ready

    t0 = time.perf_counter()
    theta_hist = [float(theta)]
    time_hist = [0.0]
    cost_hist = [0]
    cost = 0

    for k in range(outer_iters):
        if time_budget_s is not None and (time.perf_counter() - t0) >= float(time_budget_s):
            break

        a_t, a_xk, b_k = step_sizes(k)
        theta, x = v_pbgd_step(theta, x, gamma0, a_t, a_xk, b_k, T_inner)

        # device sync
        th_val = float(theta)
        elapsed = time.perf_counter() - t0

        cost += _oracle_cost_increment_vpbgd(T_inner)
        if (k + 1) % int(record_every) == 0:
            theta_hist.append(th_val)
            time_hist.append(elapsed)
            cost_hist.append(cost)

        if (not quiet) and (k % print_every) == 0:
            print(f"VPBGD[profile]: [Iter {k:03d}] θ={th_val:.4f}  t={elapsed:.3f}s")

    return {
        "theta": np.asarray(theta_hist, dtype=float),
        "time_sec": np.asarray(time_hist, dtype=float),
        "oracle_cost": np.asarray(cost_hist, dtype=float),
    }

# # ---------------- Example usage ----------------
# if __name__ == "__main__":
#     key = jax.random.PRNGKey(0)
#     d = 10
#     theta0 = 0.0
#     x0 = jax.random.normal(key, (d,))

#     # Default: mild warmup for θ and x; β decays without warmup
#     hist = run_v_pbgd(key, theta0, x0, outer_iters=300,
#                       gamma0=1.0, T_inner=10,
#                       alpha0_theta=0.01, k0_theta=50.0, p_theta=0.5,
#                       alpha0_x=0.01,    k0_x=50.0,    p_x=0.5,
#                       beta0=0.1,        k0_beta=50.0, p_beta=0.5)
