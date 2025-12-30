"""PSZO-MinSel (zeroth-order) baseline for the toy BLO benchmark.

This file now also includes a lightweight profiling wrapper
(:func:`run_zero_pbgd_profile`) that records progress versus wall-clock time
and a coarse lower-level oracle-cost proxy.
"""

# zero_pbgd_accel.py
import time
import jax
import jax.numpy as jnp
from jax import grad, jit, vmap, random, lax
from functools import partial
from typing import Iterable, Tuple

import numpy as np
from typing import Optional, Dict

DIM_K = 2

# ----------------- Your f, g (unchanged) -----------------
def f(theta, x):
    norm_x = jnp.linalg.norm(x, axis=-1)
    d = x.shape[-1]
    u = jnp.zeros(d)
    u = u.at[0].set(jnp.cos(theta))
    u = u.at[1].set(jnp.sin(theta))
    proj = jnp.dot(x, u)
    return 2*norm_x + proj

def g(theta, x):
    sub_dim = min(DIM_K + 1, x.shape[-1])
    sum_sq = jnp.sum(x[..., :sub_dim] ** 2, axis=-1)
    norm_sq = jnp.sum(x**2, axis=-1)
    return 0.25 * (sum_sq - theta**2)**2 - 0.5 * norm_sq

# grad wrt θ for the regularizer
grad_theta_g = jit(grad(g, argnums=0))

# ----------------- Variational surrogate φ and β-step (unchanged) -----------------
def phi_ld(theta, beta, samples, delta):
    fvals = f(theta, samples)
    return beta + (1.0/delta)*jnp.mean(jnp.maximum(fvals - beta, 0.0))

grad_phi_beta = jit(grad(phi_ld, argnums=1))

def make_estimate_beta_jax(L_inner, L_beta):
    @jit
    def estimate_beta(theta, beta0, samples, delta, eta_beta):
        def body(_, bb):
            g_b = grad_phi_beta(theta, bb, samples, delta)
            return jnp.clip(bb - eta_beta*g_b, -L_beta, L_beta)
        return lax.fori_loop(0, L_inner, body, beta0)
    return estimate_beta

# ----------------- LMC with external noise (enables CRN) -----------------
# noise has shape (steps, M, d); each time step: x <- x - η*g_x + sqrt(2 η λ) * noise[t]
@jit
def lmc_with_noise(theta, x_init, noise, eta_lmc, lambda_param, clip_norm=10.0):
    steps = noise.shape[0]
    # vectorized grad_x g
    grad_x_g = vmap(grad(lambda t, xi: g(t, xi), argnums=1), in_axes=(None,0))

    def body(i, x):
        gx = grad_x_g(theta, x)
        x_new = x - eta_lmc * gx + jnp.sqrt(2.0 * eta_lmc * lambda_param) * noise[i]
        norms = jnp.linalg.norm(x_new, axis=-1, keepdims=True)
        scale = jnp.minimum(1.0, clip_norm / (norms + 1e-8))
        return x_new * scale

    return lax.fori_loop(0, steps, body, x_init)

# ----------------- Schedules -----------------
def poly_decay(k, *, alpha0, k0=50.0, p=0.5, warmup_steps=0, warmup_alpha0=None, floor=0.0):
    if warmup_steps > 0 and k < warmup_steps:
        if warmup_alpha0 is None:
            warmup_alpha0 = 0.25 * alpha0
        w = (k + 1) / float(warmup_steps)
        a = (1 - w) * warmup_alpha0 + w * alpha0
        return max(a, floor)
    kk = max(0, k - warmup_steps)
    a = alpha0 / ((1.0 + kk / k0) ** p)
    return max(a, floor)

# ----------------- Accelerated Algorithm 3 (ZO-VPBGD) -----------------
def algorithm_3_accelerated(
    rng, theta0, beta0, d,
    # SA schedules
    h0=0.1,  alpha_h=0.3,    h_floor=1e-4,   warmup_h=10,  warmup_h0=None,
    a0=1e-3, alpha_a=0.6,    a_floor=1e-5,   warmup_a=10,  warmup_a0=None,
    K=5,                           # MC reps per φ evaluation
    # LMC params
    lambda_param=0.1, eta_lmc=1e-3,
    T_burnin=20, T_lmc=100, M=200, clip_norm=10.0,
    # β-update params
    delta=0.1, L_beta=10.0, L_inner=20, eta_beta=0.01,
    # outer loop
    N_outer=200, theta_min=-jnp.pi, theta_max=jnp.pi,
    # acceleration toggles
    use_five_point=False,          # False => 2-point central difference
    momentum=0.8,                  # heavy-ball μ in [0,1)
    ema_rho=0.0,                   # gradient EMA weight in (0,1]; 0 => off
    use_persistent_chains=True,    # keep chains across iters
    use_crn=True                   # reuse the SAME noise across θ±h shifts
):
    """
    Returns:
      theta_final, theta_avg, history (θ_n), phi_hist (φ at θ_n using base samples)
    """
    estimate_beta = make_estimate_beta_jax(L_inner, L_beta)

    key = rng
    theta = float(theta0)
    beta = float(beta0)
    theta_avg = float(theta0)
    v_mom = 0.0           # momentum state
    g_ema = 0.0           # EMA state (optional)

    # persistent chains (start once)
    if use_persistent_chains:
        key, sk = random.split(key)
        x_state = random.normal(sk, (M, d))
    else:
        x_state = None

    history, phi_hist = [], []

    for n in range(N_outer):
        # ---- schedules ----
        h_n = poly_decay(n, alpha0=h0,  p=alpha_h, k0=50.0,
                         warmup_steps=warmup_h,  warmup_alpha0=warmup_h0, floor=h_floor)
        a_n = poly_decay(n, alpha0=a0,  p=alpha_a, k0=50.0,
                         warmup_steps=warmup_a,  warmup_alpha0=warmup_a0, floor=a_floor)

        # ---- reference starting state for all θ-shifts this iter ----
        key, kb, ks = random.split(key, 3)

        if use_persistent_chains:
            burn_noise = random.normal(kb, (T_burnin, M, d))
            x_ref = lmc_with_noise(theta, x_state, burn_noise, eta_lmc, lambda_param, clip_norm)
        else:
            x_init = random.normal(kb, (M, d))
            burn_noise = random.normal(random.split(kb)[0], (T_burnin, M, d))
            x_ref = lmc_with_noise(theta, x_init, burn_noise, eta_lmc, lambda_param, clip_norm)

        # ---- base samples at current θ (for β update & logging φ) ----
        #   (These also refresh x_state if persistent)
        noise_base = random.normal(ks, (T_lmc, M, d))
        samples_base = lmc_with_noise(theta, x_ref, noise_base, eta_lmc, lambda_param, clip_norm)

        # β update at θ with base samples
        beta = float(estimate_beta(theta, beta, samples_base, delta, eta_beta))
        phi_n = float(phi_ld(theta, beta, samples_base, delta))
        phi_hist.append(phi_n)

        if use_persistent_chains:
            x_state = samples_base  # persist for next outer step

        # ---- build CRN noise bank for K reps (same across ±h shifts) ----
        # one noise tensor per rep; reused for each stencil evaluation
        noise_bank = []
        for _ in range(K):
            key, kn = random.split(key)
            noise_bank.append(random.normal(kn, (T_lmc, M, d)))
        if use_crn:
            noise_bank = jnp.stack(noise_bank, axis=0)

        # helper: evaluate φ at θ_shift using CRN (averaged over K reps)
        def eval_phi_at(theta_shift):
            if use_crn:
                def single_eval(noise):
                    samp = lmc_with_noise(theta_shift, x_ref, noise, eta_lmc, lambda_param, clip_norm)
                    b = estimate_beta(theta_shift, beta, samp, delta, eta_beta)
                    return phi_ld(theta_shift, b, samp, delta)
                vals = jax.vmap(single_eval)(noise_bank)
                return float(jnp.mean(vals))

            acc = 0.0
            for k_rep in range(K):
                kn = random.fold_in(key, (n + 1) * (k_rep + 1))
                noise = random.normal(kn, (T_lmc, M, d))
                samp = lmc_with_noise(theta_shift, x_ref, noise, eta_lmc, lambda_param, clip_norm)
                b = estimate_beta(theta_shift, beta, samp, delta, eta_beta)
                acc += phi_ld(theta_shift, b, samp, delta)
            return acc / K

        # ---- zeroth-order gradient (2-pt or 5-pt) with CRN ----
        if not use_five_point:
            ψ_m1 = float(eval_phi_at(theta - h_n))
            ψ_p1 = float(eval_phi_at(theta + h_n))
            g_est = (ψ_p1 - ψ_m1) / (2.0 * h_n)
        else:
            ψ_m2 = float(eval_phi_at(theta - 2*h_n))
            ψ_m1 = float(eval_phi_at(theta -   h_n))
            ψ_p1 = float(eval_phi_at(theta +   h_n))
            ψ_p2 = float(eval_phi_at(theta + 2*h_n))
            g_est = (ψ_m2 - 8*ψ_m1 + 8*ψ_p1 - ψ_p2) / (12.0 * h_n)

        # ---- gradient smoothing (EMA) & momentum ----
        if ema_rho > 0.0:
            g_ema = (1.0 - ema_rho) * g_ema + ema_rho * g_est
            g_dir = g_ema
        else:
            g_dir = g_est

        v_mom = momentum * v_mom + g_dir          # heavy-ball
        theta = float(jnp.clip(theta - a_n * v_mom, theta_min, theta_max))

        # ---- Polyak–Ruppert averaging (reporting only) ----
        theta_avg = (theta_avg * n + theta) / (n + 1)

        history.append(theta)
        if n % 10 == 0:
            print(f"ZO-VPBGD[accel]: [Iter {n:03d}] θ={theta:.4f}  φ={phi_n:.4f}  "
                  f"a={a_n:.2e} h={h_n:.2e} |g|={abs(g_est):.2e}")

    return float(theta), float(theta_avg), jnp.array(history), jnp.array(phi_hist)

# ----------------- Runner (unchanged API) -----------------
def run_zero_pbgd(
    rng, theta0, beta0, d,
    N_outer=2000,
    **algo_kwargs
):
    theta_f, theta_avg, hist, phi_hist = algorithm_3_accelerated(
        rng, theta0, beta0, d,
        N_outer=N_outer,
        **algo_kwargs
    )
    return np.array([float(t) for t in hist])


# -----------------------------------------------------------------------------
# Benchmark helpers (time / oracle-cost curves)
# -----------------------------------------------------------------------------

def _oracle_cost_increment_pszo(*, M: int, T_burnin: int, T_lmc: int, K: int, use_five_point: bool) -> int:
    """Coarse per-outer-iteration lower-level oracle cost.

    We count the number of per-particle evaluations of ∇_x g performed by LMC.
    Each LMC step evaluates ∇_x g for every particle.

    Per outer iteration we run:
      - Burn-in: T_burnin LMC steps (M particles)
      - Base sampling: T_lmc LMC steps (M particles)
      - Zeroth-order stencil evaluations: n_shifts * K LMC runs, each of length T_lmc

    where n_shifts is 2 (central difference) or 4 (five-point stencil).
    """
    n_shifts = 4 if use_five_point else 2
    return int(M) * (int(T_burnin) + int(T_lmc) * (1 + n_shifts * int(K)))


def run_zero_pbgd_profile(
    rng,
    theta0,
    beta0,
    d,
    *,
    outer_iters: int,
    time_budget_s: Optional[float] = None,
    record_every: int = 1,
    jit_warmup: bool = True,
    quiet: bool = True,
    print_every: int = 50,
    # algorithm_3_accelerated kwargs (subset mirrors main_compare.py defaults)
    h0=0.1,  alpha_h=0.3,    h_floor=1e-4,   warmup_h=10,  warmup_h0=None,
    a0=1e-3, alpha_a=0.6,    a_floor=1e-5,   warmup_a=10,  warmup_a0=None,
    K=5,
    lambda_param=0.1, eta_lmc=1e-3,
    T_burnin=20, T_lmc=100, M=200, clip_norm=10.0,
    delta=0.1, L_beta=10.0, L_inner=20, eta_beta=0.01,
    theta_min=-jnp.pi, theta_max=jnp.pi,
    use_five_point=False, momentum=0.8, ema_rho=0.0,
    use_persistent_chains=True, use_crn=True,
) -> Dict[str, np.ndarray]:
    """Profile PSZO-MinSel versus wall-clock time and a coarse oracle cost.

    Returns a dict with keys: theta, time_sec, oracle_cost.
    """
    estimate_beta = make_estimate_beta_jax(L_inner, L_beta)

    key = rng
    theta = float(theta0)
    beta = float(beta0)
    theta_avg = float(theta0)
    v_mom = 0.0
    g_ema = 0.0

    # persistent chains (start once)
    if use_persistent_chains:
        key, sk = random.split(key)
        x_state = random.normal(sk, (M, d))
    else:
        x_state = None

    # JIT warmup (compile lmc_with_noise + estimate_beta) before timing
    if jit_warmup and outer_iters > 0:
        wk, w1, w2 = random.split(key, 3)
        x_init = random.normal(w1, (M, d))
        noise = random.normal(w2, (max(1, int(T_burnin)), M, d))
        x_tmp = lmc_with_noise(theta, x_init, noise, eta_lmc, lambda_param, clip_norm)
        b_tmp = estimate_beta(theta, beta, x_tmp, delta, eta_beta)
        p_tmp = phi_ld(theta, b_tmp, x_tmp, delta)
        _ = float(p_tmp)

    t0 = time.perf_counter()
    theta_hist = [float(theta)]
    time_hist = [0.0]
    cost_hist = [0]
    cost = 0

    for n in range(int(outer_iters)):
        if time_budget_s is not None and (time.perf_counter() - t0) >= float(time_budget_s):
            break

        # ---- schedules ----
        h_n = poly_decay(n, alpha0=h0,  p=alpha_h, k0=50.0,
                         warmup_steps=warmup_h,  warmup_alpha0=warmup_h0, floor=h_floor)
        a_n = poly_decay(n, alpha0=a0,  p=alpha_a, k0=50.0,
                         warmup_steps=warmup_a,  warmup_alpha0=warmup_a0, floor=a_floor)

        # ---- reference starting state for all θ-shifts this iter ----
        key, kb, ks = random.split(key, 3)

        if use_persistent_chains:
            burn_noise = random.normal(kb, (T_burnin, M, d))
            x_ref = lmc_with_noise(theta, x_state, burn_noise, eta_lmc, lambda_param, clip_norm)
        else:
            x_init = random.normal(kb, (M, d))
            burn_noise = random.normal(random.split(kb)[0], (T_burnin, M, d))
            x_ref = lmc_with_noise(theta, x_init, burn_noise, eta_lmc, lambda_param, clip_norm)

        # ---- base samples at current θ (for β update & logging φ) ----
        noise_base = random.normal(ks, (T_lmc, M, d))
        samples_base = lmc_with_noise(theta, x_ref, noise_base, eta_lmc, lambda_param, clip_norm)

        beta = float(estimate_beta(theta, beta, samples_base, delta, eta_beta))
        _phi_n = float(phi_ld(theta, beta, samples_base, delta))

        if use_persistent_chains:
            x_state = samples_base

        # ---- build CRN noise bank for K reps (same across ±h shifts) ----
        noise_bank = []
        for _ in range(K):
            key, kn = random.split(key)
            noise_bank.append(random.normal(kn, (T_lmc, M, d)))
        if use_crn:
            noise_bank = jnp.stack(noise_bank, axis=0)

        def eval_phi_at(theta_shift):
            if use_crn:
                def single_eval(noise):
                    samp = lmc_with_noise(theta_shift, x_ref, noise, eta_lmc, lambda_param, clip_norm)
                    b = estimate_beta(theta_shift, beta, samp, delta, eta_beta)
                    return phi_ld(theta_shift, b, samp, delta)
                vals = jax.vmap(single_eval)(noise_bank)
                return float(jnp.mean(vals))

            acc = 0.0
            for k_rep in range(K):
                kn = random.fold_in(key, (n + 1) * (k_rep + 1))
                noise = random.normal(kn, (T_lmc, M, d))
                samp = lmc_with_noise(theta_shift, x_ref, noise, eta_lmc, lambda_param, clip_norm)
                b = estimate_beta(theta_shift, beta, samp, delta, eta_beta)
                acc += phi_ld(theta_shift, b, samp, delta)
            return acc / K

        # ---- zeroth-order gradient (2-pt or 5-pt) ----
        if not use_five_point:
            psi_m1 = float(eval_phi_at(theta - h_n))
            psi_p1 = float(eval_phi_at(theta + h_n))
            g_est = (psi_p1 - psi_m1) / (2.0 * h_n)
        else:
            psi_m2 = float(eval_phi_at(theta - 2 * h_n))
            psi_m1 = float(eval_phi_at(theta - h_n))
            psi_p1 = float(eval_phi_at(theta + h_n))
            psi_p2 = float(eval_phi_at(theta + 2 * h_n))
            g_est = (psi_m2 - 8 * psi_m1 + 8 * psi_p1 - psi_p2) / (12.0 * h_n)

        if ema_rho > 0.0:
            g_ema = (1.0 - ema_rho) * g_ema + ema_rho * g_est
            g_dir = g_ema
        else:
            g_dir = g_est

        v_mom = momentum * v_mom + g_dir
        theta = float(jnp.clip(theta - a_n * v_mom, theta_min, theta_max))

        theta_avg = (theta_avg * n + theta) / (n + 1)

        # log
        elapsed = time.perf_counter() - t0
        cost += _oracle_cost_increment_pszo(M=M, T_burnin=T_burnin, T_lmc=T_lmc, K=K, use_five_point=use_five_point)
        if (n + 1) % int(record_every) == 0:
            theta_hist.append(float(theta))
            time_hist.append(elapsed)
            cost_hist.append(cost)

        if (not quiet) and (n % print_every) == 0:
            print(f"PSZO-MinSel[profile]: [Iter {n:03d}] θ={theta:.4f}  t={elapsed:.3f}s")

    return {
        "theta": np.asarray(theta_hist, dtype=float),
        "time_sec": np.asarray(time_hist, dtype=float),
        "oracle_cost": np.asarray(cost_hist, dtype=float),
    }


def run_multi_seed(
    d: int,
    N_outer: int,
    seeds: Iterable[int] = range(10),
    theta0: float = 0.5,
    beta0: float = 0.0,
    **algo_kwargs,
) -> Tuple[np.ndarray, float, float]:
    """Run PSZO-MinSel across multiple seeds (default 10) and report statistics."""
    finals = []
    for s in seeds:
        rng = random.PRNGKey(int(s))
        hist = run_zero_pbgd(
            rng, theta0=theta0, beta0=beta0, d=d, N_outer=N_outer,
            **algo_kwargs,
        )
        finals.append(hist[-1])

    arr = np.asarray(finals, dtype=float)
    mean_val = float(arr.mean())
    std_val = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    print(f"[PSZO-MinSel] Final θ (d={d}, N_outer={N_outer}) over {len(arr)} seeds: "
          f"{mean_val:.6f} ± {std_val:.6f}")
    return arr, mean_val, std_val


if __name__ == "__main__":
    run_multi_seed(
        d=5,
        N_outer=700,
        seeds=range(10),
        lambda_param=0.01, eta_lmc=1e-3,
        T_burnin=20, T_lmc=100, M=200, clip_norm=10.0,
        delta=0.1, L_beta=10.0, L_inner=20, eta_beta=0.01,
        theta_min=-jnp.pi, theta_max=jnp.pi,
        use_five_point=False, momentum=0.8, ema_rho=0.0,
        use_persistent_chains=True, use_crn=True,
        h0=0.02, alpha_h=0.4, h_floor=1e-4, warmup_h=10, warmup_h0=None,
        a0=5e-2, alpha_a=0.4, a_floor=1e-5, warmup_a=20, warmup_a0=None,
        K=5,
    )




# import jax
# import jax.numpy as jnp
# from jax import jit, grad, vmap, random, lax
# from functools import partial
# import numpy as np
# import matplotlib.pyplot as plt


# # 1) Define f and g for arbitrary d
# def f(theta, x):
#     # x: (..., d), theta: scalar
#     norm = jnp.linalg.norm(x, axis=-1)
#     # unit vector u(theta) in R^d
#     d = x.shape[-1]
#     u = jnp.zeros(d).at[0].set(jnp.cos(theta)).at[1].set(jnp.sin(theta))
#     proj = jnp.dot(x, u)
#     return norm - proj

# def g(theta, x):
#     # x: (..., d), theta: scalar
#     norm_sq = jnp.sum(x**2, axis=-1)
#     return 0.25 * (norm_sq - theta**2)**2 - 0.5 * norm_sq

# # 2) Gibbs sampler (LMC) for µ_λ^θ over R^d
# @partial(jit, static_argnames=('num_chains','steps','d'))
# def gibbs_sampler(key, theta, num_chains, steps, eta_lmc, lambda_param, d, clip_norm=10.0):
#     x = random.normal(key, (num_chains, d))
#     # vectorized grad_x g
#     grad_x_g = vmap(grad(lambda t, xi: g(t, xi), argnums=1), in_axes=(None,0))
#     def body_fn(_, state):
#         x, key = state
#         key, sk = random.split(key)
#         gx = grad_x_g(theta, x)
#         noise = jnp.sqrt(2 * eta_lmc) * random.normal(sk, x.shape)
#         x_new = x - (eta_lmc / lambda_param) * gx + noise
#         norms = jnp.linalg.norm(x_new, axis=1, keepdims=True)
#         scale = jnp.minimum(1.0, clip_norm / (norms + 1e-8))
#         return (x_new * scale, key)
#     x_final, _ = lax.fori_loop(0, steps, body_fn, (x, key))
#     return x_final


# def plot_lmc(
#     key,theta,
#     lambda_param=0.1,
#     eta_lmc=1e-4,
#     T=500,
#     M=500,
#     clip_norm=10.0
# ):
#     """
#     Produces two plots in R^2 using the existing gibbs_sampler:
#       1) Scatter of final positions from M independent LMC chains.
#       2) ||x_t|| vs t for one representative chain.
#     Assumes gibbs_sampler(theta, num_samples, T, eta_lmc, lambda_param, d) is defined.
#     """
#     d = 2

#     # 1) Scatter of final samples
#     # gibbs_sampler will init M chains in R^2, run T steps each, and return their final x
#     final_samples = gibbs_sampler(key, theta, M, T, eta_lmc, lambda_param, d)

#     plt.figure(figsize=(6,6))
#     plt.scatter(final_samples[:,0], final_samples[:,1], s=12, color='C1', alpha=0.8)
#     plt.title(f"LMC Final Samples (d=2)  θ={theta}, λ={lambda_param}")
#     plt.xlabel("x[0]")
#     plt.ylabel("x[1]")
#     plt.axis('equal')
#     plt.grid(True)
#     plt.show()
# # 3) Variational φ_{λ,δ}(θ,β), and its ∂/∂β via auto‐diff
# def phi_ld(theta, beta, samples, delta):
#     fvals = f(theta, samples)                            # shape (M,)
#     return beta + (1.0 / delta) * jnp.mean(
#       jnp.maximum(fvals - beta, 0.0)                      # elementwise hinge
#     )

# grad_phi_beta = jit(grad(phi_ld, argnums=1))

# def make_estimate_beta_jax(L_inner: int, L_beta: float):
#     @jit
#     def estimate_beta(theta, beta0, samples, delta, eta_beta):
#         def body_fn(_, bb):
#             g_b = grad_phi_beta(theta, bb, samples, delta)
#             return jnp.clip(bb - eta_beta * g_b, -L_beta, L_beta)
#         return lax.fori_loop(0, L_inner, body_fn, beta0)
#     return estimate_beta


# def algorithm_3_high_accuracy(
#     rng, theta0, beta0, d,
#     # SA schedules
#     h0=0.1, a0=1e-3, alpha=0.2, beta_exp=0.6,
#     K=5,                   # Monte-Carlo reps per shift
#     # everything else as before…
#     lambda_param=0.1, eta_lmc=1e-3,
#     T_burnin=20, T_lmc=100, M=200,
#     delta=0.1, L_beta=10.0, L_inner=20, eta_beta=0.01,
#     N_outer=200, theta_min=-jnp.pi, theta_max=jnp.pi
# ):
#     estimate_beta = make_estimate_beta_jax(L_inner, L_beta)
#     theta       = theta0
#     beta        = beta0
#     theta_avg   = theta0
#     key         = rng
#     history, phi_hist = [], []

#     for n in range(N_outer):
#         # 1) LMC burn-in + sample
#         key, sk = random.split(key)
#         _       = gibbs_sampler(sk, theta, M, T_burnin, eta_lmc, lambda_param, d)
#         key, sk = random.split(key)
#         samples = gibbs_sampler(sk, theta, M, T_lmc, eta_lmc, lambda_param, d)

#         # 2) β-update + record φ
#         beta   = estimate_beta(theta, beta, samples, delta, eta_beta)
#         phi_n  = phi_ld(theta, beta, samples, delta)
#         phi_hist.append(phi_n)

#         # 3) Schedules
#         h_n       = h0    / (n+1)**alpha
#         a_n       = a0    / (n+1)**beta_exp

#         # helper to evaluate φ at θ+shift with K MC reps
#         def eval_phi_at(θ_shift):
#             acc = 0.0
#             nonlocal key
#             for _ in range(K):
#                 key, sk = random.split(key)
#                 samp = gibbs_sampler(sk, θ_shift, M, T_lmc, eta_lmc, lambda_param, d)
#                 b   = estimate_beta(θ_shift, beta, samp, delta, eta_beta)
#                 acc += phi_ld(θ_shift, b, samp, delta)
#             return acc / K

#         # 4) Five-point FD
#         ψ_m2 = eval_phi_at(theta - 2*h_n)
#         ψ_m1 = eval_phi_at(theta -   h_n)
#         ψ_p1 = eval_phi_at(theta +   h_n)
#         ψ_p2 = eval_phi_at(theta + 2*h_n)

#         g_est = (ψ_m2 - 8*ψ_m1 + 8*ψ_p1 - ψ_p2) / (12 * h_n)

#         # 5) θ-update + optional averaging
#         theta     = jnp.clip(theta - a_n * g_est, theta_min, theta_max)
#         theta_avg = (theta_avg * n + theta) / (n + 1)
#         history.append(theta)
#         if n % 10 == 0:
#              print(f"[Iter {n:03d}] ηθ={a_n:.2e}, ρ={h_n:.2e}, θ={float(theta):.4f}, φ={float(phi_n):.4f}")

#     return theta, theta_avg, jnp.stack(history), jnp.stack(phi_hist)



# # 6) Example run for arbitrary d
# if __name__ == "__main__":
#     #key = random.PRNGKey(0)
#     d = 20                 # e.g. 5‐dimensional lower‐level space
#     theta0, beta0 = 1, 0.1

#     rng = random.PRNGKey(0)
#     final_theta, final_theta_avg, theta_hist, phi_hist = algorithm_3_high_accuracy( 
#     rng, theta0, beta0, d,
#     # SA schedules
#     h0=0.1, a0=6*1e-2, alpha=0.2, beta_exp=0.6,
#     K=5,                   # Monte-Carlo reps per shift
#     # everything else as before…
#     lambda_param=0.01, eta_lmc=1e-4,
#     T_burnin=20, T_lmc=100, M=100,
#     delta=0.1, L_beta=10.0, L_inner=20, eta_beta=0.01,
#     N_outer=2000, theta_min=-jnp.pi, theta_max=jnp.pi
#     )
    
#     print("Final θ:", float(final_theta))
#     rng = jax.random.PRNGKey(0)
#     plot_lmc(rng, theta=final_theta, lambda_param=0.01, eta_lmc=1e-4, T=500, M=200, clip_norm=10.0)

# def Fmax(theta): return 2*np.sqrt(1+theta**2)

# iters = np.arange(len(theta_hist))

# plt.figure(figsize=(12,4))
# plt.subplot(1,3,1)
# plt.plot(iters, theta_hist, label='θ_n')
# plt.hlines(0, iters[0], iters[-1], colors='k', linestyles='--', label='θ*')
# plt.xlabel('Iteration'); plt.ylabel('θ'); plt.legend()

# plt.subplot(1,3,2)
# plt.plot(iters, np.abs(theta_hist), label='|θ_n−θ*|')
# plt.yscale('log'); plt.xlabel('Iteration'); plt.ylabel('Error'); plt.title('θ‐error')

# plt.subplot(1,3,3)
# plt.plot(iters, phi_hist, label='surrogate φ_n')
# plt.plot(iters, Fmax(theta_hist), '--', label='true Fmax(θ_n)')
# plt.xlabel('Iteration'); plt.legend()
# plt.tight_layout(); plt.show()
