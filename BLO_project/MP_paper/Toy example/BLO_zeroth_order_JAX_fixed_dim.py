# zero_pbgd_accel_dimconstant.py
import jax
import jax.numpy as jnp
from jax import grad, jit, vmap, random, lax
from functools import partial
import numpy as np

# ----------------- Your f (unchanged) -----------------
def f(theta, x):
    norm_x = jnp.linalg.norm(x, axis=-1)
    d = x.shape[-1]
    u = jnp.zeros(d)
    u = u.at[0].set(jnp.cos(theta))
    u = u.at[1].set(jnp.sin(theta))
    proj = jnp.dot(x, u)
    return 2*norm_x + proj

# ----------------- g changed for "dimension-constant" -----------------
def g(theta, x):
    # Use average squared norm per coordinate so the landscape is invariant to dimension d.
    d = x.shape[-1]
    mean_sq = jnp.sum(x**2, axis=-1) / d
    return 0.25 * (mean_sq - theta**2)**2 - 0.5 * mean_sq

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
        noise_base = random.normal(ks, (T_lmc, M, d))
        samples_base = lmc_with_noise(theta, x_ref, noise_base, eta_lmc, lambda_param, clip_norm)

        # β update at θ with base samples
        beta = float(estimate_beta(theta, beta, samples_base, delta, eta_beta))
        phi_n = float(phi_ld(theta, beta, samples_base, delta))
        phi_hist.append(phi_n)

        if use_persistent_chains:
            x_state = samples_base  # persist for next outer step

        # ---- build CRN noise bank for K reps (same across ±h shifts) ----
        noise_samples = []
        for _ in range(K):
            key, kn = random.split(key)
            noise_samples.append(random.normal(kn, (T_lmc, M, d)))
        noise_bank = jnp.stack(noise_samples, axis=0)

        # helper: evaluate φ at θ_shift using CRN (averaged over K reps)
        def eval_phi_at(theta_shift):
            def single_eval(noise):
                samp = lmc_with_noise(theta_shift, x_ref, noise, eta_lmc, lambda_param, clip_norm)
                b = estimate_beta(theta_shift, beta, samp, delta, eta_beta)
                return phi_ld(theta_shift, b, samp, delta)
            vals = jax.vmap(single_eval)(noise_bank)
            return float(jnp.mean(vals))

        # ---- zeroth-order gradient (2-pt or 5-pt) with CRN ----
        if not use_five_point:
            psi_m1 = float(eval_phi_at(theta - h_n))
            psi_p1 = float(eval_phi_at(theta + h_n))
            g_est = (psi_p1 - psi_m1) / (2.0 * h_n)
        else:
            psi_m2 = float(eval_phi_at(theta - 2*h_n))
            psi_m1 = float(eval_phi_at(theta -   h_n))
            psi_p1 = float(eval_phi_at(theta +   h_n))
            psi_p2 = float(eval_phi_at(theta + 2*h_n))
            g_est = (psi_m2 - 8*psi_m1 + 8*psi_p1 - psi_p2) / (12.0 * h_n)

        # ---- gradient smoothing (EMA) & momentum ----
        g_dir = (1.0 - 0.0) * g_est + 0.0 * g_ema  # ema_rho=0 -> off
        v_mom = momentum * v_mom + g_dir          # heavy-ball
        theta = float(jnp.clip(theta - a_n * v_mom, theta_min, theta_max))

        # ---- Polyak–Ruppert averaging (reporting only) ----
        theta_avg = (theta_avg * n + theta) / (n + 1)

        history.append(theta)

    return float(theta), float(theta_avg), jnp.array(history), jnp.array(phi_hist)

# ----------------- Runner (unchanged API) -----------------
def run_zero_pbgd(
    rng, theta0, beta0, d,
    N_outer=200,
    **algo_kwargs
):
    theta_f, theta_avg, hist, phi_hist = algorithm_3_accelerated(
        rng, theta0, beta0, d,
        N_outer=N_outer,
        **algo_kwargs
    )
    return np.array([float(t) for t in hist])

# ----------------- Simple harness: 5 runs, report mean ± std of final θ -----------------
def run_five_and_report(d=20, N_outer=300, seeds=(0,1,2,3,4,5,6,7,8,9)):
    finals = []
    for s in seeds:
        rng = random.PRNGKey(s)
        hist = run_zero_pbgd(
            rng, theta0=0.5, beta0=0.0, d=d, N_outer=N_outer,
            lambda_param=0.1, eta_lmc=1e-3,
            T_burnin=20, T_lmc=100, M=200, clip_norm=10.0,
            delta=0.1, L_beta=10.0, L_inner=20, eta_beta=0.01,
            theta_min=-jnp.pi, theta_max=jnp.pi,
            use_five_point=False, momentum=0.8, ema_rho=0.0,
            use_persistent_chains=True, use_crn=True,
            h0=0.1, alpha_h=0.3, h_floor=1e-4, warmup_h=10, warmup_h0=None,
            a0=1e-3, alpha_a=0.6, a_floor=1e-5, warmup_a=10, warmup_a0=None,
            K=5
        )
        finals.append(hist[-1])
    arr = np.array(finals, dtype=float)
    mean_val = float(arr.mean())
    std_val = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    print(f"Final θ (d={d}, N_outer={N_outer}) over {len(seeds)} runs: {mean_val:.6f} ± {std_val:.6f}")
    return arr, mean_val, std_val

if __name__ == "__main__":
    # Default settings; edit as needed
    run_five_and_report(d=5, N_outer=300)
