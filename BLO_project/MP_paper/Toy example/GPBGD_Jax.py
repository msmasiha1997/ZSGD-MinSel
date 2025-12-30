# g_pbgd_poly_steps.py
import jax
import jax.numpy as jnp
from jax import grad, jit
import numpy as np

# ---------------- Objective (unchanged from yours) ----------------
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
    nsq = jnp.dot(x, x)
    return 0.25 * (nsq - theta**2)**2 - 0.5 * nsq

grad_theta_g = jit(grad(g, argnums=0))

def phi(theta, x, gamma):
    # Same as your code: f + 0.5*gamma*||∂g/∂θ||^2
    return f(theta, x) + 0.5 * gamma * jnp.sum(grad_theta_g(theta, x)**2)

# ---------------- One GPBGD step (same rule; per-iter alphas) ----------------
@jit
def g_pbgd_step(theta, x, gamma, alpha_t, alpha_x):
    dtheta = grad(phi, argnums=0)(theta, x, gamma)
    dx     = grad(phi, argnums=1)(theta, x, gamma)
    # min in theta, max in x
    return theta - alpha_t * dtheta, x - alpha_x * dx

# ---------------- Polynomial decay schedules ----------------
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

# ---------------- Driver with time-varying (poly) step sizes ----------------
def run_g_pbgd(
    theta0, x0, outer_iters,
    # gamma ramp (unchanged)
    gamma_init=0.0, gamma_max=5.0, gamma_ramp=250,
    # θ polynomial schedule params
    alpha0_theta=0.02, k0_theta=50.0, p_theta=0.5,
    warmup_steps_theta=10, warmup_alpha0_theta=None, floor_theta=1e-4,
    # x polynomial schedule params
    alpha0_x=0.01, k0_x=50.0, p_x=0.5,
    warmup_steps_x=10, warmup_alpha0_x=None, floor_x=5e-5,
    # printing
    print_every=10
):
    """
    Uses only polynomial decay step sizes (no Adam, no classes).
    """
    theta, x = theta0, x0
    hist = []
    for k in range(outer_iters):
        # gamma ramp
        gamma = min(gamma_max, gamma_init + (gamma_max - gamma_init) * (k / float(gamma_ramp)))
        # per-iter step sizes (poly decay)
        a_t = float(poly_decay(
            k, alpha0=alpha0_theta, k0=k0_theta, p=p_theta,
            warmup_steps=warmup_steps_theta, warmup_alpha0=warmup_alpha0_theta, floor=floor_theta
        ))
        a_x = float(poly_decay(
            k, alpha0=alpha0_x, k0=k0_x, p=p_x,
            warmup_steps=warmup_steps_x, warmup_alpha0=warmup_alpha0_x, floor=floor_x
        ))
        # update
        theta, x = g_pbgd_step(theta, x, gamma, a_t, a_x)
        hist.append(float(theta))
        if (k % print_every) == 0:
            print(f"GPBGD[poly]: [Iter {k:03d}] θ={float(theta):.4f}  αt={a_t:.4e}  αx={a_x:.4e}  γ={float(gamma):.3f}")
    return np.array(hist)


    # Fixed-LR run (for comparison)
    # hist_fixed = run_g_pbgd(theta0, x0, outer_iters=300,
    #                         alpha_theta=0.02, alpha_x=0.01,
    #                         gamma_init=0.0, gamma_max=5.0, gamma_ramp=250,
    #                         use_adaptive=False)


# import jax
# import jax.numpy as jnp
# from jax import grad, jit
# import numpy as np
# import matplotlib.pyplot as plt

# # --- toy f and g now in R^d ---
# def f(theta, x):
#     norm = jnp.linalg.norm(x)
#     u = jnp.zeros_like(x)
#     u = u.at[0].set(jnp.cos(theta))
#     u = u.at[1].set(jnp.sin(theta))
#     return norm - jnp.dot(x, u)

# def g(theta, x):
#     norm_sq = jnp.dot(x, x)
#     return 0.25 * (norm_sq - theta**2)**2 - 0.5 * norm_sq

# # gradients
# grad_theta_g = jit(grad(g, argnums=0))
# grad_theta_f = jit(grad(f, argnums=0))
# grad_x_f     = jit(grad(f, argnums=1))
# grad_x_g     = jit(grad(g, argnums=1))

# @jit
# def g_pbgd_step(theta, x, gamma, alpha_theta, alpha_x):
#     # penalized objective φ(θ,x)
#     def phi(th, xx):
#         return f(th, xx) + 0.5 * gamma * jnp.sum(grad_theta_g(th, xx)**2)

#     # compute gradients of φ
#     dtheta_phi = grad(phi, argnums=0)(theta, x)
#     dx_phi     = grad(phi, argnums=1)(theta, x)

#     # gradient steps
#     theta_new = theta - alpha_theta * dtheta_phi
#     x_new     = x     - alpha_x     * dx_phi

#     return theta_new, x_new

# def run_g_pbgd(
#     theta0, x0,
#     K=2000,
#     alpha_theta=0.01,
#     alpha_x=0.005,
#     gamma_init=0.0,
#     gamma_max=10.0,
#     gamma_ramp_iters=1000
# ):
#     theta = theta0
#     x     = x0
#     gamma = gamma_init

#     history = {'theta': [], 'x': [], 'gamma': []}

#     for k in range(K):
#         # linear ramp of gamma
#         gamma = jnp.minimum(gamma_max,
#              gamma_init + (gamma_max - gamma_init) * k / float(gamma_ramp_iters)
#         )
#         # one G-PBGD step
#         theta, x = g_pbgd_step(theta, x, gamma, alpha_theta, alpha_x)
#         # record
#         history['theta'].append(theta)
#         history['x'].append(x)
#         history['gamma'].append(gamma)
#         if k % 10 == 0:
#             print(f"Iter {k:4d}: θ={theta:.4f}, γ={gamma:.4f}")

#     return theta, x, history

# if __name__ == "__main__":
#     d      = 20                              # now choose any dimension
#     key    = jax.random.PRNGKey(0)
#     theta0 = 1.0
#     x0     = jax.random.normal(key, (d,))   # x in R^d

#     final_theta, final_x, hist = run_g_pbgd(
#         theta0, x0,
#         K=2000,
#         alpha_theta=0.02,
#         alpha_x=0.01,
#         gamma_init=0.0,
#         gamma_max=5.0,
#         gamma_ramp_iters=500
#     )
#     print("Done:", final_theta, final_x)

#     # --- plotting θ ↔ its error ---
#     theta_vals = np.array([float(t) for t in hist['theta']])
#     iters      = np.arange(len(theta_vals))

#     plt.figure(figsize=(10,4))
#     plt.subplot(1,2,1)
#     plt.plot(iters, theta_vals, label='θₙ')
#     plt.hlines(0, 0, len(iters),       # fixed usage of hlines
#                colors='k', linestyles='--', label='θ*')
#     plt.xlabel('Iteration'); plt.ylabel('θ'); plt.legend()

#     plt.subplot(1,2,2)
#     plt.plot(iters, np.abs(theta_vals), label='|θₙ−θ*|')
#     plt.yscale('log'); plt.xlabel('Iteration'); plt.title('θ-error')

#     plt.tight_layout()
#     plt.show()
