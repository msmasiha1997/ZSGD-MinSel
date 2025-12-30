# iaptt_gm_poly_steps.py
import jax
import jax.numpy as jnp
from jax import grad, jit, value_and_grad
from functools import partial
import numpy as np

# ---------------- Objective (same as your VPBGD toy) ----------------
def f(theta, x):
    """
    f(θ, x) = 2*||x|| + <x, u(θ)>, with u(θ) = [cosθ, sinθ, 0, …].
    """
    norm_x = jnp.linalg.norm(x, axis=-1)
    d = x.shape[-1]
    u = jnp.zeros(d)
    u = u.at[0].set(jnp.cos(theta))
    u = u.at[1].set(jnp.sin(theta))
    proj = jnp.dot(x, u)
    return 2.0 * norm_x + proj

def g(theta, x):
    """
    g(θ, x) = 0.25*(||x||^2 - θ^2)^2 - 0.5*||x||^2  (nonconvex in x).
    """
    nsq = jnp.dot(x, x)
    return 0.25 * (nsq - theta**2)**2 - 0.5 * nsq

# Upper-level objective (default: just f; set gamma_ul>0 to blend in g)
def F_upper(theta, x, gamma_ul):
    return f(theta, x) + gamma_ul * g(theta, x)

# ---------------- Polynomial decay schedule (matches your API) ----------------
def poly_decay(k, *, alpha0, k0=50.0, p=0.5, warmup_steps=0, warmup_alpha0=None, floor=0.0):
    """
    alpha_k = alpha0 / (1 + kk / k0)^p with optional warmup and floor.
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

# ---------------- One IAPTT-GM step (with fixed F_star_fn scan) ----------------
@partial(jit, static_argnames=("T_inner",))
def iaptt_gm_step(theta, z, *, alpha_t, alpha_z, beta, T_inner, gamma_ul):
    """
    IAPTT-GM step:
      1) Inner follower trajectory: x_{k+1} = x_k - β ∇_x g(θ, x_k), k=0..T_inner-1, with x_0 = z
      2) Pessimistic truncation: choose k̄ = argmax_k F_upper(θ, x_k)
      3) Upper updates (descent): θ ← θ - α_t ∇_θ F_upper(θ, x_{k̄}),  z ← z - α_z ∇_z F_upper(θ, x_{k̄})

    Returns:
      theta_new, z_new, kbar (int32), F_star (float)
    """

    # Build trajectory x_1..x_T (emit x_next so xs collects the trajectory)
    def inner_step(x, _):
        gx = jax.grad(g, argnums=1)(theta, x)
        x_next = x - beta * gx
        return x_next, x_next

    _, xs = jax.lax.scan(inner_step, z, xs=None, length=T_inner)   # xs: [T_inner, d]

    # Pessimistic selection along the trajectory
    losses = jax.vmap(lambda xk: F_upper(theta, xk, gamma_ul))(xs)  # [T_inner]
    kbar = jnp.argmax(losses, axis=0)                               # scalar int
    x_star = jax.lax.dynamic_slice_in_dim(xs, kbar, 1, axis=0).squeeze(0)

    # Truncated UL for gradients wrt θ and z
    def F_star_fn(th, zz):
        # Re-generate the trajectory under (th, zz) and pick the same k̄
        def inner_step_local(x, _):
            gx_local = jax.grad(g, argnums=1)(th, x)
            x_next = x - beta * gx_local
            return x_next, x_next  # IMPORTANT: emit x_next to collect the trajectory
        _, xs_local = jax.lax.scan(inner_step_local, zz, xs=None, length=T_inner)
        # Use the same (non-diff) k̄ index for truncation
        x_kbar = jax.lax.dynamic_slice_in_dim(
            xs_local, jax.lax.stop_gradient(kbar), 1, axis=0
        ).squeeze(0)
        return F_upper(th, x_kbar, gamma_ul)

    (F_star_val, (dtheta, dz)) = value_and_grad(F_star_fn, argnums=(0, 1))(theta, z)

    theta_new = theta - alpha_t * dtheta
    z_new     = z     - alpha_z * dz
    return theta_new, z_new, kbar, F_star_val

# ---------------- Driver (poly schedules like your VPBGD runner) ----------------
def run_iaptt_gm(
    key, theta0, z0, outer_iters,
    T_inner=10,
    gamma_ul=0.0,  # 0.0 => UL is f only; >0 to blend in g
    # θ step-size schedule
    alpha0_theta=0.01, k0_theta=50.0, p_theta=0.2,
    warmup_steps_theta=10, warmup_alpha0_theta=None, floor_theta=1e-4,
    # z step-size schedule
    alpha0_z=0.01, k0_z=50.0, p_z=0.2,
    warmup_steps_z=10, warmup_alpha0_z=None, floor_z=1e-4,
    # inner β schedule
    beta0=0.1, k0_beta=50.0, p_beta=0.5,
    warmup_steps_beta=0, warmup_beta0=None, floor_beta=1e-5,
    # printing
    print_every=10
):
    """
    IAPTT-GM with polynomially decaying step sizes for θ, z, and inner β.
    Args:
      theta0: scalar θ initial value
      z0:     vector z ∈ R^d used as the follower's initialization
    """
    del key  # retained for API symmetry with your VPBGD runner

    theta = jnp.asarray(theta0)
    z     = jnp.asarray(z0)
    hist_theta = []
    hist_kbar  = []

    for k in range(outer_iters):
        # per-iteration step sizes
        alpha_t = float(poly_decay(k, alpha0=alpha0_theta, k0=k0_theta, p=p_theta,
                                   warmup_steps=warmup_steps_theta, warmup_alpha0=warmup_alpha0_theta,
                                   floor=floor_theta))
        alpha_z = float(poly_decay(k, alpha0=alpha0_z, k0=k0_z, p=p_z,
                                   warmup_steps=warmup_steps_z, warmup_alpha0=warmup_alpha0_z,
                                   floor=floor_z))
        beta_k  = float(poly_decay(k, alpha0=beta0, k0=k0_beta, p=p_beta,
                                   warmup_steps=warmup_steps_beta, warmup_alpha0=warmup_beta0,
                                   floor=floor_beta))

        theta, z, kbar, F_star = iaptt_gm_step(
            theta, z,
            alpha_t=alpha_t, alpha_z=alpha_z,
            beta=beta_k, T_inner=T_inner, gamma_ul=gamma_ul
        )

        hist_theta.append(float(theta))
        hist_kbar.append(int(kbar))

        if (k % print_every) == 0:
            print(f"IAPTT-GM[poly]: [Iter {k:03d}] θ={float(theta):.4f}  "
                  f"αt={alpha_t:.4e}  αz={alpha_z:.4e}  β={beta_k:.4e}  "
                  f"T={T_inner}  k̄={int(kbar)+1}  F*={float(F_star):.6f}  γ_UL={gamma_ul:.3f}")

    return np.array(hist_theta), np.array(hist_kbar)

# ---------------- Example usage ----------------
if __name__ == "__main__":
    key = jax.random.PRNGKey(0)
    d = 20
    theta0 = 1.0
    z0 = jnp.ones(d)

    hist_theta, hist_kbar = run_iaptt_gm(
        key, theta0, z0, outer_iters=200,
        T_inner=10,
        gamma_ul=0.0,  # set >0 to include g in the UL
        alpha0_theta=0.02, p_theta=0.25,
        alpha0_z=0.02, p_z=0.25,
        beta0=0.2, p_beta=0.5,
        print_every=10
    )
