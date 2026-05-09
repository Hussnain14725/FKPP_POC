import numpy as np

def _div_D_grad_u(u, D, dx):
    """
    Compute div(D * grad(u)) using central finite differences.
    Pure NumPy, no GPU dependencies.
    """
    ux = np.gradient(u, dx, axis=0)
    uy = np.gradient(u, dx, axis=1)
    uz = np.gradient(u, dx, axis=2)

    Fx = D['Dxx'] * ux + D['Dxy'] * uy + D['Dxz'] * uz
    Fy = D['Dxy'] * ux + D['Dyy'] * uy + D['Dyz'] * uz
    Fz = D['Dxz'] * ux + D['Dyz'] * uy + D['Dzz'] * uz

    return (np.gradient(Fx, dx, axis=0) +
            np.gradient(Fy, dx, axis=1) +
            np.gradient(Fz, dx, axis=2))

def stable_dt_survival(alpha, D_diag_max, dx, safety=0.4):
    """Compute stable time step from CFL-like condition."""
    max_alpha = float(alpha.max())
    if D_diag_max > 1e-10:
        dt_diff = safety * (dx ** 2) / (2.0 * D_diag_max * 3.0)
    else:
        dt_diff = 1e10
    dt_react = safety / (max_alpha + 1e-10)
    return min(dt_diff, dt_react)

def run_survival_pde(u0, alpha, D, brain_mask,
                     T_days=90.0, dt=None, dx=1.0,
                     snapshot_days=None, verbose=True):
    """
    Solve ∂u/∂t = D∇²u – α·u  (penumbra survival model).
    All computations are on CPU (NumPy).
    
    Parameters
    ----------
    u0 : ndarray (H,W,D) – initial viability (1 in perfusion deficit)
    alpha : ndarray (H,W,D) – death rate
    D : dict of ndarrays – diffusion tensor components
    brain_mask : ndarray (H,W,D) bool
    T_days : float
    dt : float or None (auto‑computed)
    dx : float – voxel spacing in mm
    snapshot_days : list of float – times to save intermediate states
    verbose : bool

    Returns
    -------
    u_final : ndarray (H,W,D) float32
    snapshots : list of (time, u_array)
    """
    if snapshot_days is None:
        snapshot_days = [0.0, 30.0, 60.0, 90.0]

    # Auto time step
    max_D = max(float(D['Dxx'].max()),
                float(D['Dyy'].max()),
                float(D['Dzz'].max()))
    if dt is None:
        dt = stable_dt_survival(alpha, max_D, dx)
        if verbose:
            print(f"  Auto dt = {dt:.5f} days")

    n_steps = int(np.ceil(T_days / dt))
    dt_actual = T_days / n_steps
    report_every = max(1, n_steps // 10)

    u = np.clip(u0.copy().astype(np.float64), 0.0, 1.0) * brain_mask
    snapshots = []
    snapped_times = set()

    if 0.0 in snapshot_days:
        snapshots.append((0.0, u.copy()))
        snapped_times.add(0.0)

    for step in range(1, n_steps + 1):
        t = step * dt_actual
        u = u + dt_actual * (_div_D_grad_u(u, D, dx) - alpha * u)
        u = np.clip(u, 0.0, 1.0) * brain_mask

        if not np.isfinite(u).all():
            print(f"  NaN detected at step {step}")
            break

        for snap_t in snapshot_days:
            if snap_t not in snapped_times and t >= snap_t:
                snapshots.append((snap_t, u.copy()))
                snapped_times.add(snap_t)

        if verbose and step % report_every == 0:
            dead_vox = (u < 0.5).sum()
            print(f"  t={t:.1f}/{T_days} d | min(u)={u.min():.3f} | dead vox={dead_vox}")

    if T_days not in snapped_times:
        snapshots.append((T_days, u.copy()))

    return u.astype(np.float32), snapshots

def binarize_lesion(u_pred, threshold=0.5):
    """Convert viability to binary lesion mask (dead tissue = 1)."""
    return (u_pred < threshold).astype(np.uint8)
