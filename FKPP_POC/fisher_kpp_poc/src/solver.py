import numpy as np

# Attempt GPU import
try:
    import cupy as cp
    _GPU_AVAILABLE = True
except ImportError:
    _GPU_AVAILABLE = False

_GPU_MESSAGE_PRINTED = False   # only print once

def _to_gpu(arr):
    if _GPU_AVAILABLE and isinstance(arr, np.ndarray):
        return cp.asarray(arr)
    return arr

def _to_cpu(arr):
    if _GPU_AVAILABLE and hasattr(arr, 'get'):
        return arr.get()
    return arr

def _div_D_grad_u(u, D, dx):
    xp = cp.get_array_module(u) if _GPU_AVAILABLE else np

    ux = xp.gradient(u, dx, axis=0)
    uy = xp.gradient(u, dx, axis=1)
    uz = xp.gradient(u, dx, axis=2)

    Fx = D['Dxx'] * ux + D['Dxy'] * uy + D['Dxz'] * uz
    Fy = D['Dxy'] * ux + D['Dyy'] * uy + D['Dyz'] * uz
    Fz = D['Dxz'] * ux + D['Dyz'] * uy + D['Dzz'] * uz

    return (xp.gradient(Fx, dx, axis=0) +
            xp.gradient(Fy, dx, axis=1) +
            xp.gradient(Fz, dx, axis=2))

def stable_dt(D, dx=1.0, safety=0.4):
    max_D = max(float(D['Dxx'].max()),
                float(D['Dyy'].max()),
                float(D['Dzz'].max()))
    if max_D < 1e-10:
        return 0.1
    return safety * (dx ** 2) / (2.0 * max_D * 3.0)

def run_fisher_kpp(u0, D, rho, brain_mask,
                   T_days=90.0, dt=None, dx=1.0,
                   snapshot_days=None, verbose=True):
    global _GPU_MESSAGE_PRINTED
    if _GPU_AVAILABLE and not _GPU_MESSAGE_PRINTED and verbose:
        print("  >>> GPU (CuPy) enabled – running on GPU <<<")
        _GPU_MESSAGE_PRINTED = True

    if snapshot_days is None:
        snapshot_days = [0.0, 30.0, 60.0, T_days]

    u0_gpu = _to_gpu(u0).astype(np.float64)
    D_gpu = {k: _to_gpu(v).astype(np.float64) for k, v in D.items()}
    brain_gpu = _to_gpu(brain_mask).astype(np.float64)

    xp = cp.get_array_module(u0_gpu) if _GPU_AVAILABLE else np

    if dt is None:
        dt = stable_dt(D, dx)   # D here is still CPU for max() calc; fine
        if verbose:
            print(f"  Auto dt = {dt:.5f} days")

    n_steps = int(np.ceil(T_days / dt))
    dt_actual = T_days / n_steps
    report_every = max(1, n_steps // 10)

    u = xp.clip(u0_gpu.copy(), 0.0, 1.0) * brain_gpu
    snapshots = []
    snapped_times = set()

    if 0.0 in snapshot_days:
        snapshots.append((0.0, _to_cpu(u.copy())))
        snapped_times.add(0.0)

    for step in range(1, n_steps + 1):
        t = step * dt_actual
        u = u + dt_actual * (_div_D_grad_u(u, D_gpu, dx) + rho * u * (1.0 - u))
        u = xp.clip(u, 0.0, 1.0) * brain_gpu

        if not xp.isfinite(u).all():
            print(f"  NaN at step {step}")
            break

        for snap_t in snapshot_days:
            if snap_t not in snapped_times and t >= snap_t:
                snapshots.append((snap_t, _to_cpu(u.copy())))
                snapped_times.add(snap_t)

        if verbose and step % report_every == 0:
            max_u = float(u.max())
            dead = int((u > 0.5).sum())
            print(f"  t={t:.1f}/{T_days} d | max(u)={max_u:.3f} | pred_vox={dead}")

    if T_days not in snapped_times:
        snapshots.append((T_days, _to_cpu(u.copy())))

    return _to_cpu(u).astype(np.float32), snapshots

def binarize(u_pred, threshold=0.5):
    return (u_pred >= threshold).astype(np.uint8)
