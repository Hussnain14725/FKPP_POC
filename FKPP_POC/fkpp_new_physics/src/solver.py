import numpy as np

# Attempt GPU import (if CuPy is installed, it will be used)
try:
    import cupy as cp
    _GPU_AVAILABLE = True
except ImportError:
    _GPU_AVAILABLE = False

_GPU_MSG_PRINTED = False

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
    Fx = D['Dxx']*ux + D['Dxy']*uy + D['Dxz']*uz
    Fy = D['Dxy']*ux + D['Dyy']*uy + D['Dyz']*uz
    Fz = D['Dxz']*ux + D['Dyz']*uy + D['Dzz']*uz
    return (xp.gradient(Fx, dx, axis=0) +
            xp.gradient(Fy, dx, axis=1) +
            xp.gradient(Fz, dx, axis=2))

def stable_dt(D, dx=1.0, safety=0.4):
    max_D = max(float(D['Dxx'].max()), float(D['Dyy'].max()), float(D['Dzz'].max()))
    if max_D < 1e-10:
        return 0.1
    return safety * (dx**2) / (2.0 * max_D * 3.0)

def run_fisher_kpp(u0, D, rho, brain_mask, perf_mask=None,
                   T_days=90.0, dt=None, dx=1.0,
                   snapshot_days=None, verbose=True):
    """
    Standard Fisher-KPP with optional perfusion gating.
    If perf_mask is provided, the reaction term only acts where perf_mask==1.
    """
    global _GPU_MSG_PRINTED
    if _GPU_AVAILABLE and not _GPU_MSG_PRINTED and verbose:
        print("  >>> GPU (CuPy) enabled – running on GPU <<<")
        _GPU_MSG_PRINTED = True

    if snapshot_days is None:
        snapshot_days = [0.0, 30.0, 60.0, T_days]

    u0_gpu = _to_gpu(u0).astype(np.float64)
    D_gpu = {k: _to_gpu(v).astype(np.float64) for k, v in D.items()}
    brain_gpu = _to_gpu(brain_mask).astype(np.float64)
    if perf_mask is not None:
        perf_gpu = _to_gpu(perf_mask).astype(np.float64) * brain_gpu
    else:
        perf_gpu = brain_gpu

    xp = cp.get_array_module(u0_gpu) if _GPU_AVAILABLE else np

    if dt is None:
        dt = stable_dt(D, dx)
        if verbose:
            print(f"  Auto dt = {dt:.5f} days")

    n_steps   = int(np.ceil(T_days / dt))
    dt_actual = T_days / n_steps
    report_every = max(1, n_steps // 10)

    u = xp.clip(u0_gpu.copy(), 0.0, 1.0) * brain_gpu
    snaps = []
    snapped_times = set()

    if 0.0 in snapshot_days:
        snaps.append((0.0, _to_cpu(u.copy())))
        snapped_times.add(0.0)

    for step in range(1, n_steps + 1):
        t = step * dt_actual
        diff_term = _div_D_grad_u(u, D_gpu, dx)
        react_term = rho * u * (1.0 - u) * perf_gpu   # <-- perfusion gate
        u = u + dt_actual * (diff_term + react_term)
        u = xp.clip(u, 0.0, 1.0) * brain_gpu

        if not xp.isfinite(u).all():
            print(f"  NaN at step {step}")
            break

        for snap_t in snapshot_days:
            if snap_t not in snapped_times and t >= snap_t:
                snaps.append((snap_t, _to_cpu(u.copy())))
                snapped_times.add(snap_t)

        if verbose and step % report_every == 0:
            print(f"  t={t:.1f}/{T_days} d | max(u)={float(u.max()):.3f} | pred_vox={(u>0.5).sum()}")

    if T_days not in snapped_times:
        snaps.append((T_days, _to_cpu(u.copy())))

    return _to_cpu(u).astype(np.float32), snaps

def run_fisher_kpp_salvage(u0, D, rho, alpha_map, brain_mask, perf_mask,
                            T_recan_days, T_total_days=90.0,
                            dt=None, dx=1.0, snapshot_days=None, verbose=True):
    """
    Two-phase Fisher-KPP with salvage term after recanalization.

    Phase 1 (0 → T_recan_days):   du/dt = D∇²u + ρ·u·(1-u)·perf_mask
    Phase 2 (T_recan_days → T_total_days): du/dt = D∇²u + ρ·u·(1-u)·perf_mask - α(x)·u
    """
    global _GPU_MSG_PRINTED
    if _GPU_AVAILABLE and not _GPU_MSG_PRINTED and verbose:
        print("  >>> GPU (CuPy) enabled – running on GPU <<<")
        _GPU_MSG_PRINTED = True

    if snapshot_days is None:
        snapshot_days = [0.0, T_recan_days, T_total_days]

    u0_gpu = _to_gpu(u0).astype(np.float64)
    D_gpu = {k: _to_gpu(v).astype(np.float64) for k, v in D.items()}
    brain_gpu  = _to_gpu(brain_mask).astype(np.float64)
    perf_gpu   = _to_gpu(perf_mask).astype(np.float64) * brain_gpu
    alpha_gpu  = _to_gpu(alpha_map).astype(np.float64)

    xp = cp.get_array_module(u0_gpu) if _GPU_AVAILABLE else np

    if dt is None:
        dt = stable_dt(D, dx)
        if verbose:
            print(f"  Auto dt = {dt:.5f} days")

    n_steps   = int(np.ceil(T_total_days / dt))
    dt_actual = T_total_days / n_steps
    report_every = max(1, n_steps // 10)

    u = xp.clip(u0_gpu.copy(), 0.0, 1.0) * brain_gpu
    snaps = []
    snapped_times = set()

    if 0.0 in snapshot_days:
        snaps.append((0.0, _to_cpu(u.copy())))
        snapped_times.add(0.0)

    for step in range(1, n_steps + 1):
        t = step * dt_actual
        diff_term  = _div_D_grad_u(u, D_gpu, dx)
        grow_term  = rho * u * (1.0 - u) * perf_gpu

        if t <= T_recan_days:
            u = u + dt_actual * (diff_term + grow_term)
        else:
            salvage_term = alpha_gpu * u
            u = u + dt_actual * (diff_term + grow_term - salvage_term)

        u = xp.clip(u, 0.0, 1.0) * brain_gpu

        if not xp.isfinite(u).all():
            print(f"  NaN at step {step}")
            break

        for snap_t in snapshot_days:
            if snap_t not in snapped_times and t >= snap_t:
                snaps.append((snap_t, _to_cpu(u.copy())))
                snapped_times.add(snap_t)

        if verbose and step % report_every == 0:
            phase = 'growth' if t <= T_recan_days else 'salvage'
            print(f"  t={t:.3f}/{T_total_days} | {phase} | max(u)={float(u.max()):.3f} | dead={(u>0.5).sum()}")

    if T_total_days not in snapped_times:
        snaps.append((T_total_days, _to_cpu(u.copy())))

    return _to_cpu(u).astype(np.float32), snaps

def binarize(u_pred, threshold=0.5):
    return (u_pred >= threshold).astype(np.uint8)
