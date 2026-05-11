import os, sys, glob, traceback
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("1 – Importing modules...", flush=True)

from src.data_loader_isles2024 import load_isles2024_patient
print("2 – Loader OK", flush=True)

from src.baseline import get_brain_mask, compute_dice
print("3 – Baseline OK", flush=True)

from src.diffusion_tensor import compute_isotropic_tensor
print("4 – Diffusion OK", flush=True)

from src.solver import run_fisher_kpp_salvage, binarize
print("5 – Solver OK", flush=True)

# ---- Config ----
CASE_DIR    = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train\derivatives\sub-stroke0014'
T_RECAN     = 0.112          # days
DOWNSAMPLE  = 4
D_ISO       = 0.5
TMAX_THRESH = 6.0

RHO_VALS   = [0.05, 0.1, 0.2]      # few values for speed
ALPHA_VALS = [0.05, 0.1, 0.5]

def load_perf_map(case_dir, map_name, target_shape, target_zooms):
    paths = glob.glob(os.path.join(case_dir, 'ses-01', 'perfusion-maps', f'*_{map_name}.nii.gz'))
    if not paths:
        paths = glob.glob(os.path.join(case_dir, 'ses-01', f'*_{map_name}.nii.gz'))
    src = nib.load(paths[0])
    data = src.get_fdata(dtype=np.float32)
    factors = tuple(s / t for s, t in zip(src.header.get_zooms()[:3], target_zooms))
    r = zoom(data, factors, order=1)
    out = np.zeros(target_shape, dtype=np.float32)
    sl = tuple(slice(0, min(t, s)) for t, s in zip(target_shape, r.shape))
    out[sl] = r[sl]
    return out

try:
    print("6 – Loading patient...", flush=True)
    p = load_isles2024_patient(CASE_DIR, downsample=DOWNSAMPLE)
    adc = p['adc']
    gt  = (p['gt_mask'] > 0).astype(np.uint8)
    brain = get_brain_mask(adc).astype(bool)
    zooms = p['zooms']
    dx = float(zooms[0])
    print(f"   ADC shape: {adc.shape}, GT voxels: {gt.sum()}", flush=True)

    print("7 – Loading perfusion maps...", flush=True)
    tmax = load_perf_map(CASE_DIR, 'tmax', adc.shape, zooms)
    cbf  = load_perf_map(CASE_DIR, 'cbf',  adc.shape, zooms)
    print(f"   Tmax shape: {tmax.shape}, CBF shape: {cbf.shape}", flush=True)

    print("8 – Building perfusion mask and rCBF...", flush=True)
    perf_mask = ((tmax > TMAX_THRESH) & brain).astype(np.float32)
    healthy   = (tmax < TMAX_THRESH) & brain & (cbf > 0)
    cbf_ref   = cbf[healthy].mean() if healthy.sum() > 100 else np.median(cbf[brain & (cbf>0)])
    rCBF      = cbf / (cbf_ref + 1e-8)
    print(f"   Perf mask voxels: {perf_mask.sum()}, Healthy vox: {healthy.sum()}, CBF ref: {cbf_ref:.2f}", flush=True)

    print("9 – Creating seed...", flush=True)
    u0 = None
    for thr in [0.38, 0.45, 0.50, 0.55, 0.62]:
        core = (adc > 0) & (adc < thr)
        if 50 <= core.sum() <= 0.20 * brain.sum():
            u0 = core.astype(np.float32)
            break
    if u0 is None or u0.sum() == 0:
        u0 = ((tmax > TMAX_THRESH) & brain).astype(np.float32)
    print(f"   Seed voxels: {u0.sum()}, baseline Dice: {compute_dice(u0.astype(bool), gt):.3f}", flush=True)

    print("10 – Running salvage model...", flush=True)
    D_tensor = compute_isotropic_tensor(adc.shape, D_ISO)

    best_dice = -1.0
    for rho in RHO_VALS:
        for alpha_max in ALPHA_VALS:
            alpha_map = (alpha_max * np.clip(rCBF, 0, 1) * brain).astype(np.float32)
            u_pred, _ = run_fisher_kpp_salvage(
                u0, D_tensor, rho, alpha_map, brain, perf_mask,
                T_recan_days=T_RECAN, T_total_days=90.0,
                dx=dx, snapshot_days=[0., T_RECAN, 90.], verbose=False
            )
            dice = compute_dice(binarize(u_pred, 0.5).astype(bool), gt.astype(bool))
            if dice > best_dice:
                best_dice = dice
            print(f"   rho={rho}, alpha={alpha_max} -> Dice={dice:.3f}", flush=True)

    print(f"\nBest salvage Dice for sub-stroke0014: {best_dice:.3f}", flush=True)

except Exception:
    print("\nERROR:", traceback.format_exc())