import os, sys, glob
import numpy as np
import pandas as pd
from tqdm import tqdm
import nibabel as nib
from scipy.ndimage import zoom

# Attempt GPU import
try:
    import cupy as cp
    GPU_AVAILABLE = True
    print("GPU (CuPy) available — using GPU acceleration.")
except ImportError:
    GPU_AVAILABLE = False
    print("CuPy not found — falling back to CPU.")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.data_loader_isles2024 import load_isles2024_patient, get_all_isles2024_dirs
from src.baseline import get_brain_mask, compute_dice

# ========== CONFIGURATION ==========
TRAINING_DIR = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train\derivatives'
TMAX_THRESHOLD = 3.0
CBF_CRIT = 0.30
T_DAYS = 90.0
DT = 0.5                        # Euler time step (days)
DOWNSAMPLE = 4                  # spatial downsample factor

# Parameter sweep
ALPHA_CANDIDATES = [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]
DELTA_CANDIDATES = [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]
BETA  = 1.0
GAMMA = 1.0
DEATH_THRESH = 1.0              # D > DEATH_THRESH -> lesion
# ===================================

def load_perf_resampled(case_dir, map_name, target_shape, target_zooms):
    path = glob.glob(os.path.join(case_dir, 'ses-01', 'perfusion-maps', f'*_{map_name}.nii.gz'))
    if not path:
        path = glob.glob(os.path.join(case_dir, 'ses-01', f'*_{map_name}.nii.gz'))
    src = nib.load(path[0])
    data = src.get_fdata(dtype=np.float32)
    src_zooms = src.header.get_zooms()[:3]
    factors = tuple(s/t for s,t in zip(src_zooms, target_zooms))
    resampled = zoom(data, factors, order=1)
    return resampled[:target_shape[0], :target_shape[1], :target_shape[2]]

def integrate_bistable_euler_gpu(I_vals_np, alpha, delta, T_days, dt):
    """
    Integrate the bistable ODE for all voxels in parallel using Euler on GPU (or CPU fallback).
    I_vals_np : (N,) numpy array, ischemic insult per voxel.
    Returns D_final (numpy array).
    """
    if GPU_AVAILABLE:
        xp = cp
        I = xp.asarray(I_vals_np)
    else:
        xp = np
        I = I_vals_np

    n_steps = int(np.ceil(T_days / dt))
    dt = T_days / n_steps
    D = xp.zeros_like(I)
    S = xp.ones_like(I)

    for _ in range(n_steps):
        dDdt = alpha * I - BETA * S * D
        dSdt = GAMMA * D - delta * S
        D += dt * dDdt
        S += dt * dSdt
        # Clamp negatives
        D = xp.clip(D, 0.0, None)
        S = xp.clip(S, 0.0, None)

    if GPU_AVAILABLE:
        return D.get()   # back to CPU
    else:
        return D

def main():
    all_dirs = get_all_isles2024_dirs(TRAINING_DIR)
    rows = []

    for case_dir in tqdm(all_dirs, desc='Bistable ODE (GPU)'):
        pid = os.path.basename(case_dir)
        try:
            p = load_isles2024_patient(case_dir, downsample=DOWNSAMPLE)
            adc = p['adc']
            gt = p['gt_mask'] > 0
            brain = get_brain_mask(adc).astype(bool)
            zooms = p['zooms']

            tmax = load_perf_resampled(case_dir, 'tmax', adc.shape, zooms)
            rcbf = load_perf_resampled(case_dir, 'cbf', adc.shape, zooms)

            # Perfusion deficit mask
            mask = (tmax > TMAX_THRESHOLD) & brain
            u0 = mask.astype(np.float32)
            baseline_dice = compute_dice(u0.astype(bool), gt)

            # Compute insult I(x) inside mask
            midline = adc.shape[0] // 2
            contra = brain & (np.arange(adc.shape[0])[:, None, None] < midline)
            cbf_ref = np.median(rcbf[contra]) if contra.sum() > 100 else np.median(rcbf[brain])
            cbf_rel = rcbf / (cbf_ref + 1e-6)
            I_map = np.maximum(0, 1.0 - cbf_rel / CBF_CRIT)
            I_vals = I_map[mask]                    # 1D numpy array

            best_dice = -1.0
            best_params = (None, None)

            for alpha in ALPHA_CANDIDATES:
                for delta in DELTA_CANDIDATES:
                    D_final = integrate_bistable_euler_gpu(I_vals, alpha, delta, T_DAYS, DT)

                    # Build 3D prediction
                    pred = np.zeros_like(adc, dtype=bool)
                    dead = D_final > DEATH_THRESH
                    # Map flat indices back to 3D
                    mask_indices = np.argwhere(mask)
                    pred[mask_indices[dead, 0],
                         mask_indices[dead, 1],
                         mask_indices[dead, 2]] = True

                    dice = compute_dice(pred, gt)
                    if dice > best_dice:
                        best_dice = dice
                        best_params = (alpha, delta)

            rows.append({
                'patient_id': pid,
                'baseline_dice': baseline_dice,
                'best_alpha': best_params[0],
                'best_delta': best_params[1],
                'best_dice': best_dice,
            })
            tqdm.write(f'{pid}: base={baseline_dice:.3f} -> best α={best_params[0]}, δ={best_params[1]}, dice={best_dice:.3f}')

        except Exception as e:
            tqdm.write(f'ERROR {pid}: {e}')

    df = pd.DataFrame(rows)
    df['improvement'] = df['best_dice'] - df['baseline_dice']
    os.makedirs('results/tables', exist_ok=True)
    df.to_csv('results/tables/bistable_ode_gpu_2024.csv', index=False)

    print("\n==========================================")
    print("BISTABLE ODE (GPU) RESULTS")
    print("==========================================")
    print(f"Patients: {len(df)}")
    print(f"Mean baseline Dice (Tmax seed): {df['baseline_dice'].mean():.3f}")
    print(f"Mean optimized Dice:            {df['best_dice'].mean():.3f}")
    print(f"Mean improvement:               {df['improvement'].mean():.3f}")
    print(f"Number improved:                {(df['improvement']>0).sum()} / {len(df)}")
    if len(df) > 0:
        print("Alpha distribution:", df['best_alpha'].value_counts().sort_index().to_dict())
        print("Delta distribution:", df['best_delta'].value_counts().sort_index().to_dict())

if __name__ == '__main__':
    main()
