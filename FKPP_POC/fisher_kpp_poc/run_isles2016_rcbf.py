"""
Full Fisher-KPP run on ISLES 2016 training set using rCBF<0.30 seed.
Falls back to ADC core if rCBF mask is empty.
"""

import os, sys, time, glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
import nibabel as nib
from scipy.ndimage import zoom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader_isles2016 import load_isles2016_patient, get_all_isles2016_dirs
from src.baseline import get_acute_core_mask, get_brain_mask, compute_dice
from src.diffusion_tensor import compute_isotropic_tensor
from src.solver import run_fisher_kpp, binarize

# CONFIG
BASE_DIR   = r'C:\Users\Hussnain\Projects\New folder\FKPP_POC\fisher_kpp_poc\data\ISLES2016_Training_CoRegistered\TrainingV3_CoRegistered'
RESULTS_TABLE = 'results/tables/fisher_kpp_isles2016_rcbf.csv'
FIGURES_DIR   = 'results/figures'
os.makedirs(os.path.dirname(RESULTS_TABLE), exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

RHO_CANDIDATES = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
D_ISO          = 0.5
T_DAYS         = 90.0
PRED_THRESHOLD = 0.5
RCBF_THRESH    = 0.30

def load_perf_resampled_isles2016(patient_dir, map_name, target_shape, target_zooms):
    """
    Find the appropriate perfusion file (MR_rCBF or MR_Tmax) inside the patient folder,
    load it, and resample to the ADC grid.
    """
    # The ISLES 2016 loader finds files in subfolders; we adapt it here.
    from src.data_loader_isles2016 import _find_nii
    path = _find_nii(patient_dir, f'MR_{map_name}')
    if path is None:
        raise FileNotFoundError(f"MR_{map_name} not found in {patient_dir}")
    src_img = nib.load(path)
    src_data = src_img.get_fdata(dtype=np.float32)
    src_zooms = src_img.header.get_zooms()[:3]
    factors = tuple(s / t for s, t in zip(src_zooms, target_zooms))
    resampled = zoom(src_data, factors, order=1)
    return resampled[:target_shape[0], :target_shape[1], :target_shape[2]]

patient_dirs = get_all_isles2016_dirs(BASE_DIR)
rows = []

for patient_dir in tqdm(patient_dirs, desc='ISLES 2016 rCBF'):
    pid = os.path.basename(patient_dir)
    t0 = time.time()
    try:
        # Load ADC and GT
        p = load_isles2016_patient(patient_dir, load_perfusion=False)
        adc = p['adc']
        gt = (p['gt_mask'] > 0).astype(np.uint8)
        brain = get_brain_mask(adc).astype(bool)
        zooms = p['zooms']
        dx = float(zooms[0])

        # ---- 1) Try rCBF seed ----
        u0_rcbf = None
        try:
            tmax = load_perf_resampled_isles2016(patient_dir, 'Tmax', adc.shape, zooms)
            cbf  = load_perf_resampled_isles2016(patient_dir, 'rCBF', adc.shape, zooms)
            # Normalise by healthy tissue
            healthy = (tmax < 6.0) & brain
            if healthy.sum() > 100:
                cbf_ref = cbf[healthy].mean()
            else:
                cbf_ref = np.median(cbf[brain])
            rCBF = cbf / (cbf_ref + 1e-8)
            seed_rcbf = ((rCBF < RCBF_THRESH) & brain).astype(np.float32)
            if seed_rcbf.sum() >= 50:      # non‑empty seed
                u0_rcbf = seed_rcbf
                seed_name = f'rCBF<{RCBF_THRESH}'
        except Exception as e:
            # If perfusion loading fails, just fall back to ADC
            pass

        # ---- 2) Fallback to ADC core if rCBF seed is empty ----
        if u0_rcbf is None:
            # Use ADC auto-threshold as before
            u0_adc = None
            used_thr = 0.38
            for thr in [0.38, 0.45, 0.50, 0.55, 0.62]:
                core = get_acute_core_mask(adc, thr).astype(bool)
                if 50 <= core.sum() <= 0.20 * brain.sum():
                    u0_adc = core.astype(np.float32)
                    used_thr = thr
                    break
            if u0_adc is None or u0_adc.sum() == 0:
                u0_adc = get_acute_core_mask(adc, 0.62).astype(np.float32)
                used_thr = 0.62
            u0 = u0_adc
            seed_name = f'ADC<{used_thr}'
        else:
            u0 = u0_rcbf
            seed_name = f'rCBF<{RCBF_THRESH}'

        baseline_dice = compute_dice(u0.astype(bool), gt.astype(bool))

        D_iso = compute_isotropic_tensor(adc.shape, D_ISO)

        best_rho = RHO_CANDIDATES[0]
        best_dice = -1.0
        for rho in RHO_CANDIDATES:
            u_pred, _ = run_fisher_kpp(
                u0, D_iso, rho, brain,
                T_days=T_DAYS, dx=dx,
                snapshot_days=[T_DAYS], verbose=False
            )
            pred  = binarize(u_pred, PRED_THRESHOLD)
            dice  = compute_dice(pred.astype(bool), gt.astype(bool))
            if dice > best_dice:
                best_dice = dice
                best_rho = rho

        elapsed = time.time() - t0
        rows.append({
            'patient_id':    pid,
            'seed_type':     seed_name,
            'baseline_dice': baseline_dice,
            'best_rho':      best_rho,
            'best_dice':     best_dice,
            'improvement':   best_dice - baseline_dice,
            'time_sec':      elapsed,
        })
        tqdm.write(f"{pid} | {seed_name} | base={baseline_dice:.3f} -> best={best_dice:.3f} (ρ={best_rho}) | {elapsed:.0f}s")

    except Exception as e:
        tqdm.write(f"ERROR {pid}: {e}")

df = pd.DataFrame(rows)
df.to_csv(RESULTS_TABLE, index=False)

print(f"\n{'='*55}")
print(f"ISLES 2016 with rCBF seed (n={len(df)})")
print(f"{'='*55}")
print(f"Mean baseline Dice : {df['baseline_dice'].mean():.3f} +/- {df['baseline_dice'].std():.3f}")
print(f"Mean best Dice     : {df['best_dice'].mean():.3f} +/- {df['best_dice'].std():.3f}")
print(f"Mean improvement   : {df['improvement'].mean():.3f}")
print(f"Patients improved  : {(df['improvement']>0).sum()} / {len(df)}")
print(f"Saved: {RESULTS_TABLE}")
