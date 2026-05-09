"""
Full Fisher-KPP run on ISLES 2024 training set.
If ADC core is empty, falls back to Tmax > 6 s seed.
"""

import os, sys, glob, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
import nibabel as nib
from scipy.ndimage import zoom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader_isles2024 import load_isles2024_patient, get_all_isles2024_dirs
from src.baseline               import get_acute_core_mask, get_brain_mask, compute_dice
from src.diffusion_tensor       import compute_isotropic_tensor
from src.solver                 import run_fisher_kpp, binarize

# CONFIG
BASE_DIR       = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train\derivatives'
RESULTS_TABLE  = 'results/tables/fisher_kpp_isles2024.csv'
FIGURES_DIR    = 'results/figures'
os.makedirs(os.path.dirname(RESULTS_TABLE), exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

RHO_CANDIDATES = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
D_ISO          = 0.5
T_DAYS         = 90.0
ADC_THRESHOLD  = 0.38
PRED_THRESHOLD = 0.5
DOWNSAMPLE     = 4            # for speed; set to 1 for full resolution

def load_perf_resampled(case_dir, map_name, target_shape, target_zooms):
    """Load perfusion map from ses‑01 and resample to ADC grid."""
    path = glob.glob(os.path.join(case_dir, 'ses-01', 'perfusion-maps', f'*_{map_name}.nii.gz'))
    if not path:
        path = glob.glob(os.path.join(case_dir, 'ses-01', f'*_{map_name}.nii.gz'))
    if not path:
        raise FileNotFoundError(f"No {map_name} file found in {case_dir}/ses-01/")
    src_img = nib.load(path[0])
    src_data = src_img.get_fdata(dtype=np.float32)
    src_zooms = src_img.header.get_zooms()[:3]
    factors = tuple(s/t for s,t in zip(src_zooms, target_zooms))
    resampled = zoom(src_data, factors, order=1)
    return resampled[:target_shape[0], :target_shape[1], :target_shape[2]]

patient_dirs = get_all_isles2024_dirs(BASE_DIR)
rows = []

for case_dir in tqdm(patient_dirs, desc='ISLES 2024'):
    pid = os.path.basename(case_dir)
    t0  = time.time()

    try:
        # Load downsampled ADC and GT
        p = load_isles2024_patient(case_dir, downsample=DOWNSAMPLE)
        adc = p['adc']
        gt = (p['gt_mask'] > 0).astype(np.uint8)
        zooms = p['zooms']
        dx = float(zooms[0])
        brain = get_brain_mask(adc).astype(bool)
        brain_vox = brain.sum()

        # ADC core
        u0_adc = None
        used_thr = ADC_THRESHOLD
        for thr in [0.38, 0.45, 0.50, 0.55, 0.62]:
            core = get_acute_core_mask(adc, thr).astype(bool)
            if 50 <= core.sum() <= 0.20 * brain_vox:
                u0_adc = core.astype(np.float32)
                used_thr = thr
                break
        if u0_adc is None or u0_adc.sum() == 0:
            # Fallback: load Tmax and use Tmax > 6 s as seed
            tmax = load_perf_resampled(case_dir, 'tmax', adc.shape, zooms)
            u0 = ((tmax > 6) & brain).astype(np.float32)
            used_thr = 'Tmax>6'
            if u0.sum() == 0:
                # Last resort: Tmax > 3
                u0 = ((tmax > 3) & brain).astype(np.float32)
                used_thr = 'Tmax>3'
        else:
            u0 = u0_adc

        baseline_dice = compute_dice(u0.astype(bool), gt.astype(bool))

        D_iso = compute_isotropic_tensor(adc.shape, D_ISO)

        best_rho  = RHO_CANDIDATES[0]
        best_dice = -1.0
        best_u    = None

        for rho in RHO_CANDIDATES:
            u_pred, _ = run_fisher_kpp(
                u0, D_iso, rho, brain,
                T_days=T_DAYS, dx=dx,
                snapshot_days=[T_DAYS],
                verbose=False
            )
            pred  = binarize(u_pred, PRED_THRESHOLD)
            dice  = compute_dice(pred.astype(bool), gt.astype(bool))
            if dice > best_dice:
                best_dice = dice
                best_rho  = rho
                best_u    = u_pred.copy()

        elapsed = time.time() - t0
        rows.append({
            'patient_id':      pid,
            'seed_type':       used_thr if isinstance(used_thr, str) else f'ADC<{used_thr}',
            'baseline_dice':   baseline_dice,
            'best_rho':        best_rho,
            'best_dice':       best_dice,
            'improvement':     best_dice - baseline_dice,
            'time_sec':        elapsed,
        })

        tqdm.write(f"{pid} | seed={used_thr} | "
                   f"base={baseline_dice:.3f} -> "
                   f"best={best_dice:.3f} (rho={best_rho}) | "
                   f"{elapsed:.0f}s")

    except Exception as e:
        tqdm.write(f"ERROR {pid}: {e}")
        continue

# Save
df = pd.DataFrame(rows)
df.to_csv(RESULTS_TABLE, index=False)

print(f"\n{'='*55}")
print(f"ISLES 2024 Fisher-KPP Results (n={len(df)})")
print(f"{'='*55}")
print(f"Mean baseline Dice : {df['baseline_dice'].mean():.3f} +/- {df['baseline_dice'].std():.3f}")
print(f"Mean best Dice     : {df['best_dice'].mean():.3f} +/- {df['best_dice'].std():.3f}")
print(f"Mean improvement   : {df['improvement'].mean():.3f}")
print(f"Patients improved  : {(df['improvement']>0).sum()} / {len(df)}")
print(f"Saved: {RESULTS_TABLE}")

# Bar chart
fig, ax = plt.subplots(figsize=(12, 5))
x = np.arange(len(df))
ax.bar(x - 0.2, df['baseline_dice'], 0.4, label='Baseline (seed)', color='#2196F3', edgecolor='k', linewidth=0.5)
ax.bar(x + 0.2, df['best_dice'], 0.4, label='Fisher-KPP (optimized rho)', color='#4CAF50', edgecolor='k', linewidth=0.5)
ax.set_xticks(x)
ax.set_xticklabels([r.replace('sub-stroke','') for r in df['patient_id']], fontsize=4, rotation=90)
ax.set_xlabel('Patient')
ax.set_ylabel('Dice')
ax.set_title(f'Fisher-KPP on ISLES 2024 (n={len(df)})')
ax.legend()
ax.set_ylim(0, 1.0)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'isles2024_results.png'), dpi=150)
plt.close()
print(f"Saved: {os.path.join(FIGURES_DIR, 'isles2024_results.png')}")
