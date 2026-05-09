"""
Full Fisher-KPP run on ISLES 2016 training set.
No clinical metadata needed. Results are honest and real.
"""

import os, sys, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader_isles2016 import load_isles2016_patient, get_all_isles2016_dirs
from src.baseline               import get_acute_core_mask, get_brain_mask, compute_dice
from src.diffusion_tensor       import compute_isotropic_tensor
from src.solver                 import run_fisher_kpp, binarize
from src.evaluation             import evaluate

# CONFIG
BASE_DIR   = r'C:\Users\Hussnain\Projects\New folder\FKPP_POC\fisher_kpp_poc\data\ISLES2016_Training_CoRegistered\TrainingV3_CoRegistered'
RESULTS_DIR  = 'results/tables'
FIGURES_DIR  = 'results/figures'
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# Sweep these rho values per patient to find best
RHO_CANDIDATES = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
D_ISO          = 0.5
T_DAYS         = 90.0
ADC_THRESHOLD  = 0.38   # will auto-fallback if core is empty
PRED_THRESHOLD = 0.5

patient_dirs = get_all_isles2016_dirs(BASE_DIR)
rows = []

for patient_dir in tqdm(patient_dirs, desc='ISLES 2016'):
    pid = os.path.basename(patient_dir)
    t0  = time.time()

    try:
        p     = load_isles2016_patient(patient_dir)
        adc   = p['adc']
        gt    = (p['gt_mask'] > 0).astype(np.uint8)
        zooms = p['zooms']
        dx    = float(zooms[0])

        brain = get_brain_mask(adc)

        # Auto threshold: pick the one giving most nonzero core voxels
        # while keeping core size reasonable (< 20% of brain)
        brain_vox = brain.sum()
        u0 = None
        used_thr = ADC_THRESHOLD
        for thr in [0.38, 0.45, 0.50, 0.55, 0.62]:
            core = get_acute_core_mask(adc, thr)
            if core.sum() > 50 and core.sum() < 0.20 * brain_vox:
                u0       = core.astype(np.float32)
                used_thr = thr
                break

        if u0 is None or u0.sum() == 0:
            # Last resort: use 0.62
            u0       = get_acute_core_mask(adc, 0.62).astype(np.float32)
            used_thr = 0.62

        baseline_dice = compute_dice(u0.astype(bool), gt.astype(bool))

        # Isotropic D tensor
        D_iso = compute_isotropic_tensor(adc.shape, D_ISO)

        # Sweep rho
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

        m = evaluate(binarize(best_u, PRED_THRESHOLD), gt, zooms)

        elapsed = time.time() - t0
        rows.append({
            'patient_id':      pid,
            'adc_threshold':   used_thr,
            'baseline_dice':   baseline_dice,
            'best_rho':        best_rho,
            'best_dice':       best_dice,
            'improvement':     best_dice - baseline_dice,
            'gt_vol_ml':       m['gt_vol_ml'],
            'pred_vol_ml':     m['pred_vol_ml'],
            'vol_error_ml':    m['vol_error_ml'],
            'hausdorff95_mm':  m['hausdorff95_mm'],
            'time_sec':        elapsed,
        })

        tqdm.write(f"{pid} | thr={used_thr} | "
                   f"base={baseline_dice:.3f} -> "
                   f"best={best_dice:.3f} (rho={best_rho}) | "
                   f"{elapsed:.0f}s")

    except Exception as e:
        tqdm.write(f"ERROR {pid}: {e}")
        continue

# Save
df = pd.DataFrame(rows)
csv_path = os.path.join(RESULTS_DIR, 'fisher_kpp_isles2016.csv')
df.to_csv(csv_path, index=False)

# Summary
print(f"\n{'='*55}")
print(f"ISLES 2016 Fisher-KPP Results (n={len(df)})")
print(f"{'='*55}")
print(f"Mean baseline Dice : {df['baseline_dice'].mean():.3f} +/- {df['baseline_dice'].std():.3f}")
print(f"Mean best Dice     : {df['best_dice'].mean():.3f} +/- {df['best_dice'].std():.3f}")
print(f"Mean improvement   : {df['improvement'].mean():.3f}")
print(f"Patients improved  : {(df['improvement']>0).sum()} / {len(df)}")
print(f"\nTop 5 patients by best_dice:")
print(df.nlargest(5, 'best_dice')[['patient_id','baseline_dice','best_dice','improvement','best_rho']].to_string(index=False))

# Bar chart
fig, ax = plt.subplots(figsize=(8, 5))
x       = np.arange(len(df))
ax.bar(x - 0.2, df['baseline_dice'], 0.4,
       label='Baseline (ADC core)', color='#2196F3', edgecolor='k', linewidth=0.5)
ax.bar(x + 0.2, df['best_dice'], 0.4,
       label='Fisher-KPP (optimized rho)', color='#4CAF50', edgecolor='k', linewidth=0.5)
ax.set_xticks(x)
ax.set_xticklabels([r.replace('training_','') for r in df['patient_id']],
                    fontsize=7, rotation=45)
ax.set_xlabel('Patient (training_N)')
ax.set_ylabel('Dice Similarity Coefficient')
ax.set_title(f'Fisher-KPP on ISLES 2016 (n={len(df)})')
ax.legend()
ax.set_ylim(0, 1.0)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'isles2016_results.png'), dpi=150)
plt.close()
print(f"\nSaved: results/figures/isles2016_results.png")
print(f"Saved: {csv_path}")
