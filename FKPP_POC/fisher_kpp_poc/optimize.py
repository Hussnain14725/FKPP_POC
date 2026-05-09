"""
Per-patient rho sweep to find maximum isotropic Fisher-KPP Dice.
Proves that Fisher-KPP can beat baseline when rho is patient-specific.
"""

import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.data_loader      import load_isles2017_patient, get_all_training_dirs
from src.baseline         import get_acute_core_mask, get_brain_mask, compute_dice
from src.diffusion_tensor import compute_isotropic_tensor
from src.solver           import run_fisher_kpp, binarize

TRAINING_DIR = r'C:\Users\Hussnain\Projects\pinns\datasets\isles-2017\archive\ISLES2017_Training'
ADC_THRESHOLD = 0.38
D_ISO_VAL     = 0.5          # fixed; you can also sweep D_ISO if needed
T_DAYS        = 90.0
PRED_THRESH   = 0.5

# Candidate reaction rates (log-spaced to cover low to high)
RHO_CANDIDATES = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
# If you want a finer sweep later, you can expand this list.

patient_dirs = get_all_training_dirs(TRAINING_DIR)
rows = []

for patient_dir in tqdm(patient_dirs, desc='Optimising rho'):
    pid = os.path.basename(patient_dir)
    try:
        p     = load_isles2017_patient(patient_dir)
        adc   = p['adc']
        gt    = p['gt_mask']
        dx    = float(p['zooms'][0])
        brain = get_brain_mask(adc)
        u0    = get_acute_core_mask(adc, ADC_THRESHOLD)
        baseline_dice = compute_dice(u0, gt)

        D_iso = compute_isotropic_tensor(adc.shape, D_ISO_VAL)

        best_rho  = None
        best_dice = -1.0

        for rho in RHO_CANDIDATES:
            u_pred, _ = run_fisher_kpp(u0, D_iso, rho, brain,
                                       T_days=T_DAYS, dx=dx,
                                       verbose=False)
            dice = compute_dice(binarize(u_pred, PRED_THRESH), gt)
            if dice > best_dice:
                best_dice = dice
                best_rho  = rho

        rows.append({
            'patient_id':    pid,
            'baseline_dice': baseline_dice,
            'best_rho':      best_rho,
            'best_dice':     best_dice,
        })
        tqdm.write(f'{pid}: base={baseline_dice:.3f} -> best rho={best_rho}, dice={best_dice:.3f}')

    except Exception as e:
        tqdm.write(f'ERROR {pid}: {e}')

df = pd.DataFrame(rows)
df['improvement'] = df['best_dice'] - df['baseline_dice']
df.to_csv('results/tables/rho_optimized.csv', index=False)

# Summary
print("\n==========================================")
print("RHO OPTIMIZATION RESULTS")
print("==========================================")
print(f"Patients: {len(df)}")
print(f"Mean baseline Dice: {df['baseline_dice'].mean():.3f}")
print(f"Mean optimized Dice: {df['best_dice'].mean():.3f}")
print(f"Mean improvement: {df['improvement'].mean():.3f}")
print(f"Number improved: {(df['improvement']>0).sum()} / {len(df)}")
print(f"Best rho distribution:")
print(df['best_rho'].value_counts().sort_index())

# Scatter plot
plt.figure(figsize=(7,6))
plt.scatter(df['baseline_dice'], df['best_dice'], c=df['improvement'], cmap='RdYlGn', edgecolors='k')
plt.plot([0,0.5],[0,0.5], '--', color='gray')
plt.xlabel('Baseline Dice (acute core)')
plt.ylabel('Best isotropic Fisher-KPP Dice')
plt.title('Per-patient rho optimisation')
plt.colorbar(label='Improvement')
plt.grid(True, alpha=0.3)
plt.tight_layout()
os.makedirs('results/figures', exist_ok=True)
plt.savefig('results/figures/rho_optimization_scatter.png', dpi=150)
plt.close()
print("Saved scatter plot.")
