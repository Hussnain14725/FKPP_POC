"""
Full PoC run on all training patients.
Run this only after test_single_patient.py passes cleanly.
"""

import os, sys, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader      import load_isles2017_patient, get_all_training_dirs
from src.baseline         import get_acute_core_mask, get_brain_mask
from src.diffusion_tensor import (compute_structure_tensor,
                                   compute_diffusion_tensor,
                                   compute_isotropic_tensor)
from src.solver           import run_fisher_kpp, binarize
from src.evaluation       import evaluate

# CONFIG — update path
TRAINING_DIR   = r'C:\Users\Hussnain\Projects\pinns\datasets\isles-2017\archive\ISLES2017_Training'
RESULTS_DIR    = 'results'
FIGURES_DIR    = os.path.join(RESULTS_DIR, 'figures')
TABLES_DIR     = os.path.join(RESULTS_DIR, 'tables')
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(TABLES_DIR,  exist_ok=True)

# Hyperparameters — set these after single-patient tuning
ADC_THRESHOLD  = 0.38
RHO            = 0.1
D_ISO_VAL      = 0.5
D_PARALLEL     = 1.0
D_PERP         = 0.1
T_DAYS         = 90.0
PRED_THRESHOLD = 0.5

patient_dirs = get_all_training_dirs(TRAINING_DIR)
all_rows     = []

for patient_dir in tqdm(patient_dirs, desc="Patients"):
    pid = os.path.basename(patient_dir)
    t0  = time.time()

    try:
        p     = load_isles2017_patient(patient_dir)
        adc   = p['adc']
        gt    = p['gt_mask']
        zooms = p['zooms']
        dx    = float(zooms[0])

        brain = get_brain_mask(adc)
        u0    = get_acute_core_mask(adc, ADC_THRESHOLD)

        # Baseline
        m_base = evaluate(u0.astype(np.uint8), gt.astype(np.uint8), zooms)

        # Isotropic
        D_iso    = compute_isotropic_tensor(adc.shape, D_ISO_VAL)
        u_iso, _ = run_fisher_kpp(u0, D_iso, RHO, brain,
                                   T_days=T_DAYS, dx=dx, verbose=False)
        m_iso    = evaluate(binarize(u_iso, PRED_THRESHOLD),
                             gt.astype(np.uint8), zooms)

        # Anisotropic
        J              = compute_structure_tensor(adc, sigma=1.0)
        D_aniso        = compute_diffusion_tensor(J, D_PARALLEL, D_PERP)
        u_aniso, _     = run_fisher_kpp(u0, D_aniso, RHO, brain,
                                         T_days=T_DAYS, dx=dx, verbose=False)
        m_aniso        = evaluate(binarize(u_aniso, PRED_THRESHOLD),
                                   gt.astype(np.uint8), zooms)

        elapsed = time.time() - t0
        row = {
            'patient_id':      pid,
            'baseline_dice':   m_base['dice'],
            'iso_dice':        m_iso['dice'],
            'aniso_dice':      m_aniso['dice'],
            'baseline_volerr': m_base['vol_error_ml'],
            'iso_volerr':      m_iso['vol_error_ml'],
            'aniso_volerr':    m_aniso['vol_error_ml'],
            'gt_vol_ml':       m_base['gt_vol_ml'],
            'baseline_hd95':   m_base['hausdorff95_mm'],
            'iso_hd95':        m_iso['hausdorff95_mm'],
            'aniso_hd95':      m_aniso['hausdorff95_mm'],
            'time_sec':        elapsed,
        }
        all_rows.append(row)
        print(f"  {pid} | Base={m_base['dice']:.3f} "
              f"Iso={m_iso['dice']:.3f} "
              f"Aniso={m_aniso['dice']:.3f} | {elapsed:.0f}s")

    except Exception as e:
        print(f"  ERROR {pid}: {e}")
        continue

# Save CSV
df       = pd.DataFrame(all_rows)
csv_path = os.path.join(TABLES_DIR, 'results_all_patients.csv')
df.to_csv(csv_path, index=False)
print(f"\nSaved: {csv_path}")

# Print summary table
print(f"\n{'='*60}")
print(f"SUMMARY — {len(df)} patients")
print(f"{'='*60}")
print(f"{'Metric':<28} {'Baseline':>10} {'Isotropic':>10} {'Anisotropic':>12}")
print(f"{'-'*60}")
for label, cols in [
    ('Dice (mean +/- std)',
     ['baseline_dice',   'iso_dice',   'aniso_dice']),
    ('Volume Error ml (mean)',
     ['baseline_volerr', 'iso_volerr', 'aniso_volerr']),
    ('HD95 mm (mean)',
     ['baseline_hd95',   'iso_hd95',   'aniso_hd95']),
]:
    vals = [f"{df[c].mean():.3f}+/-{df[c].std():.3f}"
            if 'Dice' in label else f"{df[c].mean():.1f}"
            for c in cols]
    print(f"  {label:<26} {vals[0]:>10} {vals[1]:>10} {vals[2]:>12}")

# Bar chart
methods = ['Baseline\n(Acute Core)', 'Isotropic\nFisher-KPP', 'Anisotropic\nFisher-KPP']
means   = [df['baseline_dice'].mean(), df['iso_dice'].mean(), df['aniso_dice'].mean()]
stds    = [df['baseline_dice'].std(),  df['iso_dice'].std(),  df['aniso_dice'].std()]

fig, ax = plt.subplots(figsize=(8, 5))
bars    = ax.bar(methods, means, yerr=stds, capsize=6,
                  color=['#2196F3', '#FF9800', '#4CAF50'],
                  alpha=0.85, edgecolor='black', linewidth=0.8)
for bar, m in zip(bars, means):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f'{m:.3f}', ha='center', va='bottom',
            fontsize=10, fontweight='bold')
ax.set_ylabel('Dice Similarity Coefficient', fontsize=12)
ax.set_title(f'Fisher-KPP PoC — ISLES 2017 Training Set (n={len(df)})', fontsize=12)
ax.set_ylim(0, min(1.0, max(means) + max(stds) + 0.15))
ax.axhline(means[0], color='gray', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, 'results_comparison.png'),
            dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved bar chart.")
