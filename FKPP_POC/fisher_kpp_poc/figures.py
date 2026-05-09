# generate_figures.py

import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader      import load_isles2017_patient
from src.baseline         import get_acute_core_mask, get_brain_mask
from src.diffusion_tensor import (compute_structure_tensor,
                                   compute_diffusion_tensor,
                                   compute_isotropic_tensor)
from src.solver           import run_fisher_kpp, binarize

TRAINING_DIR = r'C:\Users\Hussnain\Projects\pinns\datasets\isles-2017\archive\ISLES2017_Training'
TABLES_DIR   = 'results/tables'
FIGURES_DIR  = 'results/figures'

df        = pd.read_csv(os.path.join(TABLES_DIR, 'results_all_patients.csv'))
df_sorted = df.sort_values('aniso_dice')

worst_pid  = df_sorted.iloc[0]['patient_id']
median_pid = df_sorted.iloc[len(df_sorted) // 2]['patient_id']
best_pid   = df_sorted.iloc[-1]['patient_id']

print(f"Generating figures for: {best_pid} (best), "
      f"{median_pid} (median), {worst_pid} (worst)")

for pid in [best_pid, median_pid, worst_pid]:
    p         = load_isles2017_patient(os.path.join(TRAINING_DIR, pid))
    adc, gt   = p['adc'], p['gt_mask']
    dx        = float(p['zooms'][0])
    brain     = get_brain_mask(adc)
    u0        = get_acute_core_mask(adc, 0.38)

    D_iso     = compute_isotropic_tensor(adc.shape, 0.5)
    J         = compute_structure_tensor(adc, sigma=1.0)
    D_aniso   = compute_diffusion_tensor(J, 1.0, 0.1)

    _, s_iso   = run_fisher_kpp(u0, D_iso,   0.1, brain,
                                 T_days=90, dx=dx,
                                 snapshot_days=[0,30,60,90], verbose=False)
    _, s_aniso = run_fisher_kpp(u0, D_aniso, 0.1, brain,
                                 T_days=90, dx=dx,
                                 snapshot_days=[0,30,60,90], verbose=False)

    # Use slice with most GT lesion
    slice_idx  = int(np.argmax(gt.sum(axis=(0, 1))))
    si         = {t: u for t, u in s_iso}
    sa         = {t: u for t, u in s_aniso}
    row_data   = df[df['patient_id'] == pid].iloc[0]

    fig, axes  = plt.subplots(3, 5, figsize=(18, 10))

    for col, t in enumerate([0.0, 30.0, 60.0, 90.0]):
        for row_i, (snap_d, lbl) in enumerate([(si, 'Iso'), (sa, 'Aniso')]):
            snap = snap_d.get(t, np.zeros_like(adc))
            axes[row_i, col].imshow(adc[:,:,slice_idx].T, cmap='gray', origin='lower')
            axes[row_i, col].imshow(snap[:,:,slice_idx].T, cmap='hot',
                                     alpha=0.5, origin='lower', vmin=0, vmax=1)
            axes[row_i, col].set_title(f'{lbl} t={int(t)}d', fontsize=9)
            axes[row_i, col].axis('off')

    for col in range(4):
        axes[2, col].axis('off')
    axes[2, 4].imshow(adc[:,:,slice_idx].T, cmap='gray', origin='lower')
    axes[2, 4].imshow(gt[:,:,slice_idx].T,  cmap='Blues', alpha=0.5, origin='lower')
    axes[2, 4].set_title('Ground Truth', fontsize=9)
    axes[2, 4].axis('off')

    plt.suptitle(
        f"{pid} | Base={row_data['baseline_dice']:.3f}  "
        f"Iso={row_data['iso_dice']:.3f}  "
        f"Aniso={row_data['aniso_dice']:.3f}",
        fontsize=12
    )
    plt.tight_layout()
    out = os.path.join(FIGURES_DIR, f'evolution_{pid}.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out}")
