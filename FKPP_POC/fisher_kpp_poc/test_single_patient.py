"""
Run this on ONE patient before scaling to all patients.
Edit PATIENT_DIR to any training case.
Check results carefully before running run_poc.py.
"""

import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader      import load_isles2017_patient
from src.baseline         import (get_acute_core_mask, get_brain_mask,
                                   compute_dice, compute_volume_ml)
from src.diffusion_tensor import (compute_structure_tensor,
                                   compute_diffusion_tensor,
                                   compute_isotropic_tensor,
                                   visualize_anisotropy)
from src.solver           import run_fisher_kpp, binarize

# CONFIG — edit these
PATIENT_DIR   = r'C:\Users\Hussnain\Projects\pinns\datasets\isles-2017\archive\ISLES2017_Training\training_1'
OUT_DIR       = 'results/figures'
ADC_THRESHOLD = 0.38
RHO           = 0.1
D_ISO_VAL     = 0.5
D_PARALLEL    = 1.0
D_PERP        = 0.1
T_DAYS        = 90.0

os.makedirs(OUT_DIR, exist_ok=True)

# Load
print(f"Loading: {PATIENT_DIR}")
p    = load_isles2017_patient(PATIENT_DIR)
adc  = p['adc']
gt   = p['gt_mask']
dx   = float(p['zooms'][0])

print(f"ADC shape : {adc.shape}")
print(f"Voxel size: {p['zooms']}")
print(f"ADC range : {adc[adc>0].min():.3f} to {adc[adc>0].max():.3f}")
print(f"GT volume : {compute_volume_ml(gt, p['zooms']):.1f} ml")

# Masks
brain = get_brain_mask(adc)
u0    = get_acute_core_mask(adc, ADC_THRESHOLD)
print(f"\nBaseline Dice (acute core vs GT): {compute_dice(u0, gt):.3f}")

# Isotropic
print("\nRunning isotropic Fisher-KPP...")
D_iso        = compute_isotropic_tensor(adc.shape, D_ISO_VAL)
u_iso, s_iso = run_fisher_kpp(u0, D_iso, RHO, brain,
                               T_days=T_DAYS, dx=dx, verbose=True)
dice_iso = compute_dice(binarize(u_iso), gt)
print(f"Isotropic Dice: {dice_iso:.3f}")

# Anisotropic
print("\nComputing anisotropic D tensor (a few minutes)...")
J             = compute_structure_tensor(adc, sigma=1.0)
D_aniso       = compute_diffusion_tensor(J, D_PARALLEL, D_PERP)
visualize_anisotropy(D_aniso, adc,
    output_path=os.path.join(OUT_DIR, f"anisotropy_{p['patient_id']}.png"))

print("\nRunning anisotropic Fisher-KPP...")
u_aniso, s_aniso = run_fisher_kpp(u0, D_aniso, RHO, brain,
                                   T_days=T_DAYS, dx=dx, verbose=True)
dice_aniso = compute_dice(binarize(u_aniso), gt)
print(f"Anisotropic Dice: {dice_aniso:.3f}")

# Summary
baseline_dice = compute_dice(u0, gt)
print(f"\n{'='*50}")
print(f"SINGLE PATIENT RESULTS — {p['patient_id']}")
print(f"{'='*50}")
print(f"Baseline  : {baseline_dice:.3f}")
print(f"Isotropic : {dice_iso:.3f}")
print(f"Anisotropic: {dice_aniso:.3f}")

if dice_iso <= baseline_dice and dice_aniso <= baseline_dice:
    print("\nWARNING: Both methods worse than baseline.")
    print("Try reducing rho (0.05) or d_iso (0.2) before scaling up.")
elif dice_aniso >= dice_iso >= baseline_dice:
    print("\nOK: Aniso >= Iso >= Baseline. Proceed to full run.")
else:
    print("\nMixed results. Tune rho before scaling up.")

# Evolution plot
slice_idx  = int(np.argmax(gt.sum(axis=(0, 1))))
snap_times = [0.0, 30.0, 60.0, 90.0]
snaps_iso_d   = {t: u for t, u in s_iso}
snaps_aniso_d = {t: u for t, u in s_aniso}

fig, axes = plt.subplots(2, 5, figsize=(18, 7))

for col, t in enumerate(snap_times):
    for row_i, (snap_d, label) in enumerate([
        (snaps_iso_d,   'Iso'),
        (snaps_aniso_d, 'Aniso'),
    ]):
        snap = snap_d.get(t, np.zeros_like(adc))
        axes[row_i, col].imshow(adc[:,:,slice_idx].T, cmap='gray', origin='lower')
        axes[row_i, col].imshow(snap[:,:,slice_idx].T, cmap='hot',
                                 alpha=0.5, origin='lower', vmin=0, vmax=1)
        axes[row_i, col].set_title(f'{label} t={int(t)}d', fontsize=9)
        axes[row_i, col].axis('off')

# GT column
axes[0, 4].imshow(adc[:,:,slice_idx].T, cmap='gray', origin='lower')
axes[0, 4].imshow(gt[:,:,slice_idx].T,  cmap='Blues', alpha=0.5, origin='lower')
axes[0, 4].set_title('Ground Truth', fontsize=9)
axes[0, 4].axis('off')
axes[1, 4].axis('off')

plt.suptitle(
    f"{p['patient_id']} | rho={RHO} D_iso={D_ISO_VAL}\n"
    f"Base={baseline_dice:.3f}  Iso={dice_iso:.3f}  Aniso={dice_aniso:.3f}",
    fontsize=11
)
plt.tight_layout()
out = os.path.join(OUT_DIR, f"evolution_{p['patient_id']}.png")
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print(f"\nSaved: {out}")
