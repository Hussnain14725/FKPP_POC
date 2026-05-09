import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.data_loader      import load_isles2017_patient
from src.baseline         import get_acute_core_mask, get_brain_mask, compute_dice
from src.diffusion_tensor import compute_isotropic_tensor
from src.solver           import run_fisher_kpp, binarize

TRAINING_DIR = r'C:\Users\Hussnain\Projects\pinns\datasets\isles-2017\archive\ISLES2017_Training'

# Top-3 improved patients and their optimal rho (from your rho sweep)
best_cases = [
    ('training_4',  0.05),
    ('training_18', 0.05),
    ('training_32', 0.05),
]

for pid, rho_best in best_cases:
    print(f"Processing {pid}...")
    p   = load_isles2017_patient(os.path.join(TRAINING_DIR, pid))
    adc = p['adc']
    gt  = p['gt_mask']
    dx  = float(p['zooms'][0])
    brain = get_brain_mask(adc)
    u0    = get_acute_core_mask(adc, 0.38)
    baseline_dice = compute_dice(u0, gt)

    D_iso = compute_isotropic_tensor(adc.shape, 0.5)
    u_pred, snaps = run_fisher_kpp(u0, D_iso, rho_best, brain,
                                   T_days=90, dx=dx,
                                   snapshot_days=[0,30,60,90], verbose=False)

    # Dice of final prediction
    final_pred = binarize(u_pred, 0.5)
    final_dice = compute_dice(final_pred, gt)

    # Find slice with most GT lesion for visualization
    slice_idx = int(np.argmax(gt.sum(axis=(0, 1))))
    snap_dict = {t: u for t, u in snaps}

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))

    for col, t in enumerate([0, 30, 60, 90]):
        # ADC background
        axes[col].imshow(adc[:, :, slice_idx].T, cmap='gray', origin='lower')

        # Get 3D prediction at time t, then extract the same slice
        u_3d = snap_dict.get(t, np.zeros_like(adc))
        u_2d = u_3d[:, :, slice_idx]   # shape (192,192)
        axes[col].imshow(u_2d.T, cmap='hot', alpha=0.5, origin='lower', vmin=0, vmax=1)
        axes[col].set_title(f't = {int(t)} days', fontsize=11)
        axes[col].axis('off')

    # Ground truth
    axes[4].imshow(adc[:, :, slice_idx].T, cmap='gray', origin='lower')
    axes[4].imshow(gt[:, :, slice_idx].T, cmap='Blues', alpha=0.5, origin='lower')
    axes[4].set_title('Ground Truth', fontsize=11)
    axes[4].axis('off')

    plt.suptitle(f'{pid}  |  Baseline Dice = {baseline_dice:.3f}  →  Optimised FKPP Dice = {final_dice:.3f}  (ρ = {rho_best})',
                 fontsize=13)
    plt.tight_layout()
    out = f'results/figures/evo_{pid}_best.png'
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved {out}')

print("All evolution figures generated.")
