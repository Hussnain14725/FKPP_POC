import os, sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.data_loader_isles2024 import load_isles2024_patient
from src.baseline import get_acute_core_mask, get_brain_mask, compute_dice
from src.diffusion_tensor import compute_isotropic_tensor
from src.solver import run_fisher_kpp, binarize

BASE = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train\derivatives'
cases = [
    ('sub-stroke0066', 0.05),
    ('sub-stroke0140', 0.02),
    ('sub-stroke0166', 0.02),
]
for pid, rho in cases:
    p = load_isles2024_patient(os.path.join(BASE, pid))
    adc, gt = p['adc'], p['gt_mask']
    dx = float(p['zooms'][0])
    brain = get_brain_mask(adc)
    u0 = get_acute_core_mask(adc, 0.38)
    base_dice = compute_dice(u0, gt)
    D_iso = compute_isotropic_tensor(adc.shape, 0.5)
    u_pred, snaps = run_fisher_kpp(u0, D_iso, rho, brain, T_days=90, dx=dx, snapshot_days=[0,30,60,90], verbose=False)
    opt_dice = compute_dice(binarize(u_pred, 0.5), gt)
    slice_idx = int(np.argmax(gt.sum(axis=(0,1))))
    sd = {t:u for t,u in snaps}
    fig, axes = plt.subplots(1, 5, figsize=(20,4))
    for col, t in enumerate([0,30,60,90]):
        axes[col].imshow(adc[:,:,slice_idx].T, cmap='gray', origin='lower')
        u2d = sd.get(t, np.zeros_like(adc))[:,:,slice_idx]
        axes[col].imshow(u2d.T, cmap='hot', alpha=0.5, origin='lower', vmin=0, vmax=1)
        axes[col].set_title(f't={int(t)}d', fontsize=11)
        axes[col].axis('off')
    axes[4].imshow(adc[:,:,slice_idx].T, cmap='gray', origin='lower')
    axes[4].imshow(gt[:,:,slice_idx].T, cmap='Blues', alpha=0.5, origin='lower')
    axes[4].set_title('Ground Truth', fontsize=11)
    axes[4].axis('off')
    plt.suptitle(f'{pid}  Baseline={base_dice:.3f}  Optimised FKPP={opt_dice:.3f}', fontsize=13)
    plt.tight_layout()
    plt.savefig(f'results/figures/2024/evo_{pid}_2024.png', dpi=150)
    plt.close()
