import os, sys, glob
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader_isles2024 import load_isles2024_patient
from src.baseline               import get_brain_mask, compute_dice
from src.diffusion_tensor       import compute_isotropic_tensor
from src.solver                 import (run_fisher_kpp, run_fisher_kpp_salvage,
                                         binarize)

BASE_DIR   = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train\derivatives'
FIG_DIR    = 'results/figures'
DOWNSAMPLE = 4
os.makedirs(FIG_DIR, exist_ok=True)

# Only these two patients have door-to-recanalization time in the Excel files
PATIENTS = {
    'sub-stroke0014': 0.112,   # 2.7 hours
    'sub-stroke0066': 0.062,   # 1.5 hours
}

RHO_CANDIDATES   = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
ALPHA_CANDIDATES = [0.01, 0.05, 0.1, 0.5, 1.0]
D_ISO            = 0.5
TMAX_THRESH      = 6.0
PRED_THRESH      = 0.5
CBF_CRIT         = 0.30


def load_perf_map(case_dir, map_name, target_shape, target_zooms):
    paths = glob.glob(os.path.join(case_dir, 'ses-01', 'perfusion-maps', f'*_{map_name}.nii.gz'))
    if not paths:
        paths = glob.glob(os.path.join(case_dir, 'ses-01', f'*_{map_name}.nii.gz'))
    src = nib.load(paths[0])
    data = src.get_fdata(dtype=np.float32)
    src_zooms = src.header.get_zooms()[:3]
    factors = tuple(s/t for s,t in zip(src_zooms, target_zooms))
    resampled = zoom(data, factors, order=1)
    return resampled[:target_shape[0], :target_shape[1], :target_shape[2]]


for pid, t_recan in PATIENTS.items():
    print(f"\n{'='*60}")
    print(f"Patient: {pid} | T_recan = {t_recan:.3f} days")
    print('='*60)

    case_dir = os.path.join(BASE_DIR, pid)
    p = load_isles2024_patient(case_dir, downsample=DOWNSAMPLE)
    adc = p['adc']
    gt  = (p['gt_mask'] > 0).astype(np.uint8)
    brain = get_brain_mask(adc).astype(bool)
    zooms = p['zooms']
    dx = float(zooms[0])

    # Load perfusion maps
    tmax = load_perf_map(case_dir, 'tmax', adc.shape, zooms)
    cbf  = load_perf_map(case_dir, 'cbf',  adc.shape, zooms)

    # Perfusion deficit mask (where lesion can grow)
    perf_mask = ((tmax > TMAX_THRESH) & brain).astype(np.float32)

    # Normalise rCBF to healthy tissue
    healthy  = (tmax < TMAX_THRESH) & brain & (cbf > 0)
    if healthy.sum() > 100:
        cbf_ref = cbf[healthy].mean()
    else:
        cbf_ref = np.median(cbf[brain & (cbf > 0)])
    rCBF = cbf / (cbf_ref + 1e-8)

    # Seed: ADC core first, fallback to rCBF
    u0 = None
    for thr in [0.38, 0.45, 0.50, 0.55, 0.62]:
        core = (adc > 0) & (adc < thr)
        if 50 <= core.sum() <= 0.20 * brain.sum():
            u0 = core.astype(np.float32)
            break
    if u0 is None or u0.sum() == 0:
        u0 = ((rCBF < CBF_CRIT) & brain).astype(np.float32)

    baseline_dice = compute_dice(u0.astype(bool), gt.astype(bool))
    print(f"Baseline Dice: {baseline_dice:.3f}")

    D_iso = compute_isotropic_tensor(adc.shape, D_ISO)

    # ---- Original (no gate, 90 days) ----
    best_orig = -1.0
    for rho in RHO_CANDIDATES:
        u_pred, _ = run_fisher_kpp(u0, D_iso, rho, brain,
                                   T_days=90.0, dx=dx,
                                   snapshot_days=[90.0], verbose=False)
        d = compute_dice(binarize(u_pred, PRED_THRESH).astype(bool), gt.astype(bool))
        if d > best_orig:
            best_orig = d
            best_orig_rho = rho
            best_orig_pred = u_pred.copy()
    print(f"Original (no gate, 90d): Dice={best_orig:.3f} (rho={best_orig_rho})")

    # ---- Modification 1: perfusion-gated, 90 days ----
    best_gated = -1.0
    for rho in RHO_CANDIDATES:
        u_pred, _ = run_fisher_kpp(u0, D_iso, rho, brain,
                                   perf_mask=perf_mask,
                                   T_days=90.0, dx=dx,
                                   snapshot_days=[90.0], verbose=False)
        d = compute_dice(binarize(u_pred, PRED_THRESH).astype(bool), gt.astype(bool))
        if d > best_gated:
            best_gated = d
            best_gated_rho = rho
            best_gated_pred = u_pred.copy()
    print(f"Gated (90d):            Dice={best_gated:.3f} (rho={best_gated_rho})")

    # ---- Modification 3: two-phase salvage ----
    best_salvage = -1.0
    for rho in RHO_CANDIDATES:
        for alpha_max in ALPHA_CANDIDATES:
            alpha_map = (alpha_max * np.clip(rCBF, 0, 1) * brain).astype(np.float32)
            u_pred, _ = run_fisher_kpp_salvage(
                u0, D_iso, rho, alpha_map, brain, perf_mask,
                T_recan_days=t_recan, T_total_days=90.0,
                dx=dx, snapshot_days=[0.0, t_recan, 90.0], verbose=False
            )
            d = compute_dice(binarize(u_pred, PRED_THRESH).astype(bool), gt.astype(bool))
            if d > best_salvage:
                best_salvage = d
                best_s_rho = rho
                best_s_alpha = alpha_max
                best_salvage_pred = u_pred.copy()
    print(f"Salvage:                Dice={best_salvage:.3f} (rho={best_s_rho}, alpha_max={best_s_alpha})")

    # ---- Qualitative plot ----
    slice_idx = int(np.argmax(gt.sum(axis=(0, 1))))
    fig, axes = plt.subplots(1, 6, figsize=(22, 4))
    titles = ['ADC', 'Seed', 'Original', 'Gated', 'Salvage', 'Ground Truth']
    imgs = [adc, u0, best_orig_pred, best_gated_pred, best_salvage_pred, gt.astype(np.float32)]
    for ax, img, title in zip(axes, imgs, titles):
        ax.imshow(img[:, :, slice_idx].T, cmap='gray' if title == 'ADC' else 'hot',
                  origin='lower', vmin=0, vmax=1 if title != 'ADC' else None)
        ax.set_title(title, fontsize=9)
        ax.axis('off')
    plt.suptitle(f'{pid} | T_recan={t_recan:.3f}d | Orig={best_orig:.3f} Gated={best_gated:.3f} Salv={best_salvage:.3f}',
                 fontsize=11)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, f'new_physics_{pid}.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out}\n")
