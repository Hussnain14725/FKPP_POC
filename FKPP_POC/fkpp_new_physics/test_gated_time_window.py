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
from src.solver                 import run_fisher_kpp, binarize

BASE_DIR   = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train\derivatives'
FIG_DIR    = 'results/figures'
DOWNSAMPLE = 4
os.makedirs(FIG_DIR, exist_ok=True)

# Only these two have known door-to-recanalisation
PATIENTS = {
    'sub-stroke0014': 0.112,
    'sub-stroke0066': 0.062,
}

RHO_CANDIDATES = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
D_ISO          = 0.5
TMAX_THRESH    = 6.0
PRED_THRESH    = 0.5


def load_perf_map(case_dir, map_name, target_shape, target_zooms):
    paths = glob.glob(os.path.join(case_dir, 'ses-01', 'perfusion-maps', f'*_{map_name}.nii.gz'))
    if not paths:
        paths = glob.glob(os.path.join(case_dir, 'ses-01', f'*_{map_name}.nii.gz'))
    if not paths:
        raise FileNotFoundError(f"No {map_name} in {case_dir}/ses-01/")
    src = nib.load(paths[0])
    data = src.get_fdata(dtype=np.float32)
    src_zooms = src.header.get_zooms()[:3]
    factors = tuple(s / t for s, t in zip(src_zooms, target_zooms))
    resampled = zoom(data, factors, order=1)
    out = np.zeros(target_shape, dtype=np.float32)
    slices = tuple(slice(0, min(t, r)) for t, r in zip(target_shape, resampled.shape))
    out[slices] = resampled[slices]
    return out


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

    # Load Tmax and build perfusion mask
    tmax = load_perf_map(case_dir, 'tmax', adc.shape, zooms)
    perf_mask = ((tmax > TMAX_THRESH) & brain).astype(np.float32)

    # Seed: ADC core, fallback to Tmax
    u0 = None
    for thr in [0.38, 0.45, 0.50, 0.55, 0.62]:
        core = (adc > 0) & (adc < thr)
        if 50 <= core.sum() <= 0.20 * brain.sum():
            u0 = core.astype(np.float32)
            break
    if u0 is None or u0.sum() == 0:
        u0 = ((tmax > TMAX_THRESH) & brain).astype(np.float32)

    baseline_dice = compute_dice(u0.astype(bool), gt.astype(bool))
    print(f"Baseline Dice: {baseline_dice:.3f}")

    D_iso = compute_isotropic_tensor(adc.shape, D_ISO)

    # ---- 1) Original (no gate, 90d) ----
    best_orig = -1.0
    for rho in RHO_CANDIDATES:
        u_pred, _ = run_fisher_kpp(u0, D_iso, rho, brain,
                                   T_days=90.0, dx=dx, verbose=False)
        d = compute_dice(binarize(u_pred, PRED_THRESH).astype(bool), gt.astype(bool))
        if d > best_orig:
            best_orig = d
            best_orig_pred = u_pred.copy()
    print(f"Original (no gate, 90d): {best_orig:.3f}")

    # ---- 2) Gated, 90d ----
    best_g90 = -1.0
    for rho in RHO_CANDIDATES:
        u_pred, _ = run_fisher_kpp(u0, D_iso, rho, brain,
                                   perf_mask=perf_mask, T_days=90.0, dx=dx, verbose=False)
        d = compute_dice(binarize(u_pred, PRED_THRESH).astype(bool), gt.astype(bool))
        if d > best_g90:
            best_g90 = d
            best_g90_pred = u_pred.copy()
    print(f"Gated (90d):           {best_g90:.3f}")

    # ---- 3) Gated, T_recan only ----
    best_g_recan = -1.0
    for rho in RHO_CANDIDATES:
        u_pred, _ = run_fisher_kpp(u0, D_iso, rho, brain,
                                   perf_mask=perf_mask, T_days=t_recan, dx=dx, verbose=False)
        d = compute_dice(binarize(u_pred, PRED_THRESH).astype(bool), gt.astype(bool))
        if d > best_g_recan:
            best_g_recan = d
            best_g_recan_pred = u_pred.copy()
    print(f"Gated (T_recan):       {best_g_recan:.3f}")

    # ---- Summary ----
    print(f"\nSummary for {pid}:")
    print(f"  Baseline : {baseline_dice:.3f}")
    print(f"  Orig 90d : {best_orig:.3f}")
    print(f"  Gated 90d: {best_g90:.3f}")
    print(f"  Gated T_recan: {best_g_recan:.3f}")

    # ---- Qualitative ----
    slice_idx = int(np.argmax(gt.sum(axis=(0, 1))))
    fig, axes = plt.subplots(1, 5, figsize=(18, 4))
    titles = ['ADC', 'Seed', 'Orig 90d', 'Gated 90d', 'Gated T_recan']
    imgs   = [adc, u0, best_orig_pred, best_g90_pred, best_g_recan_pred]
    for ax, img, title in zip(axes, imgs, titles):
        ax.imshow(img[:, :, slice_idx].T, cmap='gray' if title == 'ADC' else 'hot',
                  origin='lower', vmin=0, vmax=1 if title != 'ADC' else None)
        ax.set_title(title, fontsize=9)
        ax.axis('off')
    plt.suptitle(f'{pid}  (T_recan={t_recan:.3f}d)', fontsize=11)
    plt.tight_layout()
    out = os.path.join(FIG_DIR, f'time_window_test_{pid}.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out}\n")
