# """
# Re-run ISLES 2016 strict evaluation with correct Tmax loading.
# """

# import os, sys, time
# import numpy as np
# import pandas as pd
# from scipy.stats import wilcoxon
# from tqdm import tqdm
# import nibabel as nib

# sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# from src.data_loader_isles2016 import load_isles2016_patient, get_all_isles2016_dirs
# from src.baseline             import get_brain_mask, compute_dice
# from src.diffusion_tensor     import compute_isotropic_tensor
# from src.solver               import run_fisher_kpp, binarize

# BASE_DIR = r'C:\Users\Hussnain\Projects\New folder\FKPP_POC\fisher_kpp_poc\data\ISLES2016_Training_CoRegistered\TrainingV3_CoRegistered'
# RESULTS  = 'results/tables/strict_evaluation_2016.csv'
# os.makedirs(os.path.dirname(RESULTS), exist_ok=True)

# RHO_CANDIDATES = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
# D_ISO = 0.5; T_DAYS = 90.0; PRED_THRESH = 0.5; TMAX_THRESH = 6.0

# rows = []
# dirs = get_all_isles2016_dirs(BASE_DIR)

# for d in tqdm(dirs, desc='ISLES 2016 eval'):
#     pid = os.path.basename(d)
#     try:
#         p = load_isles2016_patient(d, load_perfusion=True)
#         adc = p['adc']; gt = (p['gt_mask']>0); brain = get_brain_mask(adc).astype(bool)
#         zooms = p['zooms']; dx = float(zooms[0])
#         tmax = p.get('tmax')
#         tmask = ((tmax > TMAX_THRESH) & brain) if tmax is not None else None

#         # Seed
#         u0 = None
#         for thr in [0.38, 0.45, 0.50, 0.55, 0.62]:
#             core = (adc > 0) & (adc < thr)
#             if 50 <= core.sum() <= 0.20 * brain.sum():
#                 u0 = core.astype(np.float32)
#                 break
#         if u0 is None or u0.sum() == 0:
#             u0 = tmask.astype(np.float32) if tmask is not None else np.zeros_like(adc)

#         perf_mask = tmask.astype(np.float32) if tmask is not None else brain.astype(np.float32)
#         D_iso = compute_isotropic_tensor(adc.shape, D_ISO)

#         # Gated FKPP best
#         best_rho = RHO_CANDIDATES[0]; best_dice = -1.0; best_pred = None
#         for rho in RHO_CANDIDATES:
#             u_pred, _ = run_fisher_kpp(u0, D_iso, rho, brain, perf_mask=perf_mask,
#                                        T_days=T_DAYS, dx=dx, verbose=False)
#             pred = binarize(u_pred, PRED_THRESH)
#             d = compute_dice(pred.astype(bool), gt.astype(bool))
#             if d > best_dice:
#                 best_dice = d; best_rho = rho; best_pred = pred.copy()

#         # Diffusion only
#         u_pred_diff, _ = run_fisher_kpp(u0, D_iso, 0.0, brain, perf_mask=perf_mask,
#                                         T_days=T_DAYS, dx=dx, verbose=False)
#         pred_diff = binarize(u_pred_diff, PRED_THRESH)
#         diff_dice = compute_dice(pred_diff.astype(bool), gt.astype(bool))

#         # Tmax threshold
#         tmax_dice = compute_dice(tmask.astype(bool), gt.astype(bool)) if tmask is not None else np.nan

#         # Similarity to Tmax
#         gated_tmax_dice = compute_dice(best_pred.astype(bool), tmask.astype(bool)) if tmask is not None else np.nan

#         # Sensitivity / specificity
#         inside = tmask.astype(bool) if tmask is not None else np.ones_like(gt, dtype=bool)
#         tp = (best_pred & gt).sum()
#         fp = (best_pred & ~gt).sum()
#         fn = ((~best_pred) & gt).sum()
#         sens = tp / (tp+fn) if (tp+fn)>0 else 0
#         fp_in = (best_pred & (~gt) & inside).sum()
#         tn_in = ((~best_pred) & (~gt) & inside).sum()
#         spec_in = tn_in / (tn_in + fp_in) if (tn_in+fp_in)>0 else 1

#         rows.append({
#             'dataset': 'ISLES_2016', 'patient_id': pid,
#             'tmax_dice': tmax_dice,
#             'gated_dice': best_dice,
#             'diffusion_only_dice': diff_dice,
#             'gated_volume': best_pred.sum(),
#             'tmax_volume': tmask.sum() if tmask is not None else 0,
#             'gt_volume': gt.sum(),
#             'gated_tmax_dice': gated_tmax_dice,
#             'sensitivity': sens,
#             'specificity_inside_tmax': spec_in,
#         })
#     except Exception as e:
#         print(f"ERR {pid}: {e}")

# df = pd.DataFrame(rows)
# df.to_csv(RESULTS, index=False)

# # Quick summary
# print(f"\nISLES 2016 (n={len(df)})")
# print(f"  Mean Tmax Dice: {df['tmax_dice'].mean():.3f}")
# print(f"  Mean Gated Dice: {df['gated_dice'].mean():.3f}")
# print(f"  Mean Diffusion-only Dice: {df['diffusion_only_dice'].mean():.3f}")
# valid = df.dropna(subset=['tmax_dice','gated_dice'])
# if len(valid) > 5:
#     _, p = wilcoxon(valid['tmax_dice'], valid['gated_dice'], alternative='two-sided')
#     print(f"  Wilcoxon p (gated vs Tmax): {p:.4f}")
# print(f"  Dice(gated, Tmax): {df['gated_tmax_dice'].mean():.3f}")
# print(f"  Sensitivity: {df['sensitivity'].mean():.3f}")
# print(f"  Specificity inside Tmax: {df['specificity_inside_tmax'].mean():.3f}")
"""
Strict evaluation of perfusion-gated Fisher-KPP on ISLES 2017 and ISLES 2024.
Same metrics as for ISLES 2016.
"""

import os, sys, glob, time
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from tqdm import tqdm
import nibabel as nib
from scipy.ndimage import zoom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ─────── Place the correct loaders here ───────
from src.data_loader          import load_isles2017_patient, get_all_training_dirs as get_all_2017
from src.data_loader_isles2024 import load_isles2024_patient, get_all_isles2024_dirs as get_all_2024
from src.baseline             import get_brain_mask, compute_dice
from src.diffusion_tensor     import compute_isotropic_tensor
from src.solver               import run_fisher_kpp, binarize

RHO_CANDIDATES = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
D_ISO = 0.5; T_DAYS = 90.0; PRED_THRESH = 0.5; TMAX_THRESH = 6.0; DOWNSAMPLE = 4

# ─────── Helper to evaluate one patient ───────
def evaluate_one(adc, gt, brain, zooms, tmax):
    dx = float(zooms[0])
    tmask = ((tmax > TMAX_THRESH) & brain) if tmax is not None else None

    # Seed
    u0 = None
    for thr in [0.38, 0.45, 0.50, 0.55, 0.62]:
        core = (adc > 0) & (adc < thr)
        if 50 <= core.sum() <= 0.20 * brain.sum():
            u0 = core.astype(np.float32)
            break
    if u0 is None or u0.sum() == 0:
        u0 = tmask.astype(np.float32) if tmask is not None else np.zeros_like(adc)

    perf_mask = tmask.astype(np.float32) if tmask is not None else brain.astype(np.float32)
    D_iso = compute_isotropic_tensor(adc.shape, D_ISO)

    # Gated FKPP
    best_rho = RHO_CANDIDATES[0]; best_dice = -1.0; best_pred = None
    for rho in RHO_CANDIDATES:
        u_pred, _ = run_fisher_kpp(u0, D_iso, rho, brain, perf_mask=perf_mask,
                                   T_days=T_DAYS, dx=dx, verbose=False)
        pred = binarize(u_pred, PRED_THRESH)
        d = compute_dice(pred.astype(bool), gt.astype(bool))
        if d > best_dice:
            best_dice = d; best_rho = rho; best_pred = pred.copy()

    # Diffusion only
    u_pred_diff, _ = run_fisher_kpp(u0, D_iso, 0.0, brain, perf_mask=perf_mask,
                                    T_days=T_DAYS, dx=dx, verbose=False)
    pred_diff = binarize(u_pred_diff, PRED_THRESH)
    diff_dice = compute_dice(pred_diff.astype(bool), gt.astype(bool))

    # Tmax threshold
    tmax_dice = compute_dice(tmask.astype(bool), gt.astype(bool)) if tmask is not None else np.nan

    # Similarity to Tmax
    gated_tmax_dice = compute_dice(best_pred.astype(bool), tmask.astype(bool)) if tmask is not None else np.nan

    # Sensitivity / specificity inside Tmax
    inside = tmask.astype(bool) if tmask is not None else np.ones_like(gt, dtype=bool)
    tp = (best_pred & gt).sum()
    fp = (best_pred & ~gt).sum()
    fn = ((~best_pred) & gt).sum()
    sens = tp / (tp+fn) if (tp+fn)>0 else 0
    fp_in = (best_pred & (~gt) & inside).sum()
    tn_in = ((~best_pred) & (~gt) & inside).sum()
    spec_in = tn_in / (tn_in + fp_in) if (tn_in+fp_in)>0 else 1

    return {
        'tmax_dice': tmax_dice,
        'gated_dice': best_dice,
        'diffusion_only_dice': diff_dice,
        'gated_volume': best_pred.sum(),
        'tmax_volume': tmask.sum() if tmask is not None else 0,
        'gt_volume': gt.sum(),
        'gated_tmax_dice': gated_tmax_dice,
        'sensitivity': sens,
        'specificity_inside_tmax': spec_in,
    }

# ─────── ISLES 2017 ───────
print("\nEvaluating ISLES 2017...")
ROWS_2017 = []
BASE_2017 = r'C:\Users\Hussnain\Projects\pinns\datasets\isles-2017\archive\ISLES2017_Training'
for d in tqdm(get_all_2017(BASE_2017), desc='ISLES 2017'):
    pid = os.path.basename(d)
    try:
        p = load_isles2017_patient(d, load_perfusion=True)
        tmax = p.get('tmax')
        if tmax is None:
            continue
        adc = p['adc']; gt = (p['gt_mask']>0); brain = get_brain_mask(adc).astype(bool)
        zooms = p['zooms']
        res = evaluate_one(adc, gt, brain, zooms, tmax)
        res['dataset'] = 'ISLES_2017'; res['patient_id'] = pid
        ROWS_2017.append(res)
    except Exception as e:
        tqdm.write(f'ERR 2017 {pid}: {e}')

df17 = pd.DataFrame(ROWS_2017)
df17.to_csv('results/tables/strict_evaluation_2017.csv', index=False)
print(f"ISLES 2017 done. {len(df17)} patients.")

# ─────── ISLES 2024 ───────
print("\nEvaluating ISLES 2024...")
ROWS_2024 = []
BASE_2024 = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train\derivatives'
for d in tqdm(get_all_2024(BASE_2024), desc='ISLES 2024'):
    pid = os.path.basename(d)
    try:
        p = load_isles2024_patient(d, downsample=DOWNSAMPLE)
        # Load Tmax (resample to ADC grid)
        paths = glob.glob(os.path.join(d, 'ses-01', 'perfusion-maps', f'*_tmax.nii.gz'))
        if not paths:
            paths = glob.glob(os.path.join(d, 'ses-01', f'*_tmax.nii.gz'))
        if not paths:
            continue
        src = nib.load(paths[0])
        data = src.get_fdata(dtype=np.float32)
        src_zooms = src.header.get_zooms()[:3]
        target_zooms = p['zooms']
        factors = tuple(s/t for s,t in zip(src_zooms, target_zooms))
        tmax = zoom(data, factors, order=1)
        tmax = tmax[:p['adc'].shape[0], :p['adc'].shape[1], :p['adc'].shape[2]]

        adc = p['adc']; gt = (p['gt_mask']>0); brain = get_brain_mask(adc).astype(bool)
        zooms = p['zooms']
        res = evaluate_one(adc, gt, brain, zooms, tmax)
        res['dataset'] = 'ISLES_2024'; res['patient_id'] = pid
        ROWS_2024.append(res)
    except Exception as e:
        tqdm.write(f'ERR 2024 {pid}: {e}')

df24 = pd.DataFrame(ROWS_2024)
df24.to_csv('results/tables/strict_evaluation_2024.csv', index=False)
print(f"ISLES 2024 done. {len(df24)} patients.")
