# """
# Full Fisher-KPP run on ISLES 2024 training set.
# Seed: rCBF-based core (normalised by healthy tissue mean).
# """

# import os, sys, glob, time
# import numpy as np
# import pandas as pd
# import matplotlib
# matplotlib.use('Agg')
# import matplotlib.pyplot as plt
# from tqdm import tqdm
# import nibabel as nib
# from scipy.ndimage import zoom

# sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# from src.data_loader_isles2024 import load_isles2024_patient, get_all_isles2024_dirs
# from src.baseline               import get_brain_mask, compute_dice
# from src.diffusion_tensor       import compute_isotropic_tensor
# from src.solver                 import run_fisher_kpp, binarize

# # ========== CONFIG ==========
# BASE_DIR       = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train\derivatives'
# RESULTS_TABLE  = 'results/tables/fisher_kpp_isles2024_rcbf.csv'
# FIGURES_DIR    = 'results/figures'
# os.makedirs(os.path.dirname(RESULTS_TABLE), exist_ok=True)
# os.makedirs(FIGURES_DIR, exist_ok=True)

# RHO_CANDIDATES = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
# D_ISO          = 0.5
# T_DAYS         = 90.0
# PRED_THRESHOLD = 0.5
# DOWNSAMPLE     = 4                   # keep same as before

# # ---------- Helper to load & resample perfusion maps ----------
# def load_perf_resampled(case_dir, map_name, target_shape, target_zooms):
#     path_pattern = os.path.join(case_dir, 'ses-01', 'perfusion-maps', f'*_{map_name}.nii.gz')
#     files = glob.glob(path_pattern)
#     if not files:
#         files = glob.glob(os.path.join(case_dir, 'ses-01', f'*_{map_name}.nii.gz'))
#     if not files:
#         raise FileNotFoundError(f"No {map_name} file found in {case_dir}/ses-01/")
#     src_img = nib.load(files[0])
#     src_data = src_img.get_fdata(dtype=np.float32)
#     src_zooms = src_img.header.get_zooms()[:3]
#     factors = tuple(s / t for s, t in zip(src_zooms, target_zooms))
#     resampled = zoom(src_data, factors, order=1)
#     # Crop/pad to exact target shape
#     resampled = resampled[:target_shape[0], :target_shape[1], :target_shape[2]]
#     return resampled

# # ---------- Main loop ----------
# patient_dirs = get_all_isles2024_dirs(BASE_DIR)
# rows = []

# for case_dir in tqdm(patient_dirs, desc='ISLES 2024 rCBF seed'):
#     pid = os.path.basename(case_dir)
#     t0 = time.time()

#     try:
#         # Load patient (ADC + GT) with downsampling
#         p = load_isles2024_patient(case_dir, downsample=DOWNSAMPLE)
#         adc = p['adc']
#         gt = (p['gt_mask'] > 0).astype(np.uint8)
#         brain = get_brain_mask(adc).astype(bool)
#         zooms = p['zooms']
#         dx = float(zooms[0])
#         brain_vox = brain.sum()

#         # Try ADC core as before
#         u0_adc = None
#         used_thr = 0.38
#         for thr in [0.38, 0.45, 0.50, 0.55, 0.62]:
#             core = (adc > 0) & (adc < thr)
#             if 50 <= core.sum() <= 0.20 * brain_vox:
#                 u0_adc = core.astype(np.float32)
#                 used_thr = thr
#                 break

#         # ---- rCBF-based core (fallback) ----
#         if u0_adc is None or u0_adc.sum() == 0:
#             # Load tmax and cbf
#             tmax = load_perf_resampled(case_dir, 'tmax', adc.shape, zooms)
#             cbf  = load_perf_resampled(case_dir, 'cbf',  adc.shape, zooms)

#             # Healthy tissue = Tmax < 6 s (within brain)
#             healthy_mask = (tmax < 6.0) & brain
#             if healthy_mask.sum() > 100:
#                 cbf_healthy_mean = cbf[healthy_mask].mean()
#             else:
#                 # fallback: median of all brain voxels
#                 cbf_healthy_mean = np.median(cbf[brain])

#             # Normalise rCBF
#             rCBF = cbf / (cbf_healthy_mean + 1e-8)
#             # Core = rCBF < 0.3
#             u0 = ((rCBF < 0.30) & brain).astype(np.float32)
#             used_thr = 'rCBF<0.3'
#         else:
#             u0 = u0_adc

#         baseline_dice = compute_dice(u0.astype(bool), gt.astype(bool))

#         # Fisher-KPP with isotropic D (unchanged)
#         D_iso = compute_isotropic_tensor(adc.shape, D_ISO)

#         best_rho  = RHO_CANDIDATES[0]
#         best_dice = -1.0
#         for rho in RHO_CANDIDATES:
#             u_pred, _ = run_fisher_kpp(
#                 u0, D_iso, rho, brain,
#                 T_days=T_DAYS, dx=dx,
#                 snapshot_days=[T_DAYS],
#                 verbose=False
#             )
#             pred  = binarize(u_pred, PRED_THRESHOLD)
#             dice  = compute_dice(pred.astype(bool), gt.astype(bool))
#             if dice > best_dice:
#                 best_dice = dice
#                 best_rho = rho

#         elapsed = time.time() - t0
#         rows.append({
#             'patient_id':      pid,
#             'seed_type':       f'ADC<{used_thr}' if isinstance(used_thr, float) else used_thr,
#             'baseline_dice':   baseline_dice,
#             'best_rho':        best_rho,
#             'best_dice':       best_dice,
#             'improvement':     best_dice - baseline_dice,
#             'time_sec':        elapsed,
#         })
#         tqdm.write(f"{pid} | seed={used_thr} | "
#                    f"base={baseline_dice:.3f} -> best={best_dice:.3f} (rho={best_rho}) | "
#                    f"{elapsed:.0f}s")

#     except Exception as e:
#         tqdm.write(f"ERROR {pid}: {e}")

# # Save and summarise
# df = pd.DataFrame(rows)
# df.to_csv(RESULTS_TABLE, index=False)

# print(f"\n{'='*55}")
# print(f"ISLES 2024 Fisher-KPP Results (rCBF seed) (n={len(df)})")
# print(f"{'='*55}")
# print(f"Mean baseline Dice : {df['baseline_dice'].mean():.3f} +/- {df['baseline_dice'].std():.3f}")
# print(f"Mean best Dice     : {df['best_dice'].mean():.3f} +/- {df['best_dice'].std():.3f}")
# print(f"Mean improvement   : {df['improvement'].mean():.3f}")
# print(f"Patients improved  : {(df['improvement']>0).sum()} / {len(df)}")
# print(f"Saved: {RESULTS_TABLE}")

# # Quick bar chart
# fig, ax = plt.subplots(figsize=(12, 5))
# x = np.arange(len(df))
# ax.bar(x - 0.2, df['baseline_dice'], 0.4, label='Baseline (rCBF seed)', color='#2196F3', edgecolor='k', linewidth=0.5)
# ax.bar(x + 0.2, df['best_dice'], 0.4, label='Fisher-KPP (best ρ)', color='#4CAF50', edgecolor='k', linewidth=0.5)
# ax.set_xticks(x)
# ax.set_xticklabels([r.replace('sub-stroke','') for r in df['patient_id']], fontsize=4, rotation=90)
# ax.set_xlabel('Patient')
# ax.set_ylabel('Dice')
# ax.set_title(f'Fisher-KPP on ISLES 2024 with rCBF seed (n={len(df)})')
# ax.legend()
# ax.set_ylim(0, 1.0)
# plt.tight_layout()
# plt.savefig(os.path.join(FIGURES_DIR, 'isles2024_rcbf_results.png'), dpi=150)
# plt.close()
# print(f"Saved: {os.path.join(FIGURES_DIR, 'isles2024_rcbf_results.png')}")
"""
Sweep rCBF thresholds for ISLES 2024 seed.
Runs Fisher-KPP per patient for each threshold and records best Dice.
Tests on first N patients for speed.
"""

import os, sys, glob
import numpy as np
import pandas as pd
from tqdm import tqdm
import nibabel as nib
from scipy.ndimage import zoom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.data_loader_isles2024 import load_isles2024_patient, get_all_isles2024_dirs
from src.baseline import get_brain_mask, compute_dice
from src.diffusion_tensor import compute_isotropic_tensor
from src.solver import run_fisher_kpp, binarize

BASE_DIR     = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train\derivatives'
NUM_PATIENTS = 30          # first N patients; set to None for all
DOWNSAMPLE   = 4
D_ISO        = 0.5
T_DAYS       = 90.0
PRED_THRESH  = 0.5
RHO_CANDIDATES = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
RCBF_THRESHOLDS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

def load_perf_resampled(case_dir, map_name, target_shape, target_zooms):
    path = glob.glob(os.path.join(case_dir, 'ses-01', 'perfusion-maps', f'*_{map_name}.nii.gz'))
    if not path:
        path = glob.glob(os.path.join(case_dir, 'ses-01', f'*_{map_name}.nii.gz'))
    if not path:
        raise FileNotFoundError(f"No {map_name} file found in {case_dir}/ses-01/")
    src_img = nib.load(path[0])
    src_data = src_img.get_fdata(dtype=np.float32)
    src_zooms = src_img.header.get_zooms()[:3]
    factors = tuple(s/t for s,t in zip(src_zooms, target_zooms))
    resampled = zoom(src_data, factors, order=1)
    return resampled[:target_shape[0], :target_shape[1], :target_shape[2]]

all_dirs = get_all_isles2024_dirs(BASE_DIR)
if NUM_PATIENTS:
    all_dirs = all_dirs[:NUM_PATIENTS]

rows = []

for case_dir in tqdm(all_dirs, desc='rCBF threshold sweep'):
    pid = os.path.basename(case_dir)
    try:
        p = load_isles2024_patient(case_dir, downsample=DOWNSAMPLE)
        adc = p['adc']
        gt = (p['gt_mask'] > 0).astype(np.uint8)
        brain = get_brain_mask(adc).astype(bool)
        zooms = p['zooms']
        dx = float(zooms[0])

        # Try ADC core first
        used_adc = False
        for thr in [0.38, 0.45, 0.50, 0.55, 0.62]:
            core = (adc > 0) & (adc < thr)
            if 50 <= core.sum() <= 0.20 * brain.sum():
                u0_adc = core.astype(np.float32)
                used_adc = True
                break
        if used_adc:
            # Evaluate ADC seed once and record
            baseline_dice = compute_dice(u0_adc.astype(bool), gt)
            D_iso = compute_isotropic_tensor(adc.shape, D_ISO)
            best_dice = -1
            best_rho = None
            for rho in RHO_CANDIDATES:
                u_pred, _ = run_fisher_kpp(u0_adc, D_iso, rho, brain,
                                           T_days=T_DAYS, dx=dx, verbose=False)
                dice = compute_dice(binarize(u_pred, PRED_THRESH).astype(bool), gt)
                if dice > best_dice:
                    best_dice = dice
                    best_rho = rho
            rows.append({
                'patient_id': pid,
                'seed_type': 'ADC',
                'rcbf_threshold': np.nan,
                'baseline_dice': baseline_dice,
                'best_rho': best_rho,
                'best_dice': best_dice
            })
        else:
            # Load perfusion maps for rCBF thresholds
            tmax = load_perf_resampled(case_dir, 'tmax', adc.shape, zooms)
            cbf  = load_perf_resampled(case_dir, 'cbf',  adc.shape, zooms)

            # Normalise CBF to healthy tissue
            healthy = (tmax < 6.0) & brain
            cbf_ref = cbf[healthy].mean() if healthy.sum() > 100 else np.median(cbf[brain])
            rCBF = cbf / (cbf_ref + 1e-8)

            for thr in RCBF_THRESHOLDS:
                seed = ((rCBF < thr) & brain).astype(np.float32)
                if seed.sum() == 0:
                    # skip threshold that gives empty mask for this patient
                    continue
                baseline_dice = compute_dice(seed.astype(bool), gt)
                D_iso = compute_isotropic_tensor(adc.shape, D_ISO)
                best_dice = -1
                best_rho = None
                for rho in RHO_CANDIDATES:
                    u_pred, _ = run_fisher_kpp(seed, D_iso, rho, brain,
                                               T_days=T_DAYS, dx=dx, verbose=False)
                    dice = compute_dice(binarize(u_pred, PRED_THRESH).astype(bool), gt)
                    if dice > best_dice:
                        best_dice = dice
                        best_rho = rho
                rows.append({
                    'patient_id': pid,
                    'seed_type': 'rCBF',
                    'rcbf_threshold': thr,
                    'baseline_dice': baseline_dice,
                    'best_rho': best_rho,
                    'best_dice': best_dice
                })
    except Exception as e:
        tqdm.write(f'ERROR {pid}: {e}')

df = pd.DataFrame(rows)
df.to_csv('results/tables/rcbf_threshold_sweep.csv', index=False)

# Summarise per threshold
print("\nMean best Dice per rCBF threshold (rCBF seed cases only):")
rcbf_df = df[df['seed_type'] == 'rCBF']
summary = rcbf_df.groupby('rcbf_threshold')['best_dice'].agg(['mean', 'std', 'count'])
print(summary)
print(f"\nADC seed mean best Dice: {df[df['seed_type']=='ADC']['best_dice'].mean():.3f}")
