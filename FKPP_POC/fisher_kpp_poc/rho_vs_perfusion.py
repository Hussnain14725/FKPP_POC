# # # # # # import os, sys, numpy as np, pandas as pd
# # # # # # import matplotlib.pyplot as plt
# # # # # # from scipy.stats import pearsonr

# # # # # # sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# # # # # # from src.data_loader  import load_isles2017_patient, get_all_training_dirs
# # # # # # from src.baseline     import get_acute_core_mask
# # # # # # from src.solver       import run_fisher_kpp, binarize
# # # # # # from src.diffusion_tensor import compute_isotropic_tensor

# # # # # # TRAINING_DIR = r'C:\Users\Hussnain\Projects\pinns\datasets\isles-2017\archive\ISLES2017_Training'
# # # # # # ADC_THRESHOLD = 0.38

# # # # # # # load best rho from previous CSV
# # # # # # df_best = pd.read_csv('results/tables/rho_optimized.csv')
# # # # # # best_rho_map = dict(zip(df_best['patient_id'], df_best['best_rho']))

# # # # # # perf_list = ['mtt', 'rcbf', 'rcbv', 'tmax']  # use the keys from your data loader
# # # # # # rows = []

# # # # # # patient_dirs = get_all_training_dirs(TRAINING_DIR)
# # # # # # for patient_dir in patient_dirs:
# # # # # #     pid = os.path.basename(patient_dir)
# # # # # #     if pid not in best_rho_map:
# # # # # #         continue
# # # # # #     try:
# # # # # #         p = load_isles2017_patient(patient_dir, load_perfusion=True)
# # # # # #         adc = p['adc']
# # # # # #         core = get_acute_core_mask(adc, ADC_THRESHOLD).astype(bool)
# # # # # #         if core.sum() == 0:
# # # # # #             continue
# # # # # #         row = {'patient_id': pid, 'best_rho': best_rho_map[pid]}
# # # # # #         for perf_key in perf_list:
# # # # # #             if perf_key in p:
# # # # # #                 vals = p[perf_key][core]  # values in acute core
# # # # # #                 if len(vals) > 0:
# # # # # #                     row[f'{perf_key}_median'] = np.median(vals)
# # # # # #                     row[f'{perf_key}_mean'] = np.mean(vals)
# # # # # #         rows.append(row)
# # # # # #     except Exception as e:
# # # # # #         print(f"ERR {pid}: {e}")

# # # # # # df = pd.DataFrame(rows)
# # # # # # df.to_csv('results/tables/perfusion_vs_rho.csv', index=False)

# # # # # # # Scatter plots
# # # # # # fig, axes = plt.subplots(1, len(perf_list), figsize=(16, 4))
# # # # # # for ax, pkey in zip(axes, perf_list):
# # # # # #     col = f'{pkey}_median'
# # # # # #     if col in df.columns:
# # # # # #         valid = df[col].notna()
# # # # # #         x = df.loc[valid, col]
# # # # # #         y = df.loc[valid, 'best_rho']
# # # # # #         ax.scatter(x, y, alpha=0.7, c='steelblue')
# # # # # #         ax.set_title(f'ρ vs {pkey.upper()} (median)')
# # # # # #         ax.set_xlabel(f'{pkey.upper()} (acute core)')
# # # # # #         ax.set_ylabel('Optimal ρ')
# # # # # #         if len(x) > 2:
# # # # # #             r, p_val = pearsonr(x, y)
# # # # # #             ax.text(0.05, 0.95, f'r={r:.2f}, p={p_val:.3f}', transform=ax.transAxes,
# # # # # #                     va='top', fontsize=9, bbox=dict(facecolor='white', alpha=0.7))
# # # # # # plt.tight_layout()
# # # # # # plt.savefig('results/figures/rho_vs_perfusion.png', dpi=150)
# # # # # # plt.show()
# # # # # import os, sys, numpy as np, pandas as pd
# # # # # import matplotlib.pyplot as plt
# # # # # from scipy.stats import pearsonr

# # # # # sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# # # # # from src.data_loader  import load_isles2017_patient, get_all_training_dirs
# # # # # from src.baseline     import get_acute_core_mask, get_brain_mask

# # # # # TRAINING_DIR = r'C:\Users\Hussnain\Projects\pinns\datasets\isles-2017\archive\ISLES2017_Training'
# # # # # ADC_THRESHOLD = 0.38

# # # # # # Load best rho from previous CSV
# # # # # df_best = pd.read_csv('results/tables/rho_optimized.csv')
# # # # # best_rho_map = dict(zip(df_best['patient_id'], df_best['best_rho']))

# # # # # perf_keys = ['mtt', 'rcbf', 'rcbv', 'tmax']
# # # # # rows = []

# # # # # patient_dirs = get_all_training_dirs(TRAINING_DIR)
# # # # # for patient_dir in patient_dirs:
# # # # #     pid = os.path.basename(patient_dir)
# # # # #     if pid not in best_rho_map:
# # # # #         continue
# # # # #     try:
# # # # #         p = load_isles2017_patient(patient_dir, load_perfusion=True)
# # # # #         adc = p['adc']
# # # # #         core = get_acute_core_mask(adc, ADC_THRESHOLD).astype(bool)
# # # # #         if core.sum() == 0:
# # # # #             continue

# # # # #         row = {'patient_id': pid, 'best_rho': best_rho_map[pid]}
# # # # #         valid = True
# # # # #         for pk in perf_keys:
# # # # #             if pk in p:
# # # # #                 vals = p[pk][core]
# # # # #                 # Filter out non-physical values (negative for CBF, CBV; negative or zero for MTT/Tmax)
# # # # #                 if pk in ['rcbf', 'rcbv']:
# # # # #                     vals = vals[vals > 0]
# # # # #                 else:
# # # # #                     vals = vals[vals >= 0]
# # # # #                 if len(vals) >= 10:   # at least 10 valid voxels
# # # # #                     row[f'{pk}_median'] = np.median(vals)
# # # # #                 else:
# # # # #                     valid = False
# # # # #         if valid:
# # # # #             rows.append(row)
# # # # #     except Exception as e:
# # # # #         print(f"ERR {pid}: {e}")

# # # # # df = pd.DataFrame(rows)
# # # # # df.to_csv('results/tables/perfusion_vs_rho_clean.csv', index=False)
# # # # # print(f"Patients with valid perfusion: {len(df)}")

# # # # # # Scatter plots
# # # # # fig, axes = plt.subplots(1, 4, figsize=(16, 4))
# # # # # for ax, pk in zip(axes, perf_keys):
# # # # #     col = f'{pk}_median'
# # # # #     if col in df.columns:
# # # # #         x = df[col]
# # # # #         y = df['best_rho']
# # # # #         ax.scatter(x, y, alpha=0.7, c='steelblue')
# # # # #         ax.set_title(f'ρ vs {pk.upper()} (median in core)')
# # # # #         ax.set_xlabel(f'{pk.upper()}')
# # # # #         ax.set_ylabel('Optimal ρ')
# # # # #         if len(x) > 2:
# # # # #             r, p_val = pearsonr(x, y)
# # # # #             ax.text(0.05, 0.95, f'r={r:.2f}, p={p_val:.3f}', transform=ax.transAxes,
# # # # #                     va='top', fontsize=9, bbox=dict(facecolor='white', alpha=0.7))
# # # # # plt.tight_layout()
# # # # # plt.savefig('results/figures/rho_vs_perfusion_clean.png', dpi=150)
# # # # # plt.show()
# # # # import nibabel as nib
# # # # import numpy as np
# # # # import os

# # # # d = r'C:\Users\Hussnain\Projects\pinns\datasets\isles-2017\archive\ISLES2017_Training\training_1'
# # # # adc = nib.load(os.path.join(d, 'MR_ADC.nii')).get_fdata()
# # # # gt  = nib.load(os.path.join(d, 'OT.nii')).get_fdata()
# # # # print("ADC shape:", adc.shape, "GT shape:", gt.shape)
# # # # print("Affine ADC:\n", nib.load(os.path.join(d,'MR_ADC.nii')).affine)
# # # # print("Affine GT:\n",  nib.load(os.path.join(d,'OT.nii')).affine)
# # # # # Check if any ADC voxel > 0 overlaps with GT
# # # # core = (adc < 0.38) & (adc > 0)
# # # # print("Core voxels:", core.sum(), "GT voxels:", gt.sum())
# # # # print("Overlap voxels:", (core & (gt>0)).sum())
# # # import numpy as np
# # # import sys, os
# # # sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# # # from src.data_loader import load_isles2017_patient

# # # PATIENT_DIR = r'C:\Users\Hussnain\Projects\pinns\datasets\isles-2017\archive\ISLES2017_Training\training_1'

# # # p    = load_isles2017_patient(PATIENT_DIR, load_perfusion=True)
# # # adc  = p['adc']
# # # gt   = p['gt_mask'] > 0
# # # tmax = p.get('tmax')
# # # rcbf = p.get('rcbf')

# # # print("=== PERFUSION STATS ===")
# # # if tmax is not None:
# # #     tmax_nz = tmax[tmax > 0]
# # #     print(f"Tmax range: {tmax_nz.min():.2f} to {tmax_nz.max():.2f}")
# # #     print(f"Tmax > 6 voxels : {(tmax > 6).sum()}")
# # #     print(f"Tmax > 6 AND GT : {((tmax > 6) & gt).sum()}")

# # # if rcbf is not None:
# # #     nz = rcbf[rcbf > 0]
# # #     if len(nz) > 0:
# # #         rcbf_norm = rcbf / np.percentile(nz, 95)
# # #         print(f"rCBF norm range: {rcbf_norm[rcbf_norm>0].min():.3f} to {rcbf_norm[rcbf_norm>0].max():.3f}")
# # #         print(f"rCBF < 0.35 voxels: {(rcbf_norm < 0.35).sum()}")
# # #         print(f"rCBF < 0.35 AND GT: {((rcbf_norm < 0.35) & gt).sum()}")

# # # print("\n=== COMBINED SEED VS GT ===")
# # # for adc_t in [0.50, 0.62, 0.80]:
# # #     for tmax_t in [4.0, 6.0, 8.0]:
# # #         core     = (adc > 0) & (adc < adc_t)
# # #         penumbra = (tmax > tmax_t) if tmax is not None else np.zeros_like(adc, dtype=bool)
# # #         seed     = (core | penumbra) & (adc > 0)
# # #         inter    = (seed & gt).sum()
# # #         dice     = 2*inter / (seed.sum() + gt.sum()) if (seed.sum() + gt.sum()) > 0 else 0
# # #         print(f"  ADC<{adc_t} | Tmax>{tmax_t} | seed={seed.sum():6d} | overlap={inter:3d}/{int(gt.sum())} | dice={dice:.3f}")
# # import numpy as np
# # import sys, os
# # sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# # from src.data_loader_isles2024 import load_isles2024_patient

# # CASE_DIR = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train\derivatives\sub-stroke0001'
# # p = load_isles2024_patient(CASE_DIR, downsampling=1)  # full resolution for diagnosis
# # adc = p['adc']
# # gt  = p['gt_mask'] > 0

# # # Load rCBF from ses-01/perfusion-maps
# # import glob
# # import nibabel as nib
# # rcbf_path = glob.glob(os.path.join(CASE_DIR, 'ses-01', 'perfusion-maps', '*_cbf.nii.gz'))
# # if not rcbf_path:
# #     rcbf_path = glob.glob(os.path.join(CASE_DIR, 'ses-01', '*_cbf.nii.gz'))
# # if rcbf_path:
# #     rcbf_img = nib.load(rcbf_path[0])
# #     rcbf = rcbf_img.get_fdata(dtype=np.float32)
# #     # Normalize rCBF by contralateral mean (mask-based or simple percentile)
# #     # Use brain mask from ADC > 0 and then take median of right hemisphere as reference
# #     brain = (adc > 0)
# #     # rough contralateral: assume right hemisphere is healthy (x < middle)
# #     midline = adc.shape[0] // 2
# #     contralateral = brain & (np.arange(adc.shape[0])[:, None, None] < midline)
# #     if contralateral.sum() > 100:
# #         cbf_ref = np.median(rcbf[contralateral])
# #     else:
# #         cbf_ref = np.percentile(rcbf[brain], 50)  # fallback
# #     rcbf_rel = rcbf / cbf_ref
# #     core_seed = (rcbf_rel < 0.30) & brain
# #     print(f"rCBF reference (contralateral median): {cbf_ref:.1f}")
# #     print(f"Core seed (rCBF < 30%): {core_seed.sum()} voxels, GT voxels: {int(gt.sum())}")
# #     print(f"Overlap (core seed AND GT): {(core_seed & gt).sum()}")
# #     dice = 2 * (core_seed & gt).sum() / (core_seed.sum() + gt.sum()) if (core_seed.sum() + gt.sum()) > 0 else 0
# #     print(f"Dice (core seed vs GT): {dice:.3f}")
# # else:
# #     print("No rCBF file found")
# # diagnose_isles2024.py
# import nibabel as nib
# import numpy as np
# import os

# PATIENT_DIR = r'C:\Users\Hussnain\Projects\New folder\FKPP_POC\fisher_kpp_poc\data\train (1)\train\derivatives\sub-stroke0001'

# # Load files
# cbf  = nib.load(os.path.join(PATIENT_DIR, 'ses-01', 'perfusion-maps',
#                 'sub-stroke0001_ses-01_space-ncct_cbf.nii.gz')).get_fdata()
# tmax = nib.load(os.path.join(PATIENT_DIR, 'ses-01', 'perfusion-maps',
#                 'sub-stroke0001_ses-01_space-ncct_tmax.nii.gz')).get_fdata()
# gt   = nib.load(os.path.join(PATIENT_DIR, 'ses-02',
#                 'sub-stroke0001_ses-02_space-ncct_lesion-msk.nii.gz')).get_fdata()

# gt_bin = (gt > 0)

# print("=== SHAPES ===")
# print(f"CBF  : {cbf.shape}")
# print(f"Tmax : {tmax.shape}")
# print(f"GT   : {gt.shape}")

# print("\n=== GT STATS ===")
# print(f"GT voxels : {gt_bin.sum()}")
# print(f"GT volume : {gt_bin.sum() * np.prod(nib.load(os.path.join(PATIENT_DIR, 'ses-02', 'sub-stroke0001_ses-02_space-ncct_lesion-msk.nii.gz')).header.get_zooms()[:3]) / 1000:.1f} ml")

# print("\n=== CBF STATS ===")
# nz = cbf[cbf > 0]
# print(f"CBF range (nonzero): {nz.min():.2f} to {nz.max():.2f} | median: {np.median(nz):.2f}")
# cbf_norm = cbf / np.percentile(nz, 95)
# print(f"CBF norm range: {cbf_norm[cbf>0].min():.3f} to {cbf_norm[cbf>0].max():.3f}")

# print("\n=== TMAX STATS ===")
# nz_t = tmax[tmax > 0]
# print(f"Tmax range (nonzero): {nz_t.min():.2f} to {nz_t.max():.2f} | median: {np.median(nz_t):.2f}")

# print("\n=== SEED vs GT (CBF threshold) ===")
# for thr in [0.20, 0.25, 0.30, 0.35, 0.40]:
#     seed  = (cbf_norm < thr) & (cbf > 0)
#     inter = (seed & gt_bin).sum()
#     dice  = 2*inter / (seed.sum() + gt_bin.sum()) if (seed.sum() + gt_bin.sum()) > 0 else 0
#     print(f"  CBF_norm < {thr} | seed={seed.sum():6d} | overlap={inter}/{gt_bin.sum()} | dice={dice:.3f}")

# print("\n=== SEED vs GT (Tmax threshold) ===")
# for thr in [4.0, 6.0, 8.0, 10.0]:
#     seed  = (tmax > thr)
#     inter = (seed & gt_bin).sum()
#     dice  = 2*inter / (seed.sum() + gt_bin.sum()) if (seed.sum() + gt_bin.sum()) > 0 else 0
#     print(f"  Tmax > {thr:4.1f}  | seed={seed.sum():6d} | overlap={inter}/{gt_bin.sum()} | dice={dice:.3f}")

# print("\n=== COMBINED SEED vs GT ===")
# for cbf_t in [0.25, 0.30]:
#     for tmax_t in [6.0, 8.0]:
#         seed  = ((cbf_norm < cbf_t) | (tmax > tmax_t)) & (cbf > 0)
#         inter = (seed & gt_bin).sum()
#         dice  = 2*inter / (seed.sum() + gt_bin.sum()) if (seed.sum() + gt_bin.sum()) > 0 else 0
#         ratio = seed.sum() / gt_bin.sum() if gt_bin.sum() > 0 else 999
#         print(f"  CBF<{cbf_t} | Tmax>{tmax_t} | seed={seed.sum():6d} | "
#               f"overlap={inter}/{gt_bin.sum()} | dice={dice:.3f} | ratio={ratio:.1f}x")
"""
Decay model v2: find best Tmax threshold per patient, then simulate decay.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys, os, glob
import nibabel as nib
from scipy.ndimage import zoom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.data_loader_isles2024 import load_isles2024_patient
from src.baseline import get_brain_mask, compute_dice

CASE_DIR = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train\derivatives\sub-stroke0066'

# 1. Load patient
p = load_isles2024_patient(CASE_DIR, downsample=1)
adc = p['adc']
gt  = p['gt_mask'] > 0   # bool
brain_mask = get_brain_mask(adc).astype(bool)
target_zooms = p['zooms']

# 2. Resample perfusion maps
def load_perf_resampled(case_dir, map_name, target_shape, target_zooms):
    map_path = glob.glob(os.path.join(case_dir, 'ses-01', 'perfusion-maps', f'*_{map_name}.nii.gz'))
    if not map_path:
        map_path = glob.glob(os.path.join(case_dir, 'ses-01', f'*_{map_name}.nii.gz'))
    src_img = nib.load(map_path[0])
    src_data = src_img.get_fdata(dtype=np.float32)
    src_zooms = src_img.header.get_zooms()[:3]
    factors = tuple(s / t for s, t in zip(src_zooms, target_zooms))
    resampled = zoom(src_data, factors, order=1)
    resampled = resampled[:target_shape[0], :target_shape[1], :target_shape[2]]
    return resampled

tmax = load_perf_resampled(CASE_DIR, 'tmax', adc.shape, target_zooms)
rcbf = load_perf_resampled(CASE_DIR, 'cbf',  adc.shape, target_zooms)

# 3. Find best Tmax threshold (maximise Dice between seed and GT)
print("=== TMAX THRESHOLD SWEEP ===")
best_thr = None
best_dice = -1
for thr in [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]:
    seed = ((tmax > thr) & brain_mask)
    dice = compute_dice(seed, gt)
    print(f"  Tmax>{thr}: seed={seed.sum():6d}  overlap={(seed & gt).sum():5d}/{gt.sum():5d}  dice={dice:.4f}")
    if dice > best_dice:
        best_dice = dice
        best_thr = thr

print(f"\nBest Tmax threshold: {best_thr} (Dice={best_dice:.4f})")

# 4. Build u0 with best threshold
u0 = ((tmax > best_thr) & brain_mask).astype(np.float32)
gt = gt.astype(bool)

# 5. Recovery rate alpha(x) from relative CBF
midline = adc.shape[0] // 2
contra = brain_mask & (np.arange(adc.shape[0])[:, None, None] < midline)
cbf_ref = np.median(rcbf[contra]) if contra.sum() > 100 else np.median(rcbf[brain_mask])
cbf_rel = rcbf / (cbf_ref + 1e-6)
# Make alpha much weaker to avoid over-shrinking
alpha = np.where(cbf_rel > 0.3, 0.01 * (cbf_rel - 0.3), 0.0)   # NOTE: reduced from 0.1 to 0.01
alpha[~brain_mask] = 0.0

# 6. Simulate decay
dt = 0.1
T_days = 90
n_steps = int(T_days / dt)
u = u0.copy()
snapshots = {0.0: u.copy()}
for step in range(1, n_steps + 1):
    t = step * dt
    u = u - dt * alpha * u
    u = np.clip(u, 0, 1) * brain_mask
    if step % (n_steps // 4) == 0 or step == n_steps:
        snapshots[t] = u.copy()

# 7. Dice score
final_binary = (u >= 0.5)
final_dice = compute_dice(final_binary, gt)
print(f"Seed (Tmax>{best_thr}): {u0.sum():.0f} voxels, GT: {gt.sum():.0f} voxels")
print(f"Final predicted lesion voxels: {final_binary.sum():.0f}, Dice: {final_dice:.4f}")

# 8. Evolution figure (fixed key access)
slice_idx = int(np.argmax(gt.sum(axis=(0, 1))))
fig, axes = plt.subplots(1, 5, figsize=(20, 4))
times_to_show = [0.0, 30.0, 60.0, 90.0]
for col, t_val in enumerate(times_to_show):
    axes[col].imshow(adc[:, :, slice_idx].T, cmap='gray', origin='lower')
    if t_val == 0.0:
        u_slice = u0[:, :, slice_idx]
    else:
        # find nearest snapshot time
        nearest_t = min(snapshots.keys(), key=lambda x: abs(x - t_val))
        u_slice = snapshots[nearest_t][:, :, slice_idx]
    axes[col].imshow(u_slice.T, cmap='hot', alpha=0.5, origin='lower', vmin=0, vmax=1)
    axes[col].set_title(f't={int(t_val)}d')
    axes[col].axis('off')
axes[4].imshow(adc[:, :, slice_idx].T, cmap='gray', origin='lower')
axes[4].imshow(gt[:, :, slice_idx].T, cmap='Blues', alpha=0.5, origin='lower')
axes[4].set_title('GT')
axes[4].axis('off')
plt.suptitle(f'Decay Model (Tmax>{best_thr}) — Dice={final_dice:.3f}', fontsize=14)
plt.tight_layout()
plt.savefig('results/figures/decay_model_v2.png', dpi=150)
print("Saved evolution figure.")
