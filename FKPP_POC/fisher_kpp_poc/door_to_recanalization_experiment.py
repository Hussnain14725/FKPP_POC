# """
# Door-to-recanalization experiment for ISLES 2024.
# Uses the clinical Excel files to set the simulation window correctly.
# """

# import os, sys, glob, time
# import numpy as np
# import pandas as pd
# from tqdm import tqdm
# import nibabel as nib
# from scipy.ndimage import zoom

# sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# from src.data_loader_isles2024 import load_isles2024_patient, get_all_isles2024_dirs
# from src.baseline               import get_brain_mask, compute_dice
# from src.diffusion_tensor       import compute_isotropic_tensor
# from src.solver                 import run_fisher_kpp, binarize

# # ---------- CONFIG ----------
# BASE_DIR      = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train\derivatives'
# RESULTS_CSV   = 'results/tables/fisher_kpp_isles2024.csv'      # your best run so far (Tmax fallback)
# RHO_CANDIDATES = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
# D_ISO         = 0.5
# DOWNSAMPLE    = 4
# PRED_THRESH   = 0.5

# # ---------- Helper: resample perfusion maps ----------
# def load_perf_resampled(case_dir, map_name, target_shape, target_zooms):
#     path = glob.glob(os.path.join(case_dir, 'ses-01', 'perfusion-maps', f'*_{map_name}.nii.gz'))
#     if not path:
#         path = glob.glob(os.path.join(case_dir, 'ses-01', f'*_{map_name}.nii.gz'))
#     if not path:
#         raise FileNotFoundError(f"No {map_name} file in {case_dir}/ses-01/")
#     src = nib.load(path[0])
#     data = src.get_fdata(dtype=np.float32)
#     src_zooms = src.header.get_zooms()[:3]
#     factors = tuple(s/t for s,t in zip(src_zooms, target_zooms))
#     resampled = zoom(data, factors, order=1)
#     return resampled[:target_shape[0], :target_shape[1], :target_shape[2]]

# # ---------- Load previous Fisher-KPP results ----------
# df_old = pd.read_csv(RESULTS_CSV)
# # Remove degenerate cases (empty GT, Dice 1.0 artificially)
# df_old = df_old[~((df_old['baseline_dice'] == 0.0) & (df_old['best_dice'] == 1.0))].copy()

# # Identify patients with a good ADC seed (baseline > 0.01 and best > 0.3)
# good_patients = df_old[(df_old['baseline_dice'] > 0.01) & (df_old['best_dice'] > 0.3)]
# print(f"Good patients (ADC seed, best Dice > 0.3): {len(good_patients)}")
# print(good_patients['patient_id'].tolist())

# # ---------- Process each good patient ----------
# rows_new = []
# for _, row in tqdm(good_patients.iterrows(), total=len(good_patients), desc='Door-to-recan'):
#     pid = row['patient_id']
#     case_dir = os.path.join(BASE_DIR, pid)

#     try:
#                 # 1. Read door-to-recanalization time from Excel
#         pheno_dir = case_dir.replace('derivatives', 'phenotype')
#         xlsx_path = glob.glob(os.path.join(pheno_dir, 'ses-01', '*_demographic_baseline.xlsx'))[0]
#         clinical = pd.read_excel(xlsx_path)
#         time_val = clinical['Door to recanalization'].iloc[0]

#         # Parse time value: can be string "HH:MM:SS", float hours, or NaN
#         if pd.isna(time_val):
#             raise ValueError("Door to recanalization is missing")
#         if isinstance(time_val, str):
#             parts = time_val.split(':')
#             hours = float(parts[0]) + float(parts[1])/60 + float(parts[2])/3600
#         else:
#             # Assume it's already a float representing hours
#             hours = float(time_val)
#         T_days = hours / 24.0

#         # 2. Load patient (ADC, GT, perfusion)
#         p = load_isles2024_patient(case_dir, downsample=DOWNSAMPLE)
#         adc = p['adc']
#         gt = (p['gt_mask'] > 0).astype(np.uint8)
#         brain = get_brain_mask(adc).astype(bool)
#         zooms = p['zooms']
#         dx = float(zooms[0])

#         # 3. Build the same seed as in the original run (ADC core, or Tmax fallback)
#         #    We'll replicate the seed logic from run_isles2024.py.
#         u0_adc = None
#         for thr in [0.38, 0.45, 0.50, 0.55, 0.62]:
#             core = (adc > 0) & (adc < thr)
#             if 50 <= core.sum() <= 0.20 * brain.sum():
#                 u0_adc = core.astype(np.float32)
#                 break
#         if u0_adc is None or u0_adc.sum() == 0:
#             # fallback to Tmax > 6
#             tmax = load_perf_resampled(case_dir, 'tmax', adc.shape, zooms)
#             u0 = ((tmax > 6) & brain).astype(np.float32)
#         else:
#             u0 = u0_adc

#         baseline_dice = compute_dice(u0.astype(bool), gt.astype(bool))

#         # 4. Run Fisher-KPP with the corrected time window
#         D_iso = compute_isotropic_tensor(adc.shape, D_ISO)
#         best_rho = None
#         best_dice = -1.0
#         for rho in RHO_CANDIDATES:
#             u_pred, _ = run_fisher_kpp(
#                 u0, D_iso, rho, brain,
#                 T_days=T_days, dx=dx,
#                 snapshot_days=[T_days], verbose=False
#             )
#             pred = binarize(u_pred, PRED_THRESH)
#             dice = compute_dice(pred.astype(bool), gt.astype(bool))
#             if dice > best_dice:
#                 best_dice = dice
#                 best_rho = rho

#         rows_new.append({
#             'patient_id': pid,
#             'door_to_recan_days': round(T_days, 3),
#             'baseline_dice': baseline_dice,
#             'best_rho': best_rho,
#             'best_dice_corrected': best_dice,
#             'best_dice_old_90d': row['best_dice'],
#             'improvement_over_90d': best_dice - row['best_dice'],
#         })

#         tqdm.write(f"{pid}: T={T_days:.3f}d | old={row['best_dice']:.3f} → new={best_dice:.3f} (ρ={best_rho})")

#     except Exception as e:
#         tqdm.write(f"ERROR {pid}: {e}")

# # ---------- Save and show results ----------
# df_new = pd.DataFrame(rows_new)
# df_new.to_csv('results/tables/door_to_recan_experiment.csv', index=False)

# print("\n===== COMPARISON =====")
# print(df_new[['patient_id', 'door_to_recan_days', 'best_dice_old_90d', 'best_dice_corrected', 'improvement_over_90d']])
# print(f"\nMean old Dice (90d)  : {df_new['best_dice_old_90d'].mean():.3f}")
# print(f"Mean new Dice (corr) : {df_new['best_dice_corrected'].mean():.3f}")
# print(f"Mean improvement     : {df_new['improvement_over_90d'].mean():.3f}")

import pandas as pd
import glob, os

BASE = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train'

# Check three good patients that failed parsing
for pid in ['sub-stroke0070', 'sub-stroke0158', 'sub-stroke0166']:
    paths = glob.glob(f'{BASE}/phenotype/{pid}/ses-01/*.xlsx')
    if not paths:
        paths = glob.glob(f'{BASE}/phenotype/{pid}/**/*.xlsx', recursive=True)
    if not paths:
        paths = glob.glob(f'{BASE}/phenotype/{pid}/**/*.csv', recursive=True)
    
    print(f"\n{pid}:")
    print(f"  Files found: {paths}")
    if paths:
        df = pd.read_excel(paths[0]) if paths[0].endswith('xlsx') else pd.read_csv(paths[0])
        print(f"  Columns: {df.columns.tolist()}")
        # Show all time-related columns
        time_cols = [c for c in df.columns if any(w in c.lower() 
                     for w in ['door', 'time', 'recan', 'tici', 'onset'])]
        print(f"  Time columns: {time_cols}")
        print(df[time_cols].to_string())
