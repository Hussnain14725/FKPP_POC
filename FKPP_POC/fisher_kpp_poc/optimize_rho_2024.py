import os, sys
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.data_loader_isles2024 import load_isles2024_patient, get_all_isles2024_dirs
from src.baseline import get_acute_core_mask, get_brain_mask, compute_dice
from src.diffusion_tensor import compute_isotropic_tensor
from src.solver import run_fisher_kpp, binarize

TRAINING_DIR = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train\derivatives'
ADC_THRESHOLD = 0.38
D_ISO_VAL     = 0.5
T_DAYS        = 90.0
PRED_THRESH   = 0.5
DOWNSAMPLE    = 4      # 4x smaller in-plane -> ~16x fewer voxels, 10-20 sec per patient

RHOS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]

all_dirs = get_all_isles2024_dirs(TRAINING_DIR)
rows = []

for case_dir in tqdm(all_dirs, desc='ISLES2024 rho sweep'):
    pid = os.path.basename(case_dir)
    try:
        p = load_isles2024_patient(case_dir, downsample=DOWNSAMPLE)
        adc = p['adc']
        gt  = p['gt_mask']
        dx  = float(p['zooms'][0])
        brain = get_brain_mask(adc)
        u0 = get_acute_core_mask(adc, ADC_THRESHOLD)
        baseline_dice = compute_dice(u0, gt)

        D_iso = compute_isotropic_tensor(adc.shape, D_ISO_VAL)

        best_rho, best_dice = None, -1.0
        for rho in RHOS:
            u_pred, _ = run_fisher_kpp(u0, D_iso, rho, brain,
                                       T_days=T_DAYS, dx=dx,
                                       verbose=False)
            dice = compute_dice(binarize(u_pred, PRED_THRESH), gt)
            if dice > best_dice:
                best_dice = dice
                best_rho = rho

        rows.append({
            'patient_id': pid,
            'baseline_dice': baseline_dice,
            'best_rho': best_rho,
            'best_dice': best_dice,
        })
        tqdm.write(f'{pid}: base={baseline_dice:.3f} -> best rho={best_rho}, dice={best_dice:.3f}')
    except Exception as e:
        tqdm.write(f'ERROR {pid}: {e}')

df = pd.DataFrame(rows)
df['improvement'] = df['best_dice'] - df['baseline_dice']
os.makedirs('results/tables', exist_ok=True)
df.to_csv('results/tables/rho_optimized_2024.csv', index=False)

print("\n==========================================")
print("RHO OPTIMIZATION RESULTS - ISLES2024 (downsampled)")
print("==========================================")
print(f"Patients: {len(df)}")
print(f"Mean baseline Dice: {df['baseline_dice'].mean():.3f}")
print(f"Mean optimized Dice: {df['best_dice'].mean():.3f}")
print(f"Mean improvement: {df['improvement'].mean():.3f}")
print(f"Number improved: {(df['improvement']>0).sum()} / {len(df)}")
print(df['best_rho'].value_counts().sort_index())
