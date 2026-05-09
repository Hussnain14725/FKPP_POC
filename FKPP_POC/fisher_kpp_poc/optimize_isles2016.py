import os, sys, time
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.data_loader_isles2016 import load_isles2016_patient, get_all_training_dirs
from src.baseline import get_acute_core_mask, get_brain_mask, compute_dice
from src.diffusion_tensor import compute_isotropic_tensor
from src.solver import run_fisher_kpp, binarize

# GPU will be used automatically if CuPy is available in run_fisher_kpp

TRAINING_DIR = r'C:\Users\Hussnain\Projects\New folder\FKPP_POC\fisher_kpp_poc\data\ISLES2016_Training_CoRegistered\TrainingV3_CoRegistered'
ADC_THRESHOLD = 0.38
D_ISO_VAL = 0.5
T_DAYS = 90.0
PRED_THRESH = 0.5
RHOS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]

patient_dirs = get_all_training_dirs(TRAINING_DIR)
rows = []

for patient_dir in tqdm(patient_dirs, desc='ISLES2016 GPUKPP'):
    pid = os.path.basename(patient_dir)
    try:
        p = load_isles2016_patient(patient_dir)
        adc = p['adc']
        gt = (p['gt_mask'] > 0).astype(bool)
        dx = float(p['zooms'][0])
        brain = get_brain_mask(adc).astype(bool)
        u0 = get_acute_core_mask(adc, ADC_THRESHOLD)

        baseline_dice = compute_dice(u0.astype(bool), gt)

        D_iso = compute_isotropic_tensor(adc.shape, D_ISO_VAL)

        best_rho, best_dice = None, -1.0
        for rho in RHOS:
            u_pred, _ = run_fisher_kpp(u0, D_iso, rho, brain,
                                       T_days=T_DAYS, dx=dx, verbose=False)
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
        tqdm.write(f'{pid}: base={baseline_dice:.3f} -> best ρ={best_rho}, dice={best_dice:.3f}')
    except Exception as e:
        tqdm.write(f'ERROR {pid}: {e}')

df = pd.DataFrame(rows)
df['improvement'] = df['best_dice'] - df['baseline_dice']
os.makedirs('results/tables', exist_ok=True)
df.to_csv('results/tables/rho_optimized_isles2016_gpu.csv', index=False)

print("\n==========================================")
print("ISLES 2016 FISHER-KPP (GPU) RESULTS")
print("==========================================")
print(f"Patients: {len(df)}")
print(f"Mean baseline Dice: {df['baseline_dice'].mean():.3f}")
print(f"Mean optimized Dice: {df['best_dice'].mean():.3f}")
print(f"Mean improvement:    {df['improvement'].mean():.3f}")
print(f"Number improved:     {(df['improvement']>0).sum()} / {len(df)}")
print(df['best_rho'].value_counts().sort_index())
