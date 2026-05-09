import os, sys, time
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.data_loader_isles2024 import load_isles2024_patient, get_all_isles2024_dirs
from src.baseline import get_acute_core_mask, get_brain_mask
from src.diffusion_tensor import compute_isotropic_tensor
from src.solver import run_fisher_kpp, binarize
from src.evaluation import evaluate

TRAINING_DIR = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train\derivatives'
ADC_THRESHOLD = 0.38
RHO = 0.1
D_ISO_VAL = 0.5
T_DAYS = 90.0
PRED_THRESHOLD = 0.5

case_dirs = get_all_isles2024_dirs(TRAINING_DIR)
rows = []

for case_dir in tqdm(case_dirs, desc='ISLES2024 fixed rho'):
    pid = os.path.basename(case_dir)
    try:
        p = load_isles2024_patient(case_dir)
        adc = p['adc']
        gt = p['gt_mask']
        zooms = p['zooms']
        dx = float(zooms[0])
        brain = get_brain_mask(adc)
        u0 = get_acute_core_mask(adc, ADC_THRESHOLD)

        # baseline
        m_base = evaluate(u0.astype(np.uint8), gt.astype(np.uint8), zooms)

        # isotropic FKPP
        D_iso = compute_isotropic_tensor(adc.shape, D_ISO_VAL)
        u_pred, _ = run_fisher_kpp(u0, D_iso, RHO, brain, T_days=T_DAYS, dx=dx, verbose=False)
        m_iso = evaluate(binarize(u_pred, PRED_THRESHOLD), gt.astype(np.uint8), zooms)

        rows.append({
            'patient_id': pid,
            'baseline_dice': m_base['dice'],
            'iso_dice': m_iso['dice'],
            'baseline_volerr': m_base['vol_error_ml'],
            'iso_volerr': m_iso['vol_error_ml'],
            'gt_vol_ml': m_base['gt_vol_ml'],
            'baseline_hd95': m_base['hausdorff95_mm'],
            'iso_hd95': m_iso['hausdorff95_mm'],
        })
    except Exception as e:
        print(f"ERROR {pid}: {e}")

df = pd.DataFrame(rows)
df.to_csv('results/tables/results_fixed_rho_2024.csv', index=False)
print(f"Mean baseline Dice: {df['baseline_dice'].mean():.3f}")
print(f"Mean fixed rho Dice: {df['iso_dice'].mean():.3f}")
