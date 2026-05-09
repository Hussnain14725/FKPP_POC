"""
ISLES 2016 – Fisher-KPP with spatially variable isotropic D.
D(x) = k * ADC(x) / median(ADC_brain)
Joint optimisation of rho and k.
"""

import os, sys, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader_isles2016 import load_isles2016_patient, get_all_isles2016_dirs
from src.baseline import get_acute_core_mask, get_brain_mask, compute_dice
from src.solver import run_fisher_kpp, binarize

# ---- CONFIG ----
BASE_DIR       = r'C:\Users\Hussnain\Projects\New folder\FKPP_POC\fisher_kpp_poc\data\ISLES2016_Training_CoRegistered\TrainingV3_CoRegistered'
RESULTS_TABLE  = 'results/tables/fisher_kpp_isles2016_varD.csv'
FIG_DIR        = 'results/figures'
os.makedirs(os.path.dirname(RESULTS_TABLE), exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

RHO_CANDIDATES = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
K_CANDIDATES   = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]   # initially broad
T_DAYS         = 90.0
PRED_THRESH    = 0.5

# ---- Helper to build variable D tensor ----
def make_variable_D_tensor(adc, brain_mask, k):
    """Return dict with Dxx=Dyy=Dzz = k * adc_norm, off-diags zero."""
    med = np.median(adc[brain_mask])
    if med < 1e-10:
        med = 1.0       # fallback
    adc_norm = adc / med
    D_field = k * adc_norm
    zeros = np.zeros_like(D_field, dtype=np.float32)
    return {
        'Dxx': D_field.astype(np.float32),
        'Dxy': zeros,
        'Dxz': zeros,
        'Dyy': D_field.astype(np.float32),
        'Dyz': zeros,
        'Dzz': D_field.astype(np.float32)
    }

# ---- Main loop ----
patient_dirs = get_all_isles2016_dirs(BASE_DIR)
rows = []

for patient_dir in tqdm(patient_dirs, desc='ISLES2016 varD'):
    pid = os.path.basename(patient_dir)
    t0 = time.time()
    try:
        p = load_isles2016_patient(patient_dir)
        adc = p['adc']
        gt = (p['gt_mask'] > 0).astype(np.uint8)
        brain = get_brain_mask(adc).astype(bool)
        zooms = p['zooms']
        dx = float(zooms[0])

        # Acute core seed (same as original run)
        u0 = None
        used_thr = 0.38
        for thr in [0.38, 0.45, 0.50, 0.55, 0.62]:
            core = get_acute_core_mask(adc, thr).astype(bool)
            if 50 <= core.sum() <= 0.20 * brain.sum():
                u0 = core.astype(np.float32)
                used_thr = thr
                break
        if u0 is None or u0.sum() == 0:
            u0 = get_acute_core_mask(adc, 0.62).astype(np.float32)
            used_thr = 0.62

        baseline_dice = compute_dice(u0.astype(bool), gt.astype(bool))

        best_rho = None
        best_k   = None
        best_dice = -1.0

        for k in K_CANDIDATES:
            D_var = make_variable_D_tensor(adc, brain, k)
            for rho in RHO_CANDIDATES:
                u_pred, _ = run_fisher_kpp(
                    u0, D_var, rho, brain,
                    T_days=T_DAYS, dx=dx,
                    snapshot_days=[T_DAYS], verbose=False
                )
                pred = binarize(u_pred, PRED_THRESH)
                dice = compute_dice(pred.astype(bool), gt.astype(bool))
                if dice > best_dice:
                    best_dice = dice
                    best_rho = rho
                    best_k   = k

        elapsed = time.time() - t0
        rows.append({
            'patient_id':    pid,
            'adc_threshold': used_thr,
            'baseline_dice': baseline_dice,
            'best_rho':      best_rho,
            'best_k':        best_k,
            'best_dice':     best_dice,
            'improvement':   best_dice - baseline_dice,
            'time_sec':      elapsed,
        })
        tqdm.write(f"{pid} | thr={used_thr} | base={baseline_dice:.3f} -> best ρ={best_rho}, k={best_k}, dice={best_dice:.3f} | {elapsed:.0f}s")

    except Exception as e:
        tqdm.write(f"ERROR {pid}: {e}")

# ---- Save and summarise ----
df = pd.DataFrame(rows)
df.to_csv(RESULTS_TABLE, index=False)

print(f"\n{'='*55}")
print(f"ISLES 2016 with variable D (n={len(df)})")
print(f"{'='*55}")
print(f"Mean baseline Dice : {df['baseline_dice'].mean():.3f} +/- {df['baseline_dice'].std():.3f}")
print(f"Mean best Dice     : {df['best_dice'].mean():.3f} +/- {df['best_dice'].std():.3f}")
print(f"Mean improvement   : {df['improvement'].mean():.3f}")
print(f"Patients improved  : {(df['improvement']>0).sum()} / {len(df)}")
print(f"Saved: {RESULTS_TABLE}")
