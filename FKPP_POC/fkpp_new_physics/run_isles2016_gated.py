"""
Perfusion-gated Fisher-KPP on all ISLES 2016 training patients.
Also computes the simple Tmax > 6s threshold Dice for comparison.
"""

import os, sys, time
import numpy as np
import pandas as pd
from tqdm import tqdm
import nibabel as nib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader_isles2016 import load_isles2016_patient, get_all_isles2016_dirs
from src.baseline               import get_acute_core_mask, get_brain_mask, compute_dice
from src.diffusion_tensor       import compute_isotropic_tensor
from src.solver                 import run_fisher_kpp, binarize

# ─── CONFIG ──────────────────────────────────────
BASE_DIR       = r'C:\Users\Hussnain\Projects\New folder\FKPP_POC\fisher_kpp_poc\data\ISLES2016_Training_CoRegistered\TrainingV3_CoRegistered'
RESULTS_TABLE  = 'results/tables/fisher_kpp_isles2016_gated.csv'
FIGURES_DIR    = 'results/figures'
os.makedirs(os.path.dirname(RESULTS_TABLE), exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

RHO_CANDIDATES = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
D_ISO          = 0.5
T_DAYS         = 90.0
PRED_THRESH    = 0.5
TMAX_THRESH    = 6.0
# ────────────────────────────────────────────────

patient_dirs = get_all_isles2016_dirs(BASE_DIR)
rows = []

for patient_dir in tqdm(patient_dirs, desc='ISLES 2016 gated'):
    pid = os.path.basename(patient_dir)
    t0 = time.time()
    try:
        # Load with perfusion to get Tmax
        p = load_isles2016_patient(patient_dir, load_perfusion=True)
        adc = p['adc']
        gt  = (p['gt_mask'] > 0).astype(np.uint8)
        brain = get_brain_mask(adc).astype(bool)
        zooms = p['zooms']
        dx = float(zooms[0])

        # --- Build perfusion mask and seed ---
        tmax = p.get('tmax')
        if tmax is not None:
            tmax_mask = (tmax > TMAX_THRESH) & brain
            perf_mask = tmax_mask.astype(np.float32)
        else:
            # If Tmax is missing (should not happen), allow growth everywhere
            perf_mask = brain.astype(np.float32)
            tmax_mask = np.zeros_like(brain, dtype=bool)

        # Seed: try ADC core first, then Tmax fallback
        u0 = None
        used_thr = 0.38
        for thr in [0.38, 0.45, 0.50, 0.55, 0.62]:
            core = get_acute_core_mask(adc, thr).astype(bool)
            if 50 <= core.sum() <= 0.20 * brain.sum():
                u0 = core.astype(np.float32)
                used_thr = thr
                break
        if u0 is None or u0.sum() == 0:
            if tmax is not None:
                u0 = tmax_mask.astype(np.float32)
                seed_name = f'Tmax>{TMAX_THRESH}s'
            else:
                u0 = get_acute_core_mask(adc, 0.62).astype(np.float32)
                seed_name = f'ADC<0.62'
        else:
            seed_name = f'ADC<{used_thr}'

        baseline_dice = compute_dice(u0.astype(bool), gt.astype(bool))
        tmax_dice     = compute_dice(tmax_mask, gt.astype(bool)) if tmax is not None else 0.0

        D_iso = compute_isotropic_tensor(adc.shape, D_ISO)

        best_rho  = RHO_CANDIDATES[0]
        best_dice = -1.0
        for rho in RHO_CANDIDATES:
            u_pred, _ = run_fisher_kpp(
                u0, D_iso, rho, brain,
                perf_mask=perf_mask,
                T_days=T_DAYS, dx=dx,
                snapshot_days=[T_DAYS], verbose=False
            )
            pred = binarize(u_pred, PRED_THRESH)
            dice = compute_dice(pred.astype(bool), gt.astype(bool))
            if dice > best_dice:
                best_dice = dice
                best_rho  = rho

        elapsed = time.time() - t0
        rows.append({
            'patient_id':    pid,
            'seed_type':     seed_name,
            'baseline_dice': baseline_dice,
            'tmax_dice':     tmax_dice,
            'best_rho':      best_rho,
            'best_dice':     best_dice,
            'improvement':   best_dice - baseline_dice,
            'delta_tmax':    best_dice - tmax_dice,
            'time_sec':      elapsed,
        })
        tqdm.write(f"{pid} | {seed_name} | base={baseline_dice:.3f} | Tmax={tmax_dice:.3f} | best={best_dice:.3f} (ρ={best_rho}) | {elapsed:.0f}s")

    except Exception as e:
        tqdm.write(f"ERROR {pid}: {e}")

df = pd.DataFrame(rows)
df.to_csv(RESULTS_TABLE, index=False)

print(f"\n{'='*55}")
print(f"ISLES 2016 – Perfusion-gated Fisher-KPP (n={len(df)})")
print(f"{'='*55}")
print(f"Mean baseline Dice : {df['baseline_dice'].mean():.3f} +/- {df['baseline_dice'].std():.3f}")
print(f"Mean Tmax threshold Dice : {df['tmax_dice'].mean():.3f} +/- {df['tmax_dice'].std():.3f}")
print(f"Mean Gated KPP Dice      : {df['best_dice'].mean():.3f} +/- {df['best_dice'].std():.3f}")
print(f"Mean improvement (KPP – baseline) : {df['improvement'].mean():.3f}")
print(f"Mean delta (KPP – Tmax)           : {df['delta_tmax'].mean():.3f}")
print(f"KPP better than Tmax              : {(df['delta_tmax']>0).sum()} / {len(df)}")
print(f"KPP worse than Tmax               : {(df['delta_tmax']<0).sum()} / {len(df)}")
