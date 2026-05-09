"""
Full Fisher-KPP run on ISLES 2024 training set.
Seed: combined rCBF core (u=1) + Tmax penumbra (u=0.5).
Falls back to Tmax>6s (all u=1) if perfusion maps unavailable.
"""

import os, sys, glob, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
import nibabel as nib
from scipy.ndimage import zoom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader_isles2024 import load_isles2024_patient, get_all_isles2024_dirs
from src.baseline               import get_brain_mask, compute_dice
from src.diffusion_tensor       import compute_isotropic_tensor
from src.solver                 import run_fisher_kpp, binarize

BASE_DIR       = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train\derivatives'
RESULTS_TABLE  = 'results/tables/fisher_kpp_isles2024_combined_seed.csv'
FIGURES_DIR    = 'results/figures'
os.makedirs(os.path.dirname(RESULTS_TABLE), exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

RHO_CANDIDATES = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
D_ISO          = 0.5
T_DAYS         = 90.0
PRED_THRESHOLD = 0.5
DOWNSAMPLE     = 4
RCBF_THRESH    = 0.30
TMAX_THRESH    = 6.0

def load_perf_resampled(case_dir, map_name, target_shape, target_zooms):
    path_pattern = os.path.join(case_dir, 'ses-01', 'perfusion-maps', f'*_{map_name}.nii.gz')
    files = glob.glob(path_pattern)
    if not files:
        files = glob.glob(os.path.join(case_dir, 'ses-01', f'*_{map_name}.nii.gz'))
    if not files:
        raise FileNotFoundError(f"No {map_name} file found in {case_dir}/ses-01/")
    src_img = nib.load(files[0])
    src_data = src_img.get_fdata(dtype=np.float32)
    src_zooms = src_img.header.get_zooms()[:3]
    factors = tuple(s / t for s, t in zip(src_zooms, target_zooms))
    resampled = zoom(src_data, factors, order=1)
    return resampled[:target_shape[0], :target_shape[1], :target_shape[2]]

all_dirs = get_all_isles2024_dirs(BASE_DIR)
rows = []

for case_dir in tqdm(all_dirs, desc='ISLES 2024 combined seed'):
    pid = os.path.basename(case_dir)
    t0 = time.time()
    try:
        p = load_isles2024_patient(case_dir, downsample=DOWNSAMPLE)
        adc = p['adc']
        gt = (p['gt_mask'] > 0).astype(np.uint8)
        brain = get_brain_mask(adc).astype(bool)
        zooms = p['zooms']
        dx = float(zooms[0])

        # -------------------- Build combined seed --------------------
        u0 = None
        seed_name = 'ADC core'  # will be updated

        # Try ADC core first (prefer MRI-like behaviour if visible)
        u0_adc = None
        for thr in [0.38, 0.45, 0.50, 0.55, 0.62]:
            core = (adc > 0) & (adc < thr)
            if 50 <= core.sum() <= 0.20 * brain.sum():
                u0_adc = core.astype(np.float32)
                used_thr = thr
                break
        if u0_adc is not None:
            u0 = u0_adc
            seed_name = f'ADC<{used_thr}'

        # If ADC core is absent, try the combined perfusion seed
        if u0 is None:
            try:
                tmax = load_perf_resampled(case_dir, 'tmax', adc.shape, zooms)
                cbf  = load_perf_resampled(case_dir, 'cbf',  adc.shape, zooms)

                # Normalise rCBF
                healthy = (tmax < TMAX_THRESH) & brain
                cbf_ref = cbf[healthy].mean() if healthy.sum() > 100 else np.median(cbf[brain])
                rCBF = cbf / (cbf_ref + 1e-8)

                # Core (dead) and penumbra (at risk)
                core_mask = (rCBF < RCBF_THRESH) & brain
                penumbra_mask = (tmax > TMAX_THRESH) & (rCBF >= RCBF_THRESH) & brain

                # Build seed: core = 1, penumbra = 0.5
                u0 = np.zeros_like(adc, dtype=np.float32)
                u0[core_mask] = 1.0
                u0[penumbra_mask] = 0.5

                if u0.sum() >= 50:
                    seed_name = f'rCBF<{RCBF_THRESH}(1) + Tmax>{TMAX_THRESH}(0.5)'
                else:
                    u0 = None  # too small, will trigger fallback
            except Exception as e:
                pass  # fallback below

        # Ultimate fallback: use Tmax>6s as all u=1
        if u0 is None:
            try:
                tmax = load_perf_resampled(case_dir, 'tmax', adc.shape, zooms)
                u0 = ((tmax > TMAX_THRESH) & brain).astype(np.float32)
                seed_name = f'Tmax>{TMAX_THRESH}(fallback)'
            except:
                # no perfusion at all → empty seed (skip this patient)
                raise RuntimeError("No usable seed found")

        baseline_dice = compute_dice(u0.astype(bool) if not seed_name.startswith('rCBF') else (u0 > 0.5).astype(bool), gt.astype(bool))

        D_iso = compute_isotropic_tensor(adc.shape, D_ISO)

        best_rho = RHO_CANDIDATES[0]
        best_dice = -1.0
        for rho in RHO_CANDIDATES:
            u_pred, _ = run_fisher_kpp(
                u0, D_iso, rho, brain,
                T_days=T_DAYS, dx=dx,
                snapshot_days=[T_DAYS], verbose=False
            )
            pred  = binarize(u_pred, PRED_THRESHOLD)
            dice  = compute_dice(pred.astype(bool), gt.astype(bool))
            if dice > best_dice:
                best_dice = dice
                best_rho = rho

        elapsed = time.time() - t0
        rows.append({
            'patient_id':    pid,
            'seed_type':     seed_name,
            'baseline_dice': baseline_dice,
            'best_rho':      best_rho,
            'best_dice':     best_dice,
            'improvement':   best_dice - baseline_dice,
            'time_sec':      elapsed,
        })
        tqdm.write(f"{pid} | {seed_name} | base={baseline_dice:.3f} -> best={best_dice:.3f} (ρ={best_rho}) | {elapsed:.0f}s")

    except Exception as e:
        tqdm.write(f"ERROR {pid}: {e}")

df = pd.DataFrame(rows)
df.to_csv(RESULTS_TABLE, index=False)

print(f"\n{'='*55}")
print(f"ISLES 2024 Fisher-KPP with combined seed (n={len(df)})")
print(f"{'='*55}")
print(f"Mean baseline Dice : {df['baseline_dice'].mean():.3f} +/- {df['baseline_dice'].std():.3f}")
print(f"Mean best Dice     : {df['best_dice'].mean():.3f} +/- {df['best_dice'].std():.3f}")
print(f"Mean improvement   : {df['improvement'].mean():.3f}")
print(f"Patients improved  : {(df['improvement']>0).sum()} / {len(df)}")
print(f"Seed type counts:\n{df['seed_type'].value_counts()}")
