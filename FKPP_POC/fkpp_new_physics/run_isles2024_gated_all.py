"""
Full ISLES 2024 sweep with perfusion-gated Fisher-KPP.
Uses corrected resampling to enforce exact shape match.
"""
import os, sys, glob, time
import numpy as np
import pandas as pd
from tqdm import tqdm
import nibabel as nib
from scipy.ndimage import zoom
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.data_loader_isles2024 import load_isles2024_patient, get_all_isles2024_dirs
from src.baseline               import get_brain_mask, compute_dice
from src.diffusion_tensor       import compute_isotropic_tensor
from src.solver                 import run_fisher_kpp, binarize

# ─── CONFIG ──────────────────────────────────────────────
BASE_DIR       = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train\derivatives'
RESULTS_TABLE  = 'results/tables/fisher_kpp_isles2024_gated_all.csv'
FIGURES_DIR    = 'results/figures'
os.makedirs(os.path.dirname(RESULTS_TABLE), exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

RHO_CANDIDATES = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
D_ISO          = 0.5
T_DAYS         = 90.0
PRED_THRESH    = 0.5
DOWNSAMPLE     = 4
TMAX_THRESH    = 6.0
# ─────────────────────────────────────────────────────────

def load_perf_map(case_dir, map_name, target_shape, target_zooms):
    paths = glob.glob(os.path.join(case_dir, 'ses-01', 'perfusion-maps', f'*_{map_name}.nii.gz'))
    if not paths:
        paths = glob.glob(os.path.join(case_dir, 'ses-01', f'*_{map_name}.nii.gz'))
    if not paths:
        raise FileNotFoundError(f"No {map_name} in {case_dir}/ses-01/")
    src = nib.load(paths[0])
    data = src.get_fdata(dtype=np.float32)
    src_zooms = src.header.get_zooms()[:3]
    factors = tuple(s / t for s, t in zip(src_zooms, target_zooms))
    resampled = zoom(data, factors, order=1)
    # Force exact target dimensions
    out = np.zeros(target_shape, dtype=np.float32)
    slices = tuple(slice(0, min(t, r)) for t, r in zip(target_shape, resampled.shape))
    out[slices] = resampled[slices]
    return out

all_dirs = get_all_isles2024_dirs(BASE_DIR)
rows = []

for case_dir in tqdm(all_dirs, desc='ISLES 2024 gated (all)'):
    pid = os.path.basename(case_dir)
    t0 = time.time()
    try:
        p = load_isles2024_patient(case_dir, downsample=DOWNSAMPLE)
        adc = p['adc']
        gt  = (p['gt_mask'] > 0).astype(np.uint8)
        brain = get_brain_mask(adc).astype(bool)
        zooms = p['zooms']
        dx = float(zooms[0])

        # Seed: ADC core first, then fallback to Tmax > 6 s
        u0 = None
        seed_name = ''
        for thr in [0.38, 0.45, 0.50, 0.55, 0.62]:
            core = (adc > 0) & (adc < thr)
            if 50 <= core.sum() <= 0.20 * brain.sum():
                u0 = core.astype(np.float32)
                seed_name = f'ADC<{thr}'
                break
        if u0 is None or u0.sum() == 0:
            tmax = load_perf_map(case_dir, 'tmax', adc.shape, zooms)
            u0 = ((tmax > TMAX_THRESH) & brain).astype(np.float32)
            seed_name = f'Tmax>{TMAX_THRESH}s'

        # Perfusion deficit mask (where growth is allowed)
        tmax = load_perf_map(case_dir, 'tmax', adc.shape, zooms)
        perf_mask = ((tmax > TMAX_THRESH) & brain).astype(np.float32)

        baseline_dice = compute_dice(u0.astype(bool), gt.astype(bool))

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
print(f"ISLES 2024 – Perfusion-gated Fisher-KPP (ALL, n={len(df)})")
print(f"{'='*55}")
print(f"Mean baseline Dice : {df['baseline_dice'].mean():.3f} +/- {df['baseline_dice'].std():.3f}")
print(f"Mean best Dice     : {df['best_dice'].mean():.3f} +/- {df['best_dice'].std():.3f}")
print(f"Mean improvement   : {df['improvement'].mean():.3f}")
print(f"Patients improved  : {(df['improvement']>0).sum()} / {len(df)}")
