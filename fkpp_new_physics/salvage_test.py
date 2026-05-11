"""
1) Find all ISLES 2024 patients with a valid Door-to-recanalization time.
2) Run perfusion-gated FKPP (90d), gated FKPP at T_recan, and two-phase salvage
   on each of those patients.
3) Print a summary table.
"""

import os, sys, glob
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import zoom
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader_isles2024 import load_isles2024_patient
from src.baseline               import get_brain_mask, compute_dice
from src.diffusion_tensor       import compute_isotropic_tensor
from src.solver                 import (run_fisher_kpp,
                                         run_fisher_kpp_salvage,
                                         binarize)

# ===== CONFIGURATION =====
DERIVATIVES_DIR = r'C:\Users\Hussnain\Projects\FKPP_POC\data\train (1)\train\derivatives'
PHENOTYPE_DIR   = r'C:\Users\Hussnain\Projects\FKPP_POC\data\train (1)\train\phenotype'
RESULTS_CSV     = 'results/tables/salvage_all_valid.csv'
FIGURES_DIR     = 'results/figures'
os.makedirs(os.path.dirname(RESULTS_CSV), exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

RHO_CANDIDATES   = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
ALPHA_CANDIDATES = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]
D_ISO            = 0.5
TMAX_THRESH      = 6.0
PRED_THRESH      = 0.5
DOWNSAMPLE       = 4          # keep same as gated runs
# =========================

def load_perf_map(case_dir, map_name, target_shape, target_zooms):
    """Load a perfusion map from ses-01 and force to target shape."""
    paths = glob.glob(os.path.join(case_dir, 'ses-01', 'perfusion-maps',
                                   f'*_{map_name}.nii.gz'))
    if not paths:
        paths = glob.glob(os.path.join(case_dir, 'ses-01', f'*_{map_name}.nii.gz'))
    if not paths:
        raise FileNotFoundError(f"No {map_name} in {case_dir}/ses-01/")
    src = nib.load(paths[0])
    data = src.get_fdata(dtype=np.float32)
    src_zooms = src.header.get_zooms()[:3]
    factors = tuple(s / t for s, t in zip(src_zooms, target_zooms))
    resampled = zoom(data, factors, order=1)
    out = np.zeros(target_shape, dtype=np.float32)
    slices = tuple(slice(0, min(ts, rs)) for ts, rs in zip(target_shape, resampled.shape))
    out[slices] = resampled[slices]
    return out


def parse_recan_time(time_val):
    """Convert 'HH:MM:SS' or float hours to days."""
    if pd.isna(time_val):
        return None
    if isinstance(time_val, str):
        parts = time_val.split(':')
        hours = float(parts[0]) + float(parts[1])/60 + float(parts[2])/3600
    else:
        hours = float(time_val)
    return hours / 24.0


# =====================================================================
# 1. Scan phenotype Excel files for valid Door-to-recanalization times
# =====================================================================
print("Scanning phenotype files for Door-to-recanalization...")
valid_patients = {}          # pid -> t_recan (days)

pheno_dirs = glob.glob(os.path.join(PHENOTYPE_DIR, 'sub-stroke*'))
for pheno_dir in pheno_dirs:
    pid = os.path.basename(pheno_dir)
    xlsx_path = os.path.join(pheno_dir, 'ses-01',
                             f'{pid}_ses-01_demographic_baseline.xlsx')
    if not os.path.exists(xlsx_path):
        continue
    try:
        df = pd.read_excel(xlsx_path)
        if 'Door to recanalization' not in df.columns:
            continue
        t_val = df['Door to recanalization'].iloc[0]
        t_days = parse_recan_time(t_val)
        if t_days is not None and t_days > 0:
            valid_patients[pid] = t_days
    except Exception as e:
        print(f"  Warning: could not read {pid}: {e}")

print(f"Found {len(valid_patients)} patients with a valid recanalisation time.\n")

# =====================================================================
# 2. Run all model variants on each valid patient
# =====================================================================
rows = []

for pid, t_recan in tqdm(valid_patients.items(), desc='Salvage model'):
    case_dir = os.path.join(DERIVATIVES_DIR, pid)
    try:
        # Load patient data (ADC, GT, brain mask)
        p = load_isles2024_patient(case_dir, downsample=DOWNSAMPLE)
        adc = p['adc']
        gt  = (p['gt_mask'] > 0).astype(np.uint8)
        brain = get_brain_mask(adc).astype(bool)
        zooms = p['zooms']
        dx = float(zooms[0])

        # Load perfusion maps
        tmax = load_perf_map(case_dir, 'tmax', adc.shape, zooms)
        cbf  = load_perf_map(case_dir, 'cbf',  adc.shape, zooms)

        # Perfusion deficit mask (where growth is allowed)
        perf_mask = ((tmax > TMAX_THRESH) & brain).astype(np.float32)

        # Normalise rCBF for salvage model
        healthy  = (tmax < TMAX_THRESH) & brain & (cbf > 0)
        cbf_ref  = cbf[healthy].mean() if healthy.sum() > 100 else np.median(cbf[brain & (cbf>0)])
        rCBF = cbf / (cbf_ref + 1e-8)

        # Seed: ADC core, fallback to Tmax
        u0 = None
        for thr in [0.38, 0.45, 0.50, 0.55, 0.62]:
            core = (adc > 0) & (adc < thr)
            if 50 <= core.sum() <= 0.20 * brain.sum():
                u0 = core.astype(np.float32)
                break
        if u0 is None or u0.sum() == 0:
            u0 = ((tmax > TMAX_THRESH) & brain).astype(np.float32)

        baseline_dice = compute_dice(u0.astype(bool), gt.astype(bool))
        D_tensor = compute_isotropic_tensor(adc.shape, D_ISO)

        # ---- A) Gated FKPP, 90 days ----
        best_g90 = -1.0
        for rho in RHO_CANDIDATES:
            u_pred, _ = run_fisher_kpp(
                u0, D_tensor, rho, brain, perf_mask=perf_mask,
                T_days=90.0, dx=dx, snapshot_days=[90.0], verbose=False
            )
            d = compute_dice(binarize(u_pred, PRED_THRESH).astype(bool), gt.astype(bool))
            if d > best_g90:
                best_g90 = d
                best_g90_rho = rho

        # ---- B) Gated FKPP at T_recan (no salvage) ----
        best_g_rec = -1.0
        for rho in RHO_CANDIDATES:
            u_pred, _ = run_fisher_kpp(
                u0, D_tensor, rho, brain, perf_mask=perf_mask,
                T_days=t_recan, dx=dx, snapshot_days=[t_recan], verbose=False
            )
            d = compute_dice(binarize(u_pred, PRED_THRESH).astype(bool), gt.astype(bool))
            if d > best_g_rec:
                best_g_rec = d
                best_g_rec_rho = rho

        # ---- C) Two-phase salvage model ----
        best_salvage = -1.0
        best_s_params = (None, None)
        for rho in RHO_CANDIDATES:
            for alpha_max in ALPHA_CANDIDATES:
                alpha_map = (alpha_max * np.clip(rCBF, 0, 1) * brain).astype(np.float32)
                u_pred, _ = run_fisher_kpp_salvage(
                    u0, D_tensor, rho, alpha_map, brain, perf_mask,
                    T_recan_days=t_recan, T_total_days=90.0,
                    dx=dx, snapshot_days=[0.0, t_recan, 90.0], verbose=False
                )
                d = compute_dice(binarize(u_pred, PRED_THRESH).astype(bool), gt.astype(bool))
                if d > best_salvage:
                    best_salvage = d
                    best_s_params = (rho, alpha_max)

        rows.append({
            'patient_id':        pid,
            't_recan_days':      round(t_recan, 4),
            'baseline_dice':     baseline_dice,
            'gated_90d_dice':    best_g90,
            'gated_90d_rho':     best_g90_rho,
            'gated_Trecan_dice': best_g_rec,
            'gated_Trecan_rho':  best_g_rec_rho,
            'salvage_dice':      best_salvage,
            'salvage_rho':       best_s_params[0],
            'salvage_alpha_max': best_s_params[1],
        })

        tqdm.write(f"{pid}: T_recan={t_recan:.3f}d | base={baseline_dice:.3f} | "
                   f"g90={best_g90:.3f} | g_rec={best_g_rec:.3f} | salv={best_salvage:.3f}")

    except Exception as e:
        tqdm.write(f"ERROR {pid}: {e}")

# =====================================================================
# 3. Save results and print summary
# =====================================================================
df = pd.DataFrame(rows)
df.to_csv(RESULTS_CSV, index=False)

print(f"\n{'='*60}")
print(f"Salvage model results on {len(df)} patients with known t_recan")
print(f"{'='*60}")
print(f"Mean baseline Dice      : {df['baseline_dice'].mean():.3f}")
print(f"Mean Gated 90d Dice     : {df['gated_90d_dice'].mean():.3f}")
print(f"Mean Gated at T_recan   : {df['gated_Trecan_dice'].mean():.3f}")
print(f"Mean Salvage Dice       : {df['salvage_dice'].mean():.3f}")
print(f"Salvage > Gated 90d     : {(df['salvage_dice'] > df['gated_90d_dice']).sum()} / {len(df)}")
print(f"Salvage > Gated T_recan : {(df['salvage_dice'] > df['gated_Trecan_dice']).sum()} / {len(df)}")