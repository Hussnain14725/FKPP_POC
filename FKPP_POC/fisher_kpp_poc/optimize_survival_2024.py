import os, sys, glob
import numpy as np
import pandas as pd
from tqdm import tqdm
import nibabel as nib
from scipy.ndimage import zoom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader_isles2024 import load_isles2024_patient, get_all_isles2024_dirs
from src.baseline import get_brain_mask, compute_dice
from src.diffusion_tensor import compute_isotropic_tensor
from src.survival_solver import run_survival_pde, binarize_lesion

# ========== CONFIGURATION ==========
TRAINING_DIR = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train\derivatives'

TMAX_THRESHOLD = 3.0          # perfusion deficit threshold
CBF_CRIT       = 0.30         # critical CBF ratio
D_VAL          = 0.2          # isotropic diffusion constant (mm²/day)
T_DAYS         = 90.0
PRED_THRESH    = 0.5          # viability threshold for lesion
DOWNSAMPLE     = 4            # factor to reduce computation (1 = full res)

K_CANDIDATES   = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
# ===================================

def load_perf_resampled(case_dir, map_name, target_shape, target_zooms):
    """
    Load a perfusion map from ses‑01/perfusion‑maps and resample to match ADC/GT grid.
    """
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
    # Crop/pad to exact target shape
    resampled = resampled[:target_shape[0], :target_shape[1], :target_shape[2]]
    return resampled

def main():
    all_dirs = get_all_isles2024_dirs(TRAINING_DIR)
    rows = []

    for case_dir in tqdm(all_dirs, desc='Survival k sweep'):
        pid = os.path.basename(case_dir)
        try:
            # 1. Load ADC and GT (downsampled)
            p = load_isles2024_patient(case_dir, downsample=DOWNSAMPLE)
            adc = p['adc']
            gt = p['gt_mask'] > 0
            brain = get_brain_mask(adc).astype(bool)
            zooms = p['zooms']
            dx = float(zooms[0])

            # 2. Load perfusion maps and resample to ADC space
            tmax = load_perf_resampled(case_dir, 'tmax', adc.shape, zooms)
            rcbf = load_perf_resampled(case_dir, 'cbf',  adc.shape, zooms)

            # 3. Initial condition: u0 = 1 where Tmax > threshold
            u0 = ((tmax > TMAX_THRESHOLD) & brain).astype(np.float32)

            # Baseline Dice = Tmax seed vs GT
            baseline_dice = compute_dice(u0.astype(bool), gt)

            # 4. Build CBF‑based death‑rate map (without global k)
            midline = adc.shape[0] // 2
            contra = brain & (np.arange(adc.shape[0])[:, None, None] < midline)
            cbf_ref = np.median(rcbf[contra]) if contra.sum() > 100 else np.median(rcbf[brain])
            cbf_rel = rcbf / (cbf_ref + 1e-6)

            # alpha_base = max(0, 1 – CBF/CBF_crit)
            alpha_base = np.maximum(0, 1 - cbf_rel / CBF_CRIT)
            alpha_base[~brain] = 0.0

            # 5. Isotropic diffusion tensor
            D_iso = compute_isotropic_tensor(adc.shape, D_VAL)

            # 6. Sweep over global k
            best_k = None
            best_dice = -1.0
            for k in K_CANDIDATES:
                alpha = k * alpha_base
                u_pred, _ = run_survival_pde(u0, alpha, D_iso, brain,
                                             T_days=T_DAYS, dx=dx, verbose=False)
                pred_mask = binarize_lesion(u_pred, PRED_THRESH)
                dice = compute_dice(pred_mask, gt)
                if dice > best_dice:
                    best_dice = dice
                    best_k = k

            rows.append({
                'patient_id':    pid,
                'baseline_dice': baseline_dice,
                'best_k':        best_k,
                'best_dice':     best_dice,
            })
            tqdm.write(f'{pid}: base={baseline_dice:.3f} -> best k={best_k}, dice={best_dice:.3f}')

        except Exception as e:
            tqdm.write(f'ERROR {pid}: {e}')

    # 7. Save results
    df = pd.DataFrame(rows)
    df['improvement'] = df['best_dice'] - df['baseline_dice']
    os.makedirs('results/tables', exist_ok=True)
    df.to_csv('results/tables/survival_k_optimized_2024.csv', index=False)

    # Summary
    print("\n==========================================")
    print("SURVIVAL PDE k OPTIMIZATION RESULTS")
    print("==========================================")
    print(f"Patients: {len(df)}")
    print(f"Mean baseline Dice (Tmax seed): {df['baseline_dice'].mean():.3f}")
    print(f"Mean optimized Dice:            {df['best_dice'].mean():.3f}")
    print(f"Mean improvement:               {df['improvement'].mean():.3f}")
    print(f"Number improved:                {(df['improvement']>0).sum()} / {len(df)}")
    print(df['best_k'].value_counts().sort_index())

if __name__ == '__main__':
    main()
