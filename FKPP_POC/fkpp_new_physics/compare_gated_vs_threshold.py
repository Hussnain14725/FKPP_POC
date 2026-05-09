"""
Key diagnostic: does gated Fisher-KPP add anything over a simple Tmax threshold?
If not, the physics is irrelevant — we are just doing threshold segmentation.
"""

import os, sys, glob
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import zoom
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader_isles2024 import load_isles2024_patient, get_all_isles2024_dirs
from src.baseline               import get_brain_mask, compute_dice

BASE_DIR   = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train\derivatives'
GATED_CSV  = 'results/tables/fisher_kpp_isles2024_gated.csv'  # your new gated results
TMAX_THRESH = 6.0
DOWNSAMPLE  = 4

def load_tmax(case_dir, target_shape, target_zooms):
    paths = glob.glob(os.path.join(case_dir, 'ses-01', 'perfusion-maps', '*_tmax.nii.gz'))
    src   = nib.load(paths[0])
    data  = src.get_fdata(dtype=np.float32)
    factors = tuple(s/t for s,t in zip(src.header.get_zooms()[:3], target_zooms))
    r = zoom(data, factors, order=1)
    out = np.zeros(target_shape, dtype=np.float32)
    sl  = tuple(slice(0, min(t, s)) for t,s in zip(target_shape, r.shape))
    out[sl] = r[sl]
    return out

df_gated = pd.read_csv(GATED_CSV)
# Remove degenerate Dice=1.0 cases
df_gated = df_gated[~((df_gated['baseline_dice']==0) & (df_gated['best_dice']==1.0))]

rows = []
all_dirs = {os.path.basename(d): d for d in get_all_isles2024_dirs(BASE_DIR)}

for _, row in tqdm(df_gated.iterrows(), total=len(df_gated)):
    pid = row['patient_id']
    if pid not in all_dirs:
        continue
    case_dir = all_dirs[pid]
    try:
        p     = load_isles2024_patient(case_dir, downsample=DOWNSAMPLE)
        adc   = p['adc']
        gt    = (p['gt_mask'] > 0)
        brain = get_brain_mask(adc).astype(bool)
        zooms = p['zooms']

        tmax = load_tmax(case_dir, adc.shape, zooms)

        # Pure Tmax threshold Dice
        tmax_mask  = (tmax > TMAX_THRESH) & brain
        tmax_dice  = compute_dice(tmax_mask, gt)

        rows.append({
            'patient_id':      pid,
            'tmax_dice':       tmax_dice,
            'gated_kpp_dice':  row['best_dice'],
            'delta':           row['best_dice'] - tmax_dice,
        })
    except Exception as e:
        continue

df = pd.DataFrame(rows)
df.to_csv('results/tables/gated_vs_threshold.csv', index=False)

print(f"\n{'='*55}")
print(f"Gated Fisher-KPP vs Pure Tmax Threshold (n={len(df)})")
print(f"{'='*55}")
print(f"Mean Tmax threshold Dice : {df['tmax_dice'].mean():.3f} +/- {df['tmax_dice'].std():.3f}")
print(f"Mean Gated KPP Dice      : {df['gated_kpp_dice'].mean():.3f} +/- {df['gated_kpp_dice'].std():.3f}")
print(f"Mean delta (KPP - Tmax)  : {df['delta'].mean():.3f}")
print(f"KPP better than Tmax     : {(df['delta']>0).sum()} / {len(df)}")
print(f"KPP worse than Tmax      : {(df['delta']<0).sum()} / {len(df)}")
