# run_reaction_only.py
import os, sys
import numpy as np
import pandas as pd
from tqdm import tqdm

ORIGINAL_PROJECT = r'C:\Users\Hussnain\Projects\FKPP_POC\fkpp_new_physics'
if ORIGINAL_PROJECT not in sys.path:
    sys.path.insert(0, ORIGINAL_PROJECT)

from src.data_loader_isles2016 import load_isles2016_patient, get_all_isles2016_dirs
from src.baseline               import get_brain_mask, compute_dice
from src.diffusion_tensor       import compute_isotropic_tensor
from src.solver                 import run_fisher_kpp, binarize
from seed_utils                 import load_top25_patients, create_seeds

BASE_DIR    = r'C:\Users\Hussnain\Projects\FKPP_POC\data\ISLES2016_Training_CoRegistered\TrainingV3_CoRegistered'
OUT_CSV     = 'results/tables/reaction_only.csv'
RHO_CANDIDATES = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
T_DAYS      = 90.0
PRED_THRESH = 0.5
TMAX_THRESH = 6.0

os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

top25 = load_top25_patients()
dir_dict = {os.path.basename(d): d for d in get_all_isles2016_dirs(BASE_DIR)}

rows = []
for pid in tqdm(top25, desc='Reaction‑only'):
    d = dir_dict.get(pid)
    if d is None:
        continue
    p = load_isles2016_patient(d, load_perfusion=True)
    adc = p['adc']
    gt = (p['gt_mask'] > 0)
    brain = get_brain_mask(adc).astype(bool)
    zooms = p['zooms']
    dx = float(zooms[0])
    tmax = p.get('tmax')
    perf_mask = ((tmax > TMAX_THRESH) & brain).astype(np.float32) if tmax is not None else brain.astype(np.float32)

    seeds = create_seeds(gt, brain)
    D_zero = compute_isotropic_tensor(adc.shape, 0.0)

    for seed_name, u0 in seeds.items():
        if u0.sum() == 0:
            continue
        baseline_dice = compute_dice(u0.astype(bool), gt)
        best_dice = -1.0
        best_rho = None

        for rho in RHO_CANDIDATES:
            u_pred, _ = run_fisher_kpp(
                u0, D_zero, rho, brain,
                perf_mask=perf_mask, T_days=T_DAYS, dx=dx,
                snapshot_days=[T_DAYS], verbose=False
            )
            pred = binarize(u_pred, PRED_THRESH)
            dice = compute_dice(pred.astype(bool), gt.astype(bool))
            if dice > best_dice:
                best_dice = dice
                best_rho = rho

        rows.append({
            'patient_id': pid, 'seed_type': seed_name,
            'baseline_dice': baseline_dice,
            'best_rho': best_rho, 'best_dice': best_dice,
        })
        tqdm.write(f"{pid} | {seed_name}: reaction‑only Dice={best_dice:.3f} (rho={best_rho})")

df_r = pd.DataFrame(rows)
df_r.to_csv(OUT_CSV, index=False)
print(f"Saved {OUT_CSV}")