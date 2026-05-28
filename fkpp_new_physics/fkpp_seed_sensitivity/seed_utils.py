# seed_utils.py
import os
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, center_of_mass

# ----- Where the old project lives -----
ORIGINAL_PROJECT = r'C:\Users\Hussnain\Projects\FKPP_POC\fkpp_new_physics'

def load_top25_patients(gated_csv=None):
    """Return list of top‑25 patient IDs from the gated FKPP CSV."""
    if gated_csv is None:
        gated_csv = os.path.join(ORIGINAL_PROJECT, 'results', 'tables',
                                 'fisher_kpp_isles2016_gated.csv')
    if not os.path.exists(gated_csv):
        # fallback (hard‑coded, same as before)
        return [
            'training_4', 'training_18', 'training_32', 'training_7',
            'training_31', 'training_27', 'training_33', 'training_5',
            'training_9', 'training_10', 'training_21', 'training_11',
            'training_35', 'training_43', 'training_38', 'training_48',
            'training_30', 'training_40', 'training_44', 'training_46',
            'training_12', 'training_28', 'training_20', 'training_26',
            'training_15'
        ]
    df = pd.read_csv(gated_csv)
    # remove degenerate Dice=1.0 cases (empty GT)
    df = df[~((df['baseline_dice'] == 0) & (df['best_dice'] == 1.0))]
    top25 = df.nlargest(25, 'best_dice')['patient_id'].tolist()
    return top25

def create_seeds(gt_mask, brain):
    """
    Create five idealised seed types from the ground‑truth lesion.
    Returns a dict: {seed_name: seed_array (float32)}
    """
    seeds = {}

    # A) Single pixel at GT centroid
    com = center_of_mass(gt_mask)          # (z, y, x)
    com_int = tuple(int(round(c)) for c in com)
    seed_a = np.zeros_like(gt_mask, dtype=np.float32)
    if brain[com_int]:
        seed_a[com_int] = 1.0
    seeds['A_single_pixel'] = seed_a

    # B) Small 3×3×1 patch at centroid
    seed_b = np.zeros_like(gt_mask, dtype=np.float32)
    z, y, x = com_int
    z_min, z_max = max(z, 0), min(z + 1, gt_mask.shape[0])
    y_min, y_max = max(y - 1, 0), min(y + 2, gt_mask.shape[1])
    x_min, x_max = max(x - 1, 0), min(x + 2, gt_mask.shape[2])
    seed_b[z_min:z_max, y_min:y_max, x_min:x_max] = 1.0
    seeds['B_small_patch'] = seed_b * brain.astype(np.float32)

    # C) Dilated seed (≈25 % of GT volume)
    target_vox = max(1, int(0.25 * gt_mask.sum()))
    current = seed_b.copy()
    while current.sum() < target_vox:
        current = binary_dilation(current, structure=np.ones((3, 3, 1)))
        if current.sum() >= target_vox:
            break
    if current.sum() > target_vox:
        coords = np.argwhere(current)
        com_arr = np.array(com_int)
        distances = np.linalg.norm(coords - com_arr, axis=1)
        idx_sort = np.argsort(distances)
        coords_keep = coords[idx_sort[:target_vox]]
        current = np.zeros_like(gt_mask, dtype=bool)
        for coord in coords_keep:
            current[tuple(coord)] = True
    seeds['C_dilated_25pct'] = current.astype(np.float32) * brain.astype(np.float32)

    # D) Shifted seed (≈5 mm diagonal)
    shift = 4
    z2, y2, x2 = com_int
    z2 += shift; y2 += shift
    z2 = max(0, min(z2, gt_mask.shape[0] - 1))
    y2 = max(0, min(y2, gt_mask.shape[1] - 1))
    x2 = max(0, min(x2, gt_mask.shape[2] - 1))
    seed_d = np.zeros_like(gt_mask, dtype=np.float32)
    if brain[z2, y2, x2]:
        seed_d[z2, y2, x2] = 1.0
        seed_d[max(z2, 0):min(z2 + 1, gt_mask.shape[0]),
               max(y2 - 1, 0):min(y2 + 2, gt_mask.shape[1]),
               max(x2 - 1, 0):min(x2 + 2, gt_mask.shape[2])] = 1.0
    seeds['D_shifted'] = seed_d * brain.astype(np.float32)

    # E) Multiple small peripheral seeds (5 blobs on boundary)
    boundary = binary_dilation(gt_mask) ^ gt_mask
    b_coords = np.argwhere(boundary)
    if len(b_coords) >= 5:
        chosen = b_coords[np.random.choice(len(b_coords), 5, replace=False)]
    else:
        chosen = b_coords
    seed_e = np.zeros_like(gt_mask, dtype=np.float32)
    for coord in chosen:
        zc, yc, xc = coord
        seed_e[max(zc, 0):min(zc + 1, gt_mask.shape[0]),
               max(yc - 1, 0):min(yc + 2, gt_mask.shape[1]),
               max(xc - 1, 0):min(xc + 2, gt_mask.shape[2])] = 1.0
    seeds['E_multiple_peripheral'] = seed_e * brain.astype(np.float32)

    return seeds