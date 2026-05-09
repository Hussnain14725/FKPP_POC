import numpy as np
from scipy.ndimage import distance_transform_edt


def compute_dice(mask_a, mask_b):
    a = mask_a.astype(bool)
    b = mask_b.astype(bool)
    intersection = (a & b).sum()
    total = a.sum() + b.sum()
    if total == 0:
        return 1.0
    return float(2.0 * intersection / total)


def compute_volume_ml(mask, zooms):
    voxel_vol = zooms[0] * zooms[1] * zooms[2]
    return float(mask.sum() * voxel_vol / 1000.0)


def compute_hausdorff95(mask_a, mask_b, voxel_spacing=1.0):
    """95th percentile Hausdorff distance in mm."""
    if mask_a.sum() == 0 or mask_b.sum() == 0:
        return np.nan
    da = distance_transform_edt(~mask_a.astype(bool)) * voxel_spacing
    db = distance_transform_edt(~mask_b.astype(bool)) * voxel_spacing
    return float(max(
        np.percentile(db[mask_a.astype(bool)], 95),
        np.percentile(da[mask_b.astype(bool)], 95)
    ))


def evaluate(pred, gt, zooms):
    """Compute all metrics for one patient prediction."""
    return {
        'dice':           compute_dice(pred, gt),
        'pred_vol_ml':    compute_volume_ml(pred, zooms),
        'gt_vol_ml':      compute_volume_ml(gt, zooms),
        'vol_error_ml':   abs(compute_volume_ml(pred, zooms) -
                              compute_volume_ml(gt, zooms)),
        'hausdorff95_mm': compute_hausdorff95(pred, gt, zooms[0]),
    }
