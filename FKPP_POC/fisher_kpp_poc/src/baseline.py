import numpy as np


def get_acute_core_mask(adc, threshold=0.38):
    """
    Threshold ADC to get acute ischemic core.

    ADC must be in 10^-3 mm^2/s units, values 0.0 to ~4.0.
    Acute ischemic core = ADC < threshold AND ADC > 0 to exclude background.

    Clinical reference:
        Acute core typically ADC < 0.38 x 10^-3 mm^2/s.
        Normal brain ADC ~ 0.70-0.90 x 10^-3 mm^2/s.
    """
    return ((adc < threshold) & (adc > 0)).astype(np.float32)


def get_brain_mask(adc, min_val=0.05, max_val=4.0):
    """
    Simple brain mask from ADC.
    Excludes background zeros and CSF (very high ADC).
    """
    return ((adc > min_val) & (adc < max_val)).astype(np.float32)


def compute_dice(mask_a, mask_b):
    """
    Dice Similarity Coefficient between two binary masks.
    Returns value in [0, 1]. Returns 1.0 if both masks are empty.
    """
    a = mask_a.astype(bool)
    b = mask_b.astype(bool)
    intersection = (a & b).sum()
    total = a.sum() + b.sum()
    if total == 0:
        return 1.0
    return float(2.0 * intersection / total)


def compute_volume_ml(mask, zooms):
    """
    Compute lesion volume in milliliters.
    zooms is a tuple (vx, vy, vz) in mm.
    """
    voxel_vol_mm3 = zooms[0] * zooms[1] * zooms[2]
    return float(mask.sum() * voxel_vol_mm3 / 1000.0)


def run_baseline_check(patient_data, thresholds=None):
    """
    Run baseline Dice check for multiple thresholds on one patient.
    Use this on Day 1 to find the best threshold.

    Returns dict: threshold -> dice
    """
    if thresholds is None:
        thresholds = [0.30, 0.35, 0.38, 0.40, 0.45]

    adc = patient_data['adc']
    gt  = patient_data['gt_mask']

    print(f"\nPatient: {patient_data['patient_id']}")
    print(f"  ADC range (nonzero): "
          f"{adc[adc>0].min():.3f} to {adc[adc>0].max():.3f} "
          f"| median: {np.median(adc[adc>0]):.3f}")
    print(f"  GT lesion voxels: {int(gt.sum())} "
          f"| volume: {compute_volume_ml(gt, patient_data['zooms']):.1f} ml")

    results = {}
    for thr in thresholds:
        core = get_acute_core_mask(adc, thr)
        dice = compute_dice(core, gt)
        vol  = compute_volume_ml(core, patient_data['zooms'])
        results[thr] = dice
        print(f"  Threshold {thr:.2f}: core={int(core.sum())} voxels "
              f"({vol:.1f} ml) | Dice = {dice:.3f}")

    best_thr = max(results, key=results.get)
    print(f"  Best threshold: {best_thr} (Dice = {results[best_thr]:.3f})")
    return results
