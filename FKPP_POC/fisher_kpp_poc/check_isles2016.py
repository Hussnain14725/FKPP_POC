"""
Quick sanity check on ISLES 2016 data loading.
Run this before the full experiment.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from src.data_loader_isles2016 import load_isles2016_patient, get_all_isles2016_dirs
from src.baseline import get_acute_core_mask, compute_dice, compute_volume_ml

BASE_DIR = r'C:\Users\Hussnain\Projects\New folder\FKPP_POC\fisher_kpp_poc\data\ISLES2016_Training_CoRegistered\TrainingV3_CoRegistered'

dirs = get_all_isles2016_dirs(BASE_DIR)

# Test first 3 patients
for d in dirs[:3]:
    try:
        p   = load_isles2016_patient(d)
        adc = p['adc']
        gt  = p['gt_mask']

        print(f"\n{p['patient_id']}")
        print(f"  ADC shape : {adc.shape}")
        print(f"  ADC range : {adc[adc>0].min():.3f} to {adc[adc>0].max():.3f} | median: {np.median(adc[adc>0]):.3f}")
        print(f"  GT voxels : {int(gt.sum())} | volume: {compute_volume_ml(gt, p['zooms']):.1f} ml")

        for thr in [0.38, 0.50, 0.62]:
            core = get_acute_core_mask(adc, thr)
            dice = compute_dice(core, gt > 0)
            print(f"  ADC<{thr} | core={core.sum()} vox | dice={dice:.3f}")

    except Exception as e:
        print(f"ERROR {d}: {e}")
