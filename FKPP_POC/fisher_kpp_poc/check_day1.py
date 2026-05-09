# # # # # # """
# # # # # # Day 1 script.
# # # # # # Checks ADC scaling, finds best threshold, computes baseline Dice on 5 patients.
# # # # # # Run this before writing any solver code.
# # # # # # """

# # # # # # import numpy as np
# # # # # # import matplotlib
# # # # # # matplotlib.use('Agg')
# # # # # # import matplotlib.pyplot as plt
# # # # # # import os, sys

# # # # # # sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# # # # # # from src.data_loader import load_isles2017_patient, get_all_training_dirs
# # # # # # from src.baseline    import run_baseline_check, get_acute_core_mask, compute_dice

# # # # # # # UPDATE THIS PATH
# # # # # # TRAINING_DIR = r'C:\Users\Hussnain\Projects\pinns\datasets\isles-2017\archive\ISLES2017_Training'
# # # # # # OUTPUT_DIR   = 'results/figures'
# # # # # # os.makedirs(OUTPUT_DIR, exist_ok=True)

# # # # # # all_dirs     = get_all_training_dirs(TRAINING_DIR)
# # # # # # sample_dirs  = all_dirs[:5]
# # # # # # dices        = []

# # # # # # for patient_dir in sample_dirs:
# # # # # #     patient = load_isles2017_patient(patient_dir)

# # # # # #     # Check multiple thresholds
# # # # # #     run_baseline_check(patient)

# # # # # #     # Use 0.38 as default
# # # # # #     core  = get_acute_core_mask(patient['adc'], threshold=0.38)
# # # # # #     dice  = compute_dice(core, patient['gt_mask'])
# # # # # #     dices.append(dice)

# # # # # #     # Save ADC histogram
# # # # # #     adc     = patient['adc']
# # # # # #     nonzero = adc[adc > 0].flatten()
# # # # # #     fig, ax = plt.subplots(figsize=(7, 4))
# # # # # #     ax.hist(nonzero, bins=100, color='steelblue', edgecolor='none')
# # # # # #     ax.axvline(0.38, color='red', linestyle='--', label='threshold=0.38')
# # # # # #     ax.set_xlabel('ADC (10^-3 mm^2/s)')
# # # # # #     ax.set_ylabel('Voxel count')
# # # # # #     ax.set_title(f"ADC Histogram — {patient['patient_id']}")
# # # # # #     ax.legend()
# # # # # #     plt.tight_layout()
# # # # # #     plt.savefig(os.path.join(OUTPUT_DIR,
# # # # # #                 f"adc_hist_{patient['patient_id']}.png"), dpi=120)
# # # # # #     plt.close()

# # # # # # # Summary
# # # # # # print(f"\n{'='*50}")
# # # # # # print(f"BASELINE DICE SUMMARY (threshold=0.38, n={len(dices)})")
# # # # # # print(f"{'='*50}")
# # # # # # print(f"Mean : {np.mean(dices):.3f}")
# # # # # # print(f"Std  : {np.std(dices):.3f}")
# # # # # # print(f"Min  : {np.min(dices):.3f}")
# # # # # # print(f"Max  : {np.max(dices):.3f}")

# # # # # # if np.mean(dices) < 0.05:
# # # # # #     print("\nWARNING: Mean Dice < 0.05. Check ADC histograms. Likely scaling issue.")
# # # # # # elif np.mean(dices) < 0.10:
# # # # # #     print("\nWARNING: Mean Dice < 0.10. Try other thresholds (0.30 to 0.45).")
# # # # # # else:
# # # # # #     print("\nOK: Baseline looks reasonable. Proceed to solver.")
# # # # # import os, glob
# # # # # import pandas as pd

# # # # # BASE = r'C:\Users\Hussnain\Projects\New folder\FKPP_POC\fisher_kpp_poc\data\ISLES2016_Training_CoRegistered\TrainingV3_CoRegistered'

# # # # # for ext in ['*.csv', '*.xlsx', '*.json', '*.txt', '*.xml']:
# # # # #     found = glob.glob(f'{BASE}/**/{ext}', recursive=True)
# # # # #     if found:
# # # # #         print(f"\n{ext}:")
# # # # #         for f in found[:5]:
# # # # #             print(f"  {f}")
# # # # # import pandas as pd
# # # # # import glob

# # # # # BASE = r'C:\Users\Hussnain\Projects\New folder\FKPP_POC\fisher_kpp_poc\data\ISLES2016_Training_CoRegistered\TrainingV3_CoRegistered'

# # # # # csvs = glob.glob(f'{BASE}/**/*.csv', recursive=True)
# # # # # for c in csvs[:3]:
# # # # #     print(f"\n--- {c} ---")
# # # # #     df = pd.read_csv(c, sep=None, engine='python')
# # # # #     print(df.columns.tolist())
# # # # #     print(df.head())
# # # # import os

# # # # BASE = r'C:\Users\Hussnain\Projects\New folder\FKPP_POC\fisher_kpp_poc\data\ISLES2016_Training_CoRegistered\TrainingV3_CoRegistered'

# # # # # List all unique file extensions and folder structure
# # # # for root, dirs, files in os.walk(BASE):
# # # #     depth = root.replace(BASE, '').count(os.sep)
# # # #     if depth > 2:
# # # #         break
# # # #     indent = '  ' * depth
# # # #     print(f'{indent}{os.path.basename(root)}/')
# # # #     if depth == 2:
# # # #         for f in files:
# # # #             print(f'{indent}  {f}')
# # # """
# # # Stratify ISLES 2016 Fisher-KPP results by lesion growth behavior.
# # # No clinical metadata needed — uses image volumes directly.
# # # """
# # # import os, glob
# # # import numpy as np
# # # import pandas as pd
# # # import nibabel as nib

# # # BASE = r'C:\Users\Hussnain\Projects\New folder\FKPP_POC\fisher_kpp_poc\data\ISLES2016_Training_CoRegistered\TrainingV3_CoRegistered'
# # # RESULTS_CSV = r'results/tables/fisher_kpp_isles2016_varD.csv' # your existing results

# # # df = pd.read_csv(RESULTS_CSV)
# # # print("Columns in results:", df.columns.tolist())

# # # records = []

# # # for patient_dir in sorted(glob.glob(f'{BASE}/training_*')):
# # #     pid = os.path.basename(patient_dir)

# # #     # Load ADC
# # #     adc_files = glob.glob(f'{patient_dir}/*ADC*/*.nii') + glob.glob(f'{patient_dir}/*ADC*/*.nii.gz')
# # #     # Load GT (OT = outcome/lesion mask)
# # #     gt_files  = glob.glob(f'{patient_dir}/*OT*/*.nii')  + glob.glob(f'{patient_dir}/*OT*/*.nii.gz')

# # #     if not adc_files or not gt_files:
# # #         print(f"  SKIP {pid}: missing ADC or GT")
# # #         continue

# # #     adc = nib.load(adc_files[0]).get_fdata(dtype=np.float32)
# # #     gt  = nib.load(gt_files[0]).get_fdata(dtype=np.float32)

# # #     # Acute core = ADC < 0.38 (same threshold as your main run)
# # #     brain_mask = adc > 0
# # #     acute_core_voxels = int(((adc > 0) & (adc < 0.38)).sum())
# # #     final_lesion_voxels = int((gt > 0).sum())

# # #     if acute_core_voxels > 0:
# # #         growth_ratio = final_lesion_voxels / acute_core_voxels
# # #     else:
# # #         growth_ratio = np.nan

# # #     records.append({
# # #         'patient_id': pid,
# # #         'acute_core_voxels': acute_core_voxels,
# # #         'final_lesion_voxels': final_lesion_voxels,
# # #         'growth_ratio': growth_ratio,
# # #     })
# # #     print(f"{pid}: core={acute_core_voxels}, final={final_lesion_voxels}, ratio={growth_ratio:.2f}" if growth_ratio else f"{pid}: no core")

# # # vol_df = pd.DataFrame(records)

# # # # Merge with your Fisher-KPP results
# # # merged = vol_df.merge(df, on='patient_id', how='inner')

# # # # Stratify: growth_ratio > 1 = lesion grew (Fisher-KPP territory)
# # # #           growth_ratio < 1 = lesion shrunk (salvage, outside domain)
# # # grew    = merged[merged['growth_ratio'] > 1.0]
# # # shrunk  = merged[merged['growth_ratio'] <= 1.0]

# # # print(f"\n{'='*55}")
# # # print(f"LESION GREW    (ratio > 1): n={len(grew)}")
# # # print(f"  Mean best Dice : {grew['best_dice'].mean():.3f} +/- {grew['best_dice'].std():.3f}")
# # # print(f"  Mean baseline  : {grew['baseline_dice'].mean():.3f}")
# # # print(f"  Mean improvement: {grew['improvement'].mean():.3f}")
# # # print(f"\nLESION SHRUNK  (ratio <= 1): n={len(shrunk)}")
# # # print(f"  Mean best Dice : {shrunk['best_dice'].mean():.3f} +/- {shrunk['best_dice'].std():.3f}")
# # # print(f"  Mean baseline  : {shrunk['baseline_dice'].mean():.3f}")
# # # print(f"  Mean improvement: {shrunk['improvement'].mean():.3f}")
# # # print(f"\nFull table:")
# # # print(merged[['patient_id','acute_core_voxels','final_lesion_voxels','growth_ratio','baseline_dice','best_dice','improvement']].to_string())

# # # merged.to_csv('results/tables/isles2016_stratified_by_growth.csv', index=False)
# # import os, glob
# # import numpy as np
# # import pandas as pd
# # import nibabel as nib

# # BASE = r'C:\Users\Hussnain\Projects\New folder\FKPP_POC\fisher_kpp_poc\data\ISLES2016_Training_CoRegistered\TrainingV3_CoRegistered'
# # RESULTS_CSV = r'results\tables\fisher_kpp_isles2016.csv'

# # df = pd.read_csv(RESULTS_CSV)
# # records = []

# # for patient_dir in sorted(glob.glob(f'{BASE}/training_*')):
# #     pid = os.path.basename(patient_dir)

# #     adc_files = glob.glob(f'{patient_dir}/*ADC*/*.nii') + glob.glob(f'{patient_dir}/*ADC*/*.nii.gz')
# #     gt_files  = glob.glob(f'{patient_dir}/*OT*/*.nii')  + glob.glob(f'{patient_dir}/*OT*/*.nii.gz')

# #     if not adc_files or not gt_files:
# #         print(f"SKIP {pid}: missing files")
# #         continue

# #     adc = nib.load(adc_files[0]).get_fdata(dtype=np.float32)
# #     gt  = nib.load(gt_files[0]).get_fdata(dtype=np.float32)

# #     # FIXED THRESHOLD: 380 (= 0.38 x 10^-3 mm^2/s in these units)
# #     acute_core_voxels   = int(((adc > 0) & (adc < 380)).sum())
# #     final_lesion_voxels = int((gt > 0).sum())

# #     growth_ratio = final_lesion_voxels / acute_core_voxels if acute_core_voxels > 0 else np.nan

# #     records.append({
# #         'patient_id': pid,
# #         'acute_core_voxels': acute_core_voxels,
# #         'final_lesion_voxels': final_lesion_voxels,
# #         'growth_ratio': growth_ratio,
# #     })
# #     print(f"{pid}: core={acute_core_voxels}, final={final_lesion_voxels}, ratio={growth_ratio:.2f}" if growth_ratio else f"{pid}: no core (ratio=NaN)")

# # vol_df = pd.DataFrame(records)
# # merged = vol_df.merge(df, on='patient_id', how='inner')

# # grew   = merged[merged['growth_ratio'] > 1.0]
# # shrunk = merged[(merged['growth_ratio'] <= 1.0) & (merged['growth_ratio'].notna())]
# # no_core = merged[merged['growth_ratio'].isna()]

# # print(f"\n{'='*55}")
# # print(f"GREW    (ratio > 1):  n={len(grew)},  mean best Dice={grew['best_dice'].mean():.3f},  mean baseline={grew['baseline_dice'].mean():.3f}")
# # print(f"SHRUNK  (ratio <= 1): n={len(shrunk)}, mean best Dice={shrunk['best_dice'].mean():.3f}, mean baseline={shrunk['baseline_dice'].mean():.3f}")
# # print(f"NO CORE (ratio=NaN):  n={len(no_core)}, mean best Dice={no_core['best_dice'].mean():.3f}")

# # print(f"\nFull table:")
# # print(merged[['patient_id','acute_core_voxels','final_lesion_voxels','growth_ratio','baseline_dice','best_dice','improvement']].to_string())

# # merged.to_csv('results/tables/isles2016_stratified_by_growth_fixed.csv', index=False)
# import pandas as pd
# import nibabel as nib
# import numpy as np
# import glob, os

# BASE = r'C:\Users\Hussnain\Projects\New folder\FKPP_POC\fisher_kpp_poc\data\ISLES2016_Training_CoRegistered\TrainingV3_CoRegistered'

# suspicious = ['training_13','training_14','training_16','training_19',
#               'training_22','training_23','training_24','training_26','training_6']

# for pid in suspicious:
#     patient_dir = f'{BASE}/{pid}'
#     adc_files = glob.glob(f'{patient_dir}/*ADC*/*.nii') + glob.glob(f'{patient_dir}/*ADC*/*.nii.gz')
#     gt_files  = glob.glob(f'{patient_dir}/*OT*/*.nii')  + glob.glob(f'{patient_dir}/*OT*/*.nii.gz')
    
#     if not adc_files or not gt_files:
#         continue
    
#     adc = nib.load(adc_files[0]).get_fdata(dtype=np.float32)
#     gt  = nib.load(gt_files[0]).get_fdata(dtype=np.float32)
    
#     brain_voxels = int((adc > 0).sum())
#     core_voxels  = int(((adc > 0) & (adc < 380)).sum())
#     gt_voxels    = int((gt > 0).sum())
#     core_pct     = 100 * core_voxels / brain_voxels if brain_voxels > 0 else 0
    
#     print(f"{pid}: brain={brain_voxels}, core={core_voxels} ({core_pct:.1f}% of brain), GT={gt_voxels}")
import pandas as pd
import numpy as np

df = pd.read_csv(r'results\tables\isles2016_stratified_clean.csv')

# Split grew group by growth ratio magnitude
grew = df[df['growth_ratio'] > 1.0].copy()
print("Grew group sorted by ratio:")
print(grew[['patient_id','growth_ratio','best_dice','improvement']].sort_values('growth_ratio').to_string())

# Correlation between growth ratio and best Dice
from scipy.stats import pearsonr, spearmanr
r_p, p_p = pearsonr(grew['growth_ratio'], grew['best_dice'])
r_s, p_s = spearmanr(grew['growth_ratio'], grew['best_dice'])
print(f"\nPearson r={r_p:.3f} (p={p_p:.3f})")
print(f"Spearman r={r_s:.3f} (p={p_s:.3f})")
