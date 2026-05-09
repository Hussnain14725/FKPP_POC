# # # diagnose.py
# # import nibabel as nib
# # import numpy as np
# # import sys
# # sys.path.insert(0, '.')
# # from src.data_loader import load_isles2017_patient

# # PATIENT_DIR = r'C:\Users\Hussnain\Projects\pinns\datasets\isles-2017\archive\ISLES2017_Training\training_1'

# # p   = load_isles2017_patient(PATIENT_DIR)
# # adc = p['adc']
# # gt  = p['gt_mask']

# # print("=== ADC STATS ===")
# # print(f"Shape       : {adc.shape}")
# # print(f"All values  : min={adc.min():.4f}  max={adc.max():.4f}")
# # print(f"Nonzero     : min={adc[adc>0].min():.4f}  max={adc[adc>0].max():.4f}  median={np.median(adc[adc>0]):.4f}")
# # print(f"Voxels < 0.38 AND > 0 : {((adc < 0.38) & (adc > 0)).sum()}")
# # print(f"Voxels < 1.0  AND > 0 : {((adc < 1.0)  & (adc > 0)).sum()}")
# # print(f"Voxels > 0            : {(adc > 0).sum()}")

# # print("\n=== GT STATS ===")
# # print(f"Shape       : {gt.shape}")
# # print(f"Unique vals : {np.unique(gt)}")
# # print(f"GT voxels=1 : {(gt == 1).sum()}")
# # print(f"GT sum      : {gt.sum()}")

# # print("\n=== OVERLAP CHECK ===")
# # core_038 = ((adc < 0.38) & (adc > 0))
# # core_100 = ((adc < 1.0)  & (adc > 0))
# # gt_bin   = (gt > 0)
# # print(f"core(0.38) & gt : {(core_038 & gt_bin).sum()}")
# # print(f"core(1.00) & gt : {(core_100 & gt_bin).sum()}")
# # print(f"ADC values INSIDE gt mask:")
# # if gt_bin.sum() > 0:
# #     vals = adc[gt_bin]
# #     print(f"  min={vals.min():.4f}  max={vals.max():.4f}  median={np.median(vals):.4f}")
# import pandas as pd
# import glob, os

# BASE = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train'
# csvs = glob.glob(f'{BASE}/**/ses-01/*.csv', recursive=True)
# for c in csvs[:3]:
#     print(c)
#     df = pd.read_csv(c, sep=None, engine='python')
#     print(df.columns.tolist())
#     print(df.head(2))
#     print("Done")
# print("Done")
import pandas as pd
file = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train\phenotype\sub-stroke0001\ses-01\sub-stroke0001_ses-01_demographic_baseline.xlsx'
df = pd.read_excel(file)
print(df.columns.tolist())
print(df.head())
