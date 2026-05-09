# # # # # import os, sys
# # # # # import numpy as np
# # # # # import matplotlib
# # # # # matplotlib.use('Agg')
# # # # # import matplotlib.pyplot as plt

# # # # # sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# # # # # from src.data_loader_isles2016 import load_isles2016_patient
# # # # # from src.baseline import get_acute_core_mask, get_brain_mask, compute_dice
# # # # # from src.diffusion_tensor import compute_isotropic_tensor
# # # # # from src.solver import run_fisher_kpp, binarize

# # # # # PATIENT_DIR = r'C:\Users\Hussnain\Projects\New folder\FKPP_POC\fisher_kpp_poc\data\ISLES2016_Training_CoRegistered\TrainingV3_CoRegistered\training_4'
# # # # # RHO = 0.05          # optimal rho from your CSV
# # # # # ADC_THR = 0.38      # ADC threshold used

# # # # # # 1. Load patient
# # # # # p = load_isles2016_patient(PATIENT_DIR)
# # # # # adc = p['adc']
# # # # # gt = p['gt_mask'] > 0
# # # # # brain = get_brain_mask(adc).astype(bool)
# # # # # zooms = p['zooms']
# # # # # dx = float(zooms[0])

# # # # # # 2. Create acute core mask (baseline)
# # # # # u0 = ((adc > 0) & (adc < ADC_THR)).astype(np.float32)
# # # # # if u0.sum() == 0:
# # # # #     # fallback in case core empty (not needed for training_4)
# # # # #     for thr in [0.45, 0.50, 0.55, 0.62]:
# # # # #         u0 = ((adc > 0) & (adc < thr)).astype(np.float32)
# # # # #         if u0.sum() > 0:
# # # # #             break

# # # # # baseline_dice = compute_dice(u0.astype(bool), gt)

# # # # # # 3. Run Fisher-KPP
# # # # # D_iso = compute_isotropic_tensor(adc.shape, 0.5)
# # # # # u_pred, _ = run_fisher_kpp(
# # # # #     u0, D_iso, RHO, brain,
# # # # #     T_days=90.0, dx=dx,
# # # # #     snapshot_days=[90.0],
# # # # #     verbose=False
# # # # # )
# # # # # pred_mask = binarize(u_pred, 0.5)
# # # # # fkpp_dice = compute_dice(pred_mask.astype(bool), gt)

# # # # # # 4. Find best slice (most GT voxels)
# # # # # slice_idx = int(np.argmax(gt.sum(axis=(0, 1))))

# # # # # # 5. Create figure
# # # # # fig, axes = plt.subplots(1, 4, figsize=(16, 4))

# # # # # titles = [
# # # # #     'ADC (acute)',
# # # # #     f'Baseline (ADC core)\nDice = {baseline_dice:.3f}',
# # # # #     f'Fisher-KPP (t=90 d)\nDice = {fkpp_dice:.3f}',
# # # # #     'Ground Truth (OT)'
# # # # # ]
# # # # # images = [
# # # # #     adc[:, :, slice_idx],
# # # # #     u0[:, :, slice_idx],
# # # # #     pred_mask[:, :, slice_idx],
# # # # #     gt[:, :, slice_idx]
# # # # # ]

# # # # # for ax, img, title in zip(axes, images, titles):
# # # # #     ax.imshow(img.T, cmap='gray', origin='lower')
# # # # #     ax.set_title(title, fontsize=10)
# # # # #     ax.axis('off')

# # # # # plt.suptitle(f'ISLES 2016 — training_4 | ρ = {RHO}', fontsize=12)
# # # # # plt.tight_layout()
# # # # # out_path = 'results/figures/qualitative_isles2016_training4.png'
# # # # # plt.savefig(out_path, dpi=150, bbox_inches='tight')
# # # # # plt.close()
# # # # # print(f"Baseline Dice: {baseline_dice:.3f}, Fisher-KPP Dice: {fkpp_dice:.3f}")
# # # # # print(f"Saved: {out_path}")
# # # # import os, sys, glob
# # # # import numpy as np
# # # # import matplotlib
# # # # matplotlib.use('Agg')
# # # # import matplotlib.pyplot as plt
# # # # import nibabel as nib
# # # # from scipy.ndimage import zoom

# # # # sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# # # # from src.data_loader_isles2024 import load_isles2024_patient
# # # # from src.baseline import get_brain_mask, compute_dice
# # # # from src.diffusion_tensor import compute_isotropic_tensor
# # # # from src.solver import run_fisher_kpp, binarize

# # # # CASE_DIR = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train\derivatives\sub-stroke0089'
# # # # RHO = 0.5                 # from CSV – optimal rho, but Dice still lower than baseline
# # # # DOWNSAMPLE = 1            # full resolution for visualisation
# # # # TMAX_THRESH = 6

# # # # def load_perf_resampled(case_dir, map_name, target_shape, target_zooms):
# # # #     path = glob.glob(os.path.join(case_dir, 'ses-01', 'perfusion-maps', f'*_{map_name}.nii.gz'))
# # # #     if not path:
# # # #         path = glob.glob(os.path.join(case_dir, 'ses-01', f'*_{map_name}.nii.gz'))
# # # #     src = nib.load(path[0])
# # # #     data = src.get_fdata(dtype=np.float32)
# # # #     src_zooms = src.header.get_zooms()[:3]
# # # #     factors = tuple(s/t for s,t in zip(src_zooms, target_zooms))
# # # #     resampled = zoom(data, factors, order=1)
# # # #     return resampled[:target_shape[0], :target_shape[1], :target_shape[2]]

# # # # # 1. Load patient
# # # # p = load_isles2024_patient(CASE_DIR, downsample=DOWNSAMPLE)
# # # # adc = p['adc']
# # # # gt = p['gt_mask'] > 0
# # # # brain = get_brain_mask(adc).astype(bool)
# # # # zooms = p['zooms']
# # # # dx = float(zooms[0])

# # # # # 2. Perfusion seed (since CSV says seed_type = Tmax>6)
# # # # tmax = load_perf_resampled(CASE_DIR, 'tmax', adc.shape, zooms)
# # # # u0 = ((tmax > TMAX_THRESH) & brain).astype(np.float32)
# # # # baseline_dice = compute_dice(u0.astype(bool), gt)

# # # # # 3. Run Fisher-KPP
# # # # D_iso = compute_isotropic_tensor(adc.shape, 0.5)
# # # # u_pred, _ = run_fisher_kpp(
# # # #     u0, D_iso, RHO, brain,
# # # #     T_days=90.0, dx=dx,
# # # #     snapshot_days=[90.0],
# # # #     verbose=False
# # # # )
# # # # pred_mask = binarize(u_pred, 0.5)
# # # # fkpp_dice = compute_dice(pred_mask.astype(bool), gt)

# # # # # 4. Best slice
# # # # slice_idx = int(np.argmax(gt.sum(axis=(0, 1))))

# # # # # 5. Figure
# # # # fig, axes = plt.subplots(1, 4, figsize=(16, 4))
# # # # titles = [
# # # #     'ADC (acute)',
# # # #     f'Baseline (Tmax>6 s)\nDice = {baseline_dice:.3f}',
# # # #     f'Fisher-KPP (t=90 d)\nDice = {fkpp_dice:.3f}',
# # # #     'Ground Truth'
# # # # ]
# # # # images = [
# # # #     adc[:, :, slice_idx],
# # # #     u0[:, :, slice_idx],
# # # #     pred_mask[:, :, slice_idx],
# # # #     gt[:, :, slice_idx]
# # # # ]
# # # # for ax, img, title in zip(axes, images, titles):
# # # #     ax.imshow(img.T, cmap='gray', origin='lower')
# # # #     ax.set_title(title, fontsize=10)
# # # #     ax.axis('off')

# # # # plt.suptitle(f'ISLES 2024 — sub-stroke0089 | ρ = {RHO}', fontsize=12)
# # # # plt.tight_layout()
# # # # out_path = 'results/figures/qualitative_isles2024_sub0089.png'
# # # # plt.savefig(out_path, dpi=150, bbox_inches='tight')
# # # # plt.close()
# # # # print(f"Baseline Dice: {baseline_dice:.3f}, Fisher-KPP Dice: {fkpp_dice:.3f}")
# # # # print(f"Saved: {out_path}")
# # # import os, sys
# # # import numpy as np
# # # import matplotlib
# # # matplotlib.use('Agg')
# # # import matplotlib.pyplot as plt

# # # sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# # # from src.data_loader_isles2016 import load_isles2016_patient
# # # from src.baseline import get_acute_core_mask, get_brain_mask, compute_dice
# # # from src.diffusion_tensor import compute_isotropic_tensor
# # # from src.solver import run_fisher_kpp, binarize

# # # PATIENT_DIR = r'C:\Users\Hussnain\Projects\New folder\FKPP_POC\fisher_kpp_poc\data\ISLES2016_Training_CoRegistered\TrainingV3_CoRegistered\training_35'
# # # RHO = 0.05          # optimal rho from CSV
# # # ADC_THR = 0.38      # ADC threshold used (no fallback needed here)

# # # # 1. Load patient
# # # p = load_isles2016_patient(PATIENT_DIR)
# # # adc = p['adc']
# # # gt = p['gt_mask'] > 0
# # # brain = get_brain_mask(adc).astype(bool)
# # # zooms = p['zooms']
# # # dx = float(zooms[0])

# # # # 2. Acute core mask
# # # u0 = get_acute_core_mask(adc, ADC_THR)

# # # baseline_dice = compute_dice(u0.astype(bool), gt)

# # # # 3. Run Fisher-KPP
# # # D_iso = compute_isotropic_tensor(adc.shape, 0.5)
# # # u_pred, _ = run_fisher_kpp(u0, D_iso, RHO, brain, T_days=90.0, dx=dx,
# # #                            snapshot_days=[90.0], verbose=False)
# # # pred_mask = binarize(u_pred, 0.5)
# # # fkpp_dice = compute_dice(pred_mask.astype(bool), gt)

# # # # 4. Best slice
# # # slice_idx = int(np.argmax(gt.sum(axis=(0, 1))))

# # # # 5. Figure
# # # fig, axes = plt.subplots(1, 4, figsize=(16, 4))
# # # titles = [
# # #     'ADC (acute)',
# # #     f'Baseline (ADC core)\nDice = {baseline_dice:.3f}',
# # #     f'Fisher-KPP (t=90 d)\nDice = {fkpp_dice:.3f}',
# # #     'Ground Truth (OT)'
# # # ]
# # # images = [adc[:,:,slice_idx], u0[:,:,slice_idx], pred_mask[:,:,slice_idx], gt[:,:,slice_idx]]
# # # for ax, img, title in zip(axes, images, titles):
# # #     ax.imshow(img.T, cmap='gray', origin='lower')
# # #     ax.set_title(title, fontsize=10)
# # #     ax.axis('off')
# # # plt.suptitle('ISLES 2016 — training_35 (failure)', fontsize=12)
# # # plt.tight_layout()
# # # plt.savefig('results/figures/qualitative_isles2016_training35.png', dpi=150, bbox_inches='tight')
# # # plt.close()
# # # print(f"Baseline Dice: {baseline_dice:.3f}, Fisher-KPP Dice: {fkpp_dice:.3f}")
# # import os, sys
# # import numpy as np
# # import matplotlib
# # matplotlib.use('Agg')
# # import matplotlib.pyplot as plt

# # sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# # from src.data_loader import load_isles2017_patient   # note: ISLES 2017 loader
# # from src.baseline import get_acute_core_mask, get_brain_mask, compute_dice
# # from src.diffusion_tensor import compute_isotropic_tensor
# # from src.solver import run_fisher_kpp, binarize

# # PATIENT_DIR = r'C:\Users\Hussnain\Projects\pinns\datasets\isles-2017\archive\ISLES2017_Training\training_4'
# # RHO = 0.05
# # ADC_THR = 0.38

# # # 1. Load
# # p = load_isles2017_patient(PATIENT_DIR)
# # adc = p['adc']
# # gt = p['gt_mask'] > 0
# # brain = get_brain_mask(adc).astype(bool)
# # dx = float(p['zooms'][0])

# # # 2. Core
# # u0 = get_acute_core_mask(adc, ADC_THR)
# # baseline_dice = compute_dice(u0.astype(bool), gt)

# # # 3. Fisher-KPP
# # D_iso = compute_isotropic_tensor(adc.shape, 0.5)
# # u_pred, _ = run_fisher_kpp(u0, D_iso, RHO, brain, T_days=90.0, dx=dx, verbose=False)
# # pred_mask = binarize(u_pred, 0.5)
# # fkpp_dice = compute_dice(pred_mask.astype(bool), gt)

# # # 4. Plot
# # slice_idx = int(np.argmax(gt.sum(axis=(0,1))))
# # fig, axes = plt.subplots(1,4, figsize=(16,4))
# # titles = ['ADC', f'Baseline (ADC core)\nDice={baseline_dice:.3f}',
# #           f'Fisher-KPP (t=90d)\nDice={fkpp_dice:.3f}', 'Ground Truth']
# # images = [adc[:,:,slice_idx], u0[:,:,slice_idx], pred_mask[:,:,slice_idx], gt[:,:,slice_idx]]
# # for ax, img, title in zip(axes, images, titles):
# #     ax.imshow(img.T, cmap='gray', origin='lower')
# #     ax.set_title(title, fontsize=10)
# #     ax.axis('off')
# # plt.suptitle('ISLES 2017 — training_4 (success)', fontsize=12)
# # plt.tight_layout()
# # plt.savefig('results/figures/qualitative_isles2017_training4.png', dpi=150, bbox_inches='tight')
# # plt.close()
# # print(f"Baseline Dice: {baseline_dice:.3f}, Fisher-KPP Dice: {fkpp_dice:.3f}")
# import os, sys
# import numpy as np
# import matplotlib
# matplotlib.use('Agg')
# import matplotlib.pyplot as plt

# sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# from src.data_loader import load_isles2017_patient
# from src.baseline import get_acute_core_mask, get_brain_mask, compute_dice
# from src.diffusion_tensor import compute_isotropic_tensor
# from src.solver import run_fisher_kpp, binarize

# PATIENT_DIR = r'C:\Users\Hussnain\Projects\pinns\datasets\isles-2017\archive\ISLES2017_Training\training_45'
# RHO = 0.05
# ADC_THR = 0.38

# p = load_isles2017_patient(PATIENT_DIR)
# adc = p['adc']
# gt = p['gt_mask'] > 0
# brain = get_brain_mask(adc).astype(bool)
# dx = float(p['zooms'][0])

# u0 = get_acute_core_mask(adc, ADC_THR)
# baseline_dice = compute_dice(u0.astype(bool), gt)

# D_iso = compute_isotropic_tensor(adc.shape, 0.5)
# u_pred, _ = run_fisher_kpp(u0, D_iso, RHO, brain, T_days=90.0, dx=dx, verbose=False)
# pred_mask = binarize(u_pred, 0.5)
# fkpp_dice = compute_dice(pred_mask.astype(bool), gt)

# slice_idx = int(np.argmax(gt.sum(axis=(0,1))))
# fig, axes = plt.subplots(1,4, figsize=(16,4))
# titles = ['ADC', f'Baseline (ADC core)\nDice={baseline_dice:.3f}',
#           f'Fisher-KPP (t=90d)\nDice={fkpp_dice:.3f}', 'Ground Truth']
# images = [adc[:,:,slice_idx], u0[:,:,slice_idx], pred_mask[:,:,slice_idx], gt[:,:,slice_idx]]
# for ax, img, title in zip(axes, images, titles):
#     ax.imshow(img.T, cmap='gray', origin='lower')
#     ax.set_title(title, fontsize=10)
#     ax.axis('off')
# plt.suptitle('ISLES 2017 — training_45 (failure)', fontsize=12)
# plt.tight_layout()
# plt.savefig('results/figures/qualitative_isles2017_training45.png', dpi=150, bbox_inches='tight')
# plt.close()
# print(f"Baseline Dice: {baseline_dice:.3f}, Fisher-KPP Dice: {fkpp_dice:.3f}")
import os, sys, glob
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
from scipy.ndimage import zoom

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.data_loader_isles2024 import load_isles2024_patient
from src.baseline import get_acute_core_mask, get_brain_mask, compute_dice
from src.diffusion_tensor import compute_isotropic_tensor
from src.solver import run_fisher_kpp, binarize

CASE_DIR = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train\derivatives\sub-stroke0158'
RHO = 0.05
ADC_THR = 0.38
DOWNSAMPLE = 1   # full res for visual

# 1. Load
p = load_isles2024_patient(CASE_DIR, downsample=DOWNSAMPLE)
adc = p['adc']
gt = p['gt_mask'] > 0
brain = get_brain_mask(adc).astype(bool)
dx = float(p['zooms'][0])

# 2. ADC core (CSV says seed_type = ADC<0.38)
u0 = ((adc > 0) & (adc < ADC_THR)).astype(np.float32)
baseline_dice = compute_dice(u0.astype(bool), gt)

# 3. Fisher-KPP
D_iso = compute_isotropic_tensor(adc.shape, 0.5)
u_pred, _ = run_fisher_kpp(u0, D_iso, RHO, brain, T_days=90.0, dx=dx, verbose=False)
pred_mask = binarize(u_pred, 0.5)
fkpp_dice = compute_dice(pred_mask.astype(bool), gt)

# 4. Plot
slice_idx = int(np.argmax(gt.sum(axis=(0,1))))
fig, axes = plt.subplots(1,4, figsize=(16,4))
titles = ['ADC', f'Baseline (ADC core)\nDice={baseline_dice:.3f}',
          f'Fisher-KPP (t=90d)\nDice={fkpp_dice:.3f}', 'Ground Truth']
images = [adc[:,:,slice_idx], u0[:,:,slice_idx], pred_mask[:,:,slice_idx], gt[:,:,slice_idx]]
for ax, img, title in zip(axes, images, titles):
    ax.imshow(img.T, cmap='gray', origin='lower')
    ax.set_title(title, fontsize=10)
    ax.axis('off')
plt.suptitle('ISLES 2024 — sub-stroke0158 (success)', fontsize=12)
plt.tight_layout()
plt.savefig('results/figures/qualitative_isles2024_sub0158.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"Baseline Dice: {baseline_dice:.3f}, Fisher-KPP Dice: {fkpp_dice:.3f}")
