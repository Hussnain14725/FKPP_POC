# import matplotlib.pyplot as plt
# import pandas as pd

# df = pd.read_csv('results/tables/rho_optimized.csv')
# methods = ['Baseline (Acute Core)', 'Isotropic FKPP\n(fixed ρ=0.1)', 'Optimised Isotropic\nFKPP']
# means   = [df['baseline_dice'].mean(), 0.075, df['best_dice'].mean()]
# stds    = [df['baseline_dice'].std(),   0.097, df['best_dice'].std()]

# plt.figure(figsize=(8,5))
# bars = plt.bar(methods, means, yerr=stds, capsize=6,
#                color=['#2196F3', '#FF9800', '#4CAF50'], edgecolor='k')
# for b, m in zip(bars, means):
#     plt.text(b.get_x()+b.get_width()/2, b.get_height()+0.01, f'{m:.3f}',
#              ha='center', va='bottom', fontweight='bold')
# plt.ylabel('Dice Similarity Coefficient')
# plt.title(f'Fisher-KPP PoC — With Per-Patient ρ Optimisation (n={len(df)})')
# plt.ylim(0, 0.35)
# plt.tight_layout()
# plt.savefig('results/figures/final_bar_comparison.png', dpi=150)
# plt.show()
# show_files_isles2024.py
import os

BASE = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train'

# Choose a few patients
patients = ['sub-stroke0001', 'sub-stroke0100', 'sub-stroke0189']

for pid in patients:
    patient_dir = os.path.join(BASE, 'derivatives', pid)
    if not os.path.isdir(patient_dir):
        patient_dir = os.path.join(BASE, 'raw_data', pid)  # fallback

    for root, dirs, files in os.walk(patient_dir):
        for f in files:
            if f.endswith('.nii.gz') or f.endswith('.nii'):
                print(os.path.join(root, f))
    print('---')
