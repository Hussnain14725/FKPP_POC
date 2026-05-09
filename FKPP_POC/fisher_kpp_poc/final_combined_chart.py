import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df17 = pd.read_csv('results/tables/rho_optimized.csv')
df24 = pd.read_csv('results/tables/rho_optimized_2024.csv')

# Keep only cases where at least one mask is non-empty (reasonable Dice)
df17 = df17[(df17['baseline_dice'] < 1.0) | (df17['best_dice'] < 1.0)]
df24 = df24[(df24['baseline_dice'] < 1.0) | (df24['best_dice'] < 1.0)]

fig, ax = plt.subplots(figsize=(8,5))
datasets = [f'ISLES 2017\n(n={len(df17)})', f'ISLES 2024\n(n={len(df24)})']
x = np.arange(len(datasets))
w = 0.35

ax.bar(x - w/2, [df17['baseline_dice'].mean(), df24['baseline_dice'].mean()],
       w, label='Baseline (acute core)', color='#2196F3', edgecolor='k')
ax.bar(x + w/2, [df17['best_dice'].mean(), df24['best_dice'].mean()],
       w, label='Optimised Fisher‑KPP', color='#4CAF50', edgecolor='k')

ax.set_ylabel('Mean Dice Similarity Coefficient', fontsize=12)
ax.set_title('Fisher‑KPP Proof of Concept – Generalisation Across Datasets', fontsize=13)
ax.set_xticks(x)
ax.set_xticklabels(datasets, fontsize=11)
ax.legend(fontsize=11)
ax.set_ylim(0, 0.25)
plt.tight_layout()
plt.savefig('results/figures/combined_generalisation.png', dpi=150)
plt.show()
