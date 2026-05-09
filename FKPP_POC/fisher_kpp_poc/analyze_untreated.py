# # # import pandas as pd

# # # # Load Fisher-KPP results (already have them)
# # # results = pd.read_csv('results/tables/rho_optimized_isles2016_gpu.csv')

# # # # Load clinical metadata
# # # clinical = pd.read_csv('clinical_isles2016.csv')

# # # # Merge on patient_id
# # # merged = results.merge(clinical, on='patient_id', how='left')

# # # # Define untreated: TICI == 0 or TTT is missing (NaN)
# # # # The CSV has empty string for missing TTT; pandas will read as NaN
# # # untreated = merged[
# # #     merged['TICI'].astype(str).isin(['0', '0.0']) |
# # #     merged['TTT'].isna()
# # # ]

# # # print("All patients:", len(merged))
# # # print("Untreated patients:", len(untreated))
# # # print("Untreated IDs:", untreated['patient_id'].tolist())
# # # print()

# # # print("=== UNTREATED GROUP ONLY ===")
# # # print(f"Mean baseline Dice: {untreated['baseline_dice'].mean():.3f}")
# # # print(f"Mean optimised Dice: {untreated['best_dice'].mean():.3f}")
# # # print(f"Mean improvement:    {untreated['improvement'].mean():.3f}")
# # # print(f"Number improved:     {(untreated['improvement']>0).sum()} / {len(untreated)}")
# # # print()
# # # print("Best rho distribution (untreated):")
# # # print(untreated['best_rho'].value_counts().sort_index())
# # import pandas as pd, numpy as np, matplotlib.pyplot as plt

# # # Load results
# # df17 = pd.read_csv('results/tables/rho_optimized.csv')
# # df24 = pd.read_csv('results/tables/rho_optimized_2024.csv')
# # df16 = pd.read_csv('results/tables/rho_optimized_isles2016_gpu.csv')

# # # Load clinical and filter untreated
# # clinical = pd.read_csv('clinical_isles2016.csv')
# # df16 = df16.merge(clinical, on='patient_id', how='left')
# # untreated = df16[df16['TICI'].astype(str).isin(['0','0.0']) | df16['TTT'].isna()]
# # treated = df16[~df16['patient_id'].isin(untreated['patient_id'])]

# # groups = [
# #     ('ISLES 2017\n(treated)', df17['baseline_dice'].mean(), df17['best_dice'].mean()),
# #     ('ISLES 2024\n(treated)', df24['baseline_dice'].mean(), df24['best_dice'].mean()),
# #     ('ISLES 2016\n(untreated)', untreated['baseline_dice'].mean(), untreated['best_dice'].mean()),
# #     ('ISLES 2016\n(treated, TICI 2b)', treated['baseline_dice'].mean(), treated['best_dice'].mean()),
# # ]

# # x = np.arange(len(groups))
# # w = 0.35
# # fig, ax = plt.subplots(figsize=(10,5))
# # ax.bar(x - w/2, [g[1] for g in groups], w, label='Baseline (acute core)', color='#2196F3', edgecolor='k')
# # ax.bar(x + w/2, [g[2] for g in groups], w, label='Optimised Fisher-KPP', color='#4CAF50', edgecolor='k')
# # ax.set_xticks(x)
# # ax.set_xticklabels([g[0] for g in groups], fontsize=10)
# # ax.set_ylabel('Mean Dice')
# # ax.set_title('Fisher-KPP Works When Reperfusion Is Incomplete')
# # ax.legend()
# # plt.tight_layout()
# # plt.savefig('results/figures/final_fisher_kpp_comparison.png', dpi=150)
# # plt.show()
# import pandas as pd, numpy as np, matplotlib.pyplot as plt

# # Load data
# results = pd.read_csv('results/tables/rho_optimized_isles2016_gpu.csv')
# clinical = pd.read_csv('clinical_isles2016.csv')
# merged = results.merge(clinical, on='patient_id', how='left')

# # Untreated: TICI=0 or missing TTT
# untreated = merged[
#     merged['TICI'].astype(str).isin(['0','0.0']) |
#     merged['TTT'].isna()
# ]

# baseline = untreated['baseline_dice'].mean()
# optimised = untreated['best_dice'].mean()

# fig, ax = plt.subplots(figsize=(6,5))
# bars = ax.bar(['Acute Core\n(Baseline)', 'Fisher‑KPP\n(Optimised ρ)'],
#               [baseline, optimised],
#               color=['#2196F3', '#4CAF50'], edgecolor='k', width=0.5)

# # Annotate bars with Dice values
# for bar, val in zip(bars, [baseline, optimised]):
#     ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
#             f'{val:.3f}', ha='center', va='bottom', fontweight='bold')

# ax.set_ylabel('Mean Dice Score')
# ax.set_title('ISLES 2016 – Untreated Patients (n=11)')
# ax.set_ylim(0, 0.20)
# plt.tight_layout()
# plt.savefig('results/figures/untreated_2016_baseline_vs_fkpp.png', dpi=150)
# plt.show()
import pandas as pd
import numpy as np
from scipy.stats import wilcoxon

# Load your existing results
results = pd.read_csv('results/tables/rho_optimized_isles2016_gpu.csv')
clinical = pd.read_csv('clinical_isles2016.csv')
merged = results.merge(clinical, on='patient_id', how='left')

# Untreated patients (TICI=0 or missing TTT)
untreated = merged[
    merged['TICI'].astype(str).isin(['0','0.0']) |
    merged['TTT'].isna()
]

base  = untreated['baseline_dice']
optim = untreated['best_dice']
diff  = optim - base

# 1. Descriptive stats
print("=== DESCRIPTIVE STATISTICS ===")
print(f"Baseline Dice : mean={base.mean():.4f}, std={base.std():.4f}, median={base.median():.4f}")
print(f"Optimised Dice: mean={optim.mean():.4f}, std={optim.std():.4f}, median={optim.median():.4f}")

# 2. Wilcoxon test
stat, p = wilcoxon(base, optim, alternative='two-sided')
print(f"\nWilcoxon statistic: {stat:.2f}, p-value: {p:.4f}")

# 3. Effect size (Cohen's d)
d = diff.mean() / diff.std() if diff.std() > 0 else 0.0
print(f"Cohen's d: {d:.3f}")

# 4. Proportion improved
improved = (diff > 0).sum()
print(f"Patients improved: {improved} / {len(untreated)} ({improved/len(untreated):.1%})")

# Save summary table
pd.DataFrame({
    'Metric': ['Baseline Dice', 'Optimised Dice', 'Improvement'],
    'Mean':   [base.mean(), optim.mean(), diff.mean()],
    'Std':    [base.std(),  optim.std(),  diff.std()],
    'Median': [base.median(), optim.median(), diff.median()]
}).to_csv('results/tables/untreated_evaluation.csv', index=False)
