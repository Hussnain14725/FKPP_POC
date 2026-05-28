# analyze_results.py
import pandas as pd

joint = pd.read_csv('results/tables/joint_optimization.csv')
reac  = pd.read_csv('results/tables/reaction_only.csv')

# Merge on patient + seed
df = joint.merge(reac, on=['patient_id','seed_type'], suffixes=('_joint','_r'))
df.to_csv('results/tables/combined_seed_results.csv', index=False)

# Summary by seed type
summary = df.groupby('seed_type').agg(
    mean_joint_dice=('best_dice', 'mean'),
    std_joint_dice=('best_dice', 'std'),
    mean_r_only=('best_dice_r', 'mean'),
    mean_baseline=('baseline_dice_joint', 'mean'),
    count=('patient_id', 'count')
).sort_values('mean_joint_dice', ascending=False)

print(summary)
summary.to_csv('results/tables/seed_summary.csv')