import os
import pandas as pd
from glob import glob

# Path to the phenotype folder of your ISLES 2024 train set
BASE = r'C:\Users\Hussnain\Projects\FKPP_POC\data\train (1)\train\phenotype'

# Find all baseline Excel files
pattern = os.path.join(BASE, 'sub-stroke*', 'ses-01', '*_demographic_baseline.xlsx')
files = glob(pattern)
print(f"Found {len(files)} baseline Excel files.")

valid = []
for f in sorted(files):
    pid = os.path.basename(os.path.dirname(os.path.dirname(f)))  # sub-strokeXXXX
    try:
        df = pd.read_excel(f)
        if 'Door to recanalization' in df.columns:
            val = df['Door to recanalization'].iloc[0]
            if pd.notna(val) and str(val).strip() != '':
                valid.append((pid, val))
    except Exception as e:
        print(f"  Skipping {pid}: {e}")

print(f"\nPatients with a valid Door to recanalization: {len(valid)}")
for pid, val in valid:
    print(f"  {pid}: {val}")