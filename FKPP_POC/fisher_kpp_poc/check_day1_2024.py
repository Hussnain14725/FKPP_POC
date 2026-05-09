
import os, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.data_loader_isles2024 import load_isles2024_patient, get_all_isles2024_dirs
from src.baseline import run_baseline_check

BASE_DIR = r'C:\Users\Hussnain\Projects\pinns\datasets\KPP_POC\data\isles2024\train\derivatives'
case_dirs = get_all_isles2024_dirs(BASE_DIR)

for d in case_dirs[:5]:
    p = load_isles2024_patient(d)
    run_baseline_check(p)
