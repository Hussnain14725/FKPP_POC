# Isles PINNS Modeling (FKPP POC)

This repository contains the implementation, experiments, and physics-informed models (specifically based on the Fisher-KPP equation) for predicting stroke lesion evolution using the ISLES challenge datasets (2016, 2017, and 2024).

## Repository Structure

All project files have been consolidated into the central `FKPP_POC/` directory. Below is a comprehensive guide to what each Python file and directory contains.

### 1. `FKPP_POC/fisher_kpp_poc/`
This directory contains the primary proof-of-concept (POC) implementations for the Fisher-KPP model applied to stroke lesion growth.

#### Core Execution Scripts
*   `run_isles2016.py`, `run_isles2017.py`, `run_isles2024.py`: Primary PDE execution runs on the respective ISLES dataset years.
*   `run_isles2016_rcbf.py`, `run_isles2017_rcbf.py`, `run_isles2024_rcbf.py`: PDE variations executed specifically mapping raw rCBF metrics.
*   `run_isles2016_varD.py`: PDE execution applying a variable explicit diffusion tensor (`varD`).
*   `run_poc.py`, `run_poc_2024.py`: General proof-of-concept tests for broad model iterations.
*   `run_isles2024_combined_seed.py`: specialized execution for ISLES 2024 where combined imaging modality seeds are utilized.
*   `test_single_patient.py`: Script to locally test the model evolution pipeline explicitly against one single patient for debugging.

#### Hyperparameter Optimization Scripts
*   `optimize.py`, `optimize copy.py`, `optimize_isles2016.py`: Broad optimizers fine-tuning global factors like base diffusion rate and interaction thresholds.
*   `optimize_bistable_2024_gpu.py`: GPU-accelerated tuner targeting bistable configurations specific to ISLES 2024.
*   `optimize_rho_2024.py`: Routine specifically for tuning the regional proliferation/reaction parameter ($\rho$).
*   `optimize_survival_2024.py`: Extracts and tunes models attempting to map maximum tissue survival variables.

#### Analysis, Modeling Experiments, and Visualizations
*   `adc.py`: Operations targeting Apparent Diffusion Coefficient (ADC) matrices specifically.
*   `IMAGE.py`: Pre-processing and slicing class wrappers parsing NIfTI image datasets.
*   `analyze_untreated.py`: Isolates untreated patients in the dataset for distinct evolution comparisons.
*   `check_day1.py`, `check_day1_2024.py`: Verification logic mapping baseline 'Day 1' ground truths.
*   `check_isles2016.py`: Verifies ISLES 2016 data integrities after loading.
*   `door_to_recanalization_experiment.py`: Assesses PDE variations reacting to variations in intervention (recanalization) timings.
*   `rho_vs_perfusion.py`: Experiment characterizing how $\rho$ correlates numerically to local perfusion values.
*   `figures.py`, `final_combined_chart.py`, `viz.py`: Analytical scripts rendering mathematical chart visualizations and data tables.
*   `final_evolution_best.py`, `final_evolution_2024_best.py`: Renders visual comparisons representing the tuned 'best' configurations of the modeled PDE against reality.

#### `src/` Directory (Backend Logic)
*   `__init__.py`: Package designator.
*   `baseline.py`: Traditional threshold-based comparison models acting as a benchmark without FKPP integration.
*   `data_loader.py`, `data_loader_isles2016.py`, `data_loader_isles2024.py`: Standardizes spatial matrices and temporal modalities from clinical patient folders into NumPy/CupPy arrays.
*   `diffusion_tensor.py`: Converts ADC arrays tracking structural directions into an anisotropic diffusion map.
*   `evaluation.py`: Houses all classification statistics including Dice score, precision, and volumetric differences.
*   `solver.py`: The numerical computational fluid/reaction solver mathematically executing the Fisher-KPP partial differential equations dynamically via finite-difference matrices.
*   `survival_solver.py`: Extended numerical PDE routines attempting to specifically account for tissue survival components independent of strict lesion growth.

### 2. `FKPP_POC/fkpp_new_physics/`
Contains experimental variations stepping beyond standard thresholding, explicitly exploring mathematical interactions such as 'time-gated' perfusion mechanics.

#### Execution & Test Scripts
*   `new_physics.py`: Provides the foundational modified physical framework calculations for the new experiments.
*   `run_isles2016_gated.py`, `run_isles2017_gated.py`, `run_isles2024_gated_all.py`: Run scripts utilizing the time-gated physics algorithms respective to dataset years.
*   `compare_gated_vs_threshold.py`: Direct analytical comparisons between standard imaging thresholds and the new physics approach.
*   `evaluate_gated_model.py`: Orchestrator determining the accuracy evaluation metrics explicitly for the gated implementations.
*   `test_gated_time_window.py`: Tests boundary limits of specific time components within the new physical mechanics.

#### `src/` Directory (Backend Logic)
Contains identical structure to the main `src/` folder (`solver.py`, `data_loader.py`, etc.), modified natively to bridge variables with the newly modeled temporal physics. 

### 3. Setup Logic
*   `FKPP_POC/setup_fisher_kpp_poc.ps1`: Top-level PowerShell utility automating the scaffolding and required package dependencies to safely run internal scripts dynamically in virtual environments.
