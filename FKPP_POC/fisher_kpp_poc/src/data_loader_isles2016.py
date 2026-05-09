import os, glob
import nibabel as nib
import numpy as np

def load_isles2016_patient(patient_dir, load_perfusion=False):
    """
    Load ISLES 2016 patient from a folder like .../training_1/
    Each modality is in a subfolder named VSD.Brain.XX.O.MR_ADC.128020 etc.
    The actual .nii file is inside that subfolder.
    """
    pid = os.path.basename(patient_dir.rstrip('/\\'))
    data = {'patient_id': pid}

    def find_nii(prefix):
        """Find a .nii file inside a subfolder whose name contains <prefix>."""
        for d in os.listdir(patient_dir):
            dpath = os.path.join(patient_dir, d)
            if os.path.isdir(dpath) and prefix in d:
                nii_files = glob.glob(os.path.join(dpath, '*.nii'))
                if nii_files:
                    return nii_files[0]
        return None

    # ADC
    adc_path = find_nii('MR_ADC')
    if not adc_path:
        raise FileNotFoundError(f"ADC not found in {patient_dir}")
    adc_img = nib.load(adc_path)
    adc = adc_img.get_fdata(dtype=np.float32)
    data['affine'] = adc_img.affine
    data['header'] = adc_img.header
    data['zooms'] = adc_img.header.get_zooms()[:3]

    # ADC unit normalization (same as before)
    nonzero_adc = adc[adc > 0]
    if len(nonzero_adc) > 0 and np.median(nonzero_adc) > 10:
        adc = adc / 1000.0
    data['adc'] = adc

    # Ground truth (OT – outcome tissue)
    gt_path = find_nii('OT')
    if not gt_path:
        raise FileNotFoundError(f"OT not found in {patient_dir}")
    data['gt_mask'] = nib.load(gt_path).get_fdata(dtype=np.float32)

    # Perfusion (optional)
    if load_perfusion:
        for key in ['MTT', 'rCBF', 'rCBV', 'Tmax', 'TTP']:
            path = find_nii(f'MR_{key}')
            if path:
                data[key.lower()] = nib.load(path).get_fdata(dtype=np.float32)

    return data

def get_all_training_dirs(base_dir):
    dirs = sorted([
        os.path.join(base_dir, d)
        for d in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, d)) and d.startswith('training_')
    ])
    print(f"Found {len(dirs)} training patients in {base_dir}")
    return dirs
def get_all_isles2016_dirs(base_dir):
    """
    Return sorted list of all training patient directories.

    Parameters
    ----------
    base_dir : str
        Path to TrainingV3_CoRegistered folder.
    """
    dirs = sorted([
        os.path.join(base_dir, d)
        for d in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, d))
        and d.startswith('training_')
    ])
    print(f"Found {len(dirs)} patients in {base_dir}")
    return dirs
