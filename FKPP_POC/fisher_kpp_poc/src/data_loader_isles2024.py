import os
import glob
import nibabel as nib
import numpy as np
from scipy.ndimage import zoom

def load_isles2024_patient(case_dir, downsample=1):
    """
    Load ISLES2024 patient from BIDS-like folder.
    case_dir: .../derivatives/sub-strokeXXXX/
    ADC and lesion mask are in ses-02/.
    """
    ses_dir = os.path.join(case_dir, 'ses-02')
    if not os.path.isdir(ses_dir):
        ses_dir = case_dir

    # ADC
    adc_files = glob.glob(os.path.join(ses_dir, '*_adc.nii.gz'))
    if not adc_files:
        # search whole case_dir
        for root, _, files in os.walk(case_dir):
            for f in files:
                if '_adc.nii.gz' in f:
                    adc_files.append(os.path.join(root, f))
    if not adc_files:
        raise FileNotFoundError(f"No ADC file found in {case_dir}")
    adc_img = nib.load(adc_files[0])
    adc = adc_img.get_fdata(dtype=np.float32)

    # ADC unit normalisation (same logic as before)
    nonzero = adc[adc > 0]
    if len(nonzero) > 0:
        med = np.median(nonzero)
        if med > 10:
            adc = adc / 1000.0
        elif med < 0.1:
            adc = adc * 1000.0

    # Ground truth lesion mask
    lesion_files = glob.glob(os.path.join(ses_dir, '*_lesion-msk.nii.gz'))
    if not lesion_files:
        for root, _, files in os.walk(case_dir):
            for f in files:
                if '_lesion-msk.nii.gz' in f:
                    lesion_files.append(os.path.join(root, f))
    if not lesion_files:
        raise FileNotFoundError(f"No lesion mask found in {case_dir}")
    gt_img = nib.load(lesion_files[0])
    gt = gt_img.get_fdata(dtype=np.float32)

    # Original zooms
    orig_zooms = adc_img.header.get_zooms()[:3]

    # Downsampling
    if downsample > 1:
        factors = (1/downsample, 1/downsample, 1)
        adc = zoom(adc, factors, order=1)   # bilinear
        gt  = zoom(gt.astype(np.float32), factors, order=0)   # nearest
        zooms = (orig_zooms[0]*downsample, orig_zooms[1]*downsample, orig_zooms[2])
    else:
        zooms = orig_zooms

    patient_id = os.path.basename(case_dir.rstrip('/\\'))
    data = {
        'patient_id': patient_id,
        'adc': adc,
        'gt_mask': gt > 0,   # binary after resampling
        'affine': adc_img.affine,
        'header': adc_img.header,
        'zooms': zooms,
    }
    return data

def get_all_isles2024_dirs(base_derivatives_dir):
    """Return sorted list of all sub-stroke* directories inside derivatives/"""
    subdirs = sorted([
        os.path.join(base_derivatives_dir, d)
        for d in os.listdir(base_derivatives_dir)
        if os.path.isdir(os.path.join(base_derivatives_dir, d))
        and d.startswith('sub-stroke')
    ])
    print(f"Found {len(subdirs)} ISLES2024 subjects in {base_derivatives_dir}")
    return subdirs
