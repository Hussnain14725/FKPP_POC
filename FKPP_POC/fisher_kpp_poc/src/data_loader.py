import nibabel as nib
import numpy as np
import os


ISLES2017_FILES = {
    'adc':  'MR_ADC.nii',
    'mtt':  'MR_MTT.nii',
    'rcbf': 'MR_rCBF.nii',
    'rcbv': 'MR_rCBV.nii',
    'tmax': 'MR_Tmax.nii',
    'ttp':  'MR_TTP.nii',
    'gt':   'OT.nii',
}


def load_isles2017_patient(patient_dir, load_perfusion=False):
    """
    Load one ISLES 2017 training patient.

    Parameters
    ----------
    patient_dir : str
        Path to folder like .../ISLES2017_Training/training_1/
    load_perfusion : bool
        If True, also loads MTT, rCBF, rCBV, Tmax, TTP maps.

    Returns
    -------
    dict with keys:
        adc        : numpy array (H, W, D)
        gt_mask    : numpy array (H, W, D), binary 0 or 1
        affine     : 4x4 numpy array
        header     : NIfTI header object
        zooms      : tuple (vx, vy, vz) voxel size in mm
        patient_id : str
        + perfusion maps if load_perfusion=True
    """
    patient_id = os.path.basename(patient_dir.rstrip('/\\'))
    data = {'patient_id': patient_id}

    # Load ADC
    adc_path = os.path.join(patient_dir, ISLES2017_FILES['adc'])
    if not os.path.exists(adc_path):
        raise FileNotFoundError(f"ADC not found: {adc_path}")

    adc_img        = nib.load(adc_path)
    adc            = adc_img.get_fdata(dtype=np.float32)
    data['affine'] = adc_img.affine
    data['header'] = adc_img.header
    data['zooms']  = adc_img.header.get_zooms()[:3]

    # ADC unit normalization
    # ISLES 2017 ADC may be stored in raw units (e.g. 700-900 range).
    # We need values in 10^-3 mm^2/s (0.0 to ~4.0 range).
    # Rule: if median of nonzero voxels > 10, divide by 1000.
    nonzero_adc = adc[adc > 0]
    if len(nonzero_adc) > 0 and np.median(nonzero_adc) > 10:
        adc = adc / 1000.0

    data['adc'] = adc

    # Load ground truth mask
    gt_path = os.path.join(patient_dir, ISLES2017_FILES['gt'])
    if not os.path.exists(gt_path):
        raise FileNotFoundError(
            f"Ground truth OT.nii not found: {gt_path}\n"
            f"Make sure you are using ISLES2017_Training, not the test set."
        )
    data['gt_mask'] = nib.load(gt_path).get_fdata(dtype=np.float32)

    # Optional perfusion maps
    if load_perfusion:
        for key in ['mtt', 'rcbf', 'rcbv', 'tmax', 'ttp']:
            path = os.path.join(patient_dir, ISLES2017_FILES[key])
            if os.path.exists(path):
                data[key] = nib.load(path).get_fdata(dtype=np.float32)

    return data


def get_all_training_dirs(base_dir):
    """
    Return sorted list of all training patient directories.

    Parameters
    ----------
    base_dir : str
        Path to ISLES2017_Training folder.
        Example:
        'C:/Users/Hussnain/Projects/pinns/datasets/isles-2017/archive/ISLES2017_Training'
    """
    dirs = sorted([
        os.path.join(base_dir, d)
        for d in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, d))
        and d.startswith('training_')
    ])
    print(f"Found {len(dirs)} training patients in {base_dir}")
    return dirs


def save_nifti(array, affine, output_path):
    """Save numpy array as NIfTI file."""
    img = nib.Nifti1Image(array.astype(np.float32), affine)
    nib.save(img, output_path)
    print(f"Saved: {output_path}")
