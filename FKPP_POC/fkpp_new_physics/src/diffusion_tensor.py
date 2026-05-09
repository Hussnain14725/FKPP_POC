import numpy as np
from scipy.ndimage import gaussian_filter


def compute_structure_tensor(adc, sigma=1.0):
    """
    Compute Weickert structure tensor J from ADC map.
    Larger sigma = smoother, more robust to noise.
    """
    gx = np.gradient(adc, axis=0)
    gy = np.gradient(adc, axis=1)
    gz = np.gradient(adc, axis=2)

    return {
        'Jxx': gaussian_filter(gx * gx, sigma),
        'Jxy': gaussian_filter(gx * gy, sigma),
        'Jxz': gaussian_filter(gx * gz, sigma),
        'Jyy': gaussian_filter(gy * gy, sigma),
        'Jyz': gaussian_filter(gy * gz, sigma),
        'Jzz': gaussian_filter(gz * gz, sigma),
    }


def compute_diffusion_tensor(J, d_parallel=1.0, d_perp=0.1):
    """
    Convert structure tensor J to anisotropic diffusion tensor D.

    At each voxel:
    - Eigenvector with largest eigenvalue = direction of strongest ADC gradient
      = tissue boundary direction, assign d_parallel (higher diffusion)
    - Other eigenvectors get d_perp (lower diffusion)

    This makes lesion spread faster along tissue boundaries
    and slower across them.

    NOTE: This is a slow pure Python loop.
    Expect 5-10 minutes per patient. Acceptable for PoC.
    """
    shape = J['Jxx'].shape
    Dxx   = np.zeros(shape, dtype=np.float32)
    Dxy   = np.zeros(shape, dtype=np.float32)
    Dxz   = np.zeros(shape, dtype=np.float32)
    Dyy   = np.zeros(shape, dtype=np.float32)
    Dyz   = np.zeros(shape, dtype=np.float32)
    Dzz   = np.zeros(shape, dtype=np.float32)

    for z in range(shape[2]):
        for y in range(shape[0]):
            for x in range(shape[1]):
                Jmat = np.array([
                    [J['Jxx'][y,x,z], J['Jxy'][y,x,z], J['Jxz'][y,x,z]],
                    [J['Jxy'][y,x,z], J['Jyy'][y,x,z], J['Jyz'][y,x,z]],
                    [J['Jxz'][y,x,z], J['Jyz'][y,x,z], J['Jzz'][y,x,z]],
                ], dtype=np.float64)

                # eigh returns eigenvalues in ascending order
                # index 2 = largest = primary gradient direction
                eigenvalues, eigenvectors = np.linalg.eigh(Jmat)
                d_vals = np.array([d_perp, d_perp, d_parallel])
                Dmat   = eigenvectors @ np.diag(d_vals) @ eigenvectors.T

                Dxx[y,x,z] = Dmat[0,0]
                Dxy[y,x,z] = Dmat[0,1]
                Dxz[y,x,z] = Dmat[0,2]
                Dyy[y,x,z] = Dmat[1,1]
                Dyz[y,x,z] = Dmat[1,2]
                Dzz[y,x,z] = Dmat[2,2]

        pct = 100 * (z + 1) / shape[2]
        print(f"  D tensor: slice {z+1}/{shape[2]} ({pct:.0f}%)", end='\r')

    print()
    return {'Dxx': Dxx, 'Dxy': Dxy, 'Dxz': Dxz,
            'Dyy': Dyy, 'Dyz': Dyz, 'Dzz': Dzz}


def compute_isotropic_tensor(shape, d_iso=0.5):
    """
    Uniform isotropic diffusion tensor.
    D = d_iso * Identity at every voxel. Fast, no computation needed.
    """
    ones  = np.ones(shape,  dtype=np.float32) * d_iso
    zeros = np.zeros(shape, dtype=np.float32)
    return {'Dxx': ones,  'Dxy': zeros, 'Dxz': zeros,
            'Dyy': ones,  'Dyz': zeros, 'Dzz': zeros}


def visualize_anisotropy(D, adc, slice_idx=None, output_path='anisotropy.png'):
    """
    Plot fractional anisotropy of D overlaid on ADC for one axial slice.
    Sanity check: the FA map should show some tissue structure.
    """
    import matplotlib.pyplot as plt

    if slice_idx is None:
        slice_idx = adc.shape[2] // 2

    mean_d = (D['Dxx'] + D['Dyy'] + D['Dzz']) / 3.0
    fa_num = ((D['Dxx'] - mean_d)**2 +
              (D['Dyy'] - mean_d)**2 +
              (D['Dzz'] - mean_d)**2)
    fa_den = (D['Dxx']**2 + D['Dyy']**2 + D['Dzz']**2 +
              2 * (D['Dxy']**2 + D['Dxz']**2 + D['Dyz']**2))
    fa     = np.sqrt(np.clip(1.5 * fa_num / (fa_den + 1e-8), 0, 1))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(adc[:,:,slice_idx].T, cmap='gray', origin='lower')
    axes[0].set_title(f'ADC — slice {slice_idx}')
    axes[0].axis('off')

    axes[1].imshow(adc[:,:,slice_idx].T, cmap='gray', origin='lower')
    im = axes[1].imshow(fa[:,:,slice_idx].T, cmap='hot',
                        alpha=0.6, origin='lower', vmin=0, vmax=1)
    axes[1].set_title('Fractional Anisotropy of D')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")
