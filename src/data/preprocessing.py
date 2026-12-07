"""3D Multi-Modal MRI Preprocessing and Patch Extraction Utilities for BraTS."""

from typing import Tuple
import numpy as np


def normalize_multimodal_volume(volume: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Apply per-modality Z-score normalization over non-zero brain voxels.

    Background air voxels (all modalities == 0) remain strictly zero so skull-stripped
    boundaries do not skew intensity statistics.

    Args:
        volume: Float32 array of shape (C, D, H, W) representing C MRI modalities.
        eps: Numerical stability constant for standard deviation division.

    Returns:
        Normalized float32 array of shape (C, D, H, W).
    """
    normalized = np.zeros_like(volume, dtype=np.float32)
    brain_mask = np.any(volume > 0, axis=0)

    if not np.any(brain_mask):
        return normalized

    for c in range(volume.shape[0]):
        channel = volume[c]
        fg_voxels = channel[brain_mask]
        mean = float(np.mean(fg_voxels))
        std = float(np.std(fg_voxels))
        normalized[c][brain_mask] = (fg_voxels - mean) / (std + eps)

    return normalized


def remap_brats_labels(mask: np.ndarray) -> np.ndarray:
    """Remap BraTS ground-truth labels {0, 1, 2, 4} to contiguous indices {0, 1, 2, 3}.

    Label semantics:
        0: Background
        1: Necrotic and Non-Enhancing Tumor Core (NCR/NET)
        2: Peritumoral Edema (ED)
        3: GD-Enhancing Tumor (ET, originally label 4 in BraTS NIfTI masks)
    """
    remapped = mask.astype(np.int64).copy()
    remapped[remapped == 4] = 3
    return remapped


def extract_3d_patch(
    volume: np.ndarray,
    mask: np.ndarray,
    patch_size: Tuple[int, int, int] = (128, 128, 128),
    foreground_prob: float = 0.85,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract a 3D sub-volume patch with foreground-biased tumor centering.

    Args:
        volume: Array of shape (C, D, H, W).
        mask: Integer label array of shape (D, H, W).
        patch_size: Target spatial dimensions (pD, pH, pW).
        foreground_prob: Probability of centering patch around a tumor voxel.
        rng: Optional NumPy random Generator for reproducible sampling.

    Returns:
        Tuple of (image_patch, mask_patch) with shapes (C, pD, pH, pW) and (pD, pH, pW).
    """
    if rng is None:
        rng = np.random.default_rng()

    _, d, h, w = volume.shape
    pd, ph, pw = patch_size

    pad_d = max(0, pd - d)
    pad_h = max(0, ph - h)
    pad_w = max(0, pw - w)
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        volume = np.pad(volume, ((0, 0), (0, pad_d), (0, pad_h), (0, pad_w)), mode="constant")
        mask = np.pad(mask, ((0, pad_d), (0, pad_h), (0, pad_w)), mode="constant")
        _, d, h, w = volume.shape

    fg_coords = np.argwhere(mask > 0)
    use_foreground = (len(fg_coords) > 0) and (rng.random() < foreground_prob)

    if use_foreground:
        center = fg_coords[rng.integers(0, len(fg_coords))]
        z0 = int(np.clip(center[0] - pd // 2, 0, d - pd))
        y0 = int(np.clip(center[1] - ph // 2, 0, h - ph))
        x0 = int(np.clip(center[2] - pw // 2, 0, w - pw))
    else:
        z0 = int(rng.integers(0, d - pd + 1))
        y0 = int(rng.integers(0, h - ph + 1))
        x0 = int(rng.integers(0, w - pw + 1))

    img_patch = volume[:, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw]
    msk_patch = mask[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw]
    return img_patch, msk_patch
