"""Clinical BraTS Region Segmentation Metrics: Whole Tumor (WT), Tumor Core (TC), Enhancing Tumor (ET)."""

from typing import Dict
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
import torch


def compute_region_masks(mask: np.ndarray) -> Dict[str, np.ndarray]:
    """Convert contiguous multi-class BraTS mask {0, 1, 2, 3} into clinical binary regions.

    Regions:
        WT (Whole Tumor): labels {1, 2, 3} (NCR/NET + ED + ET)
        TC (Tumor Core):  labels {1, 3}    (NCR/NET + ET)
        ET (Enhancing):   label  {3}       (ET, remapped from BraTS label 4)
    """
    return {
        "WT": (mask > 0),
        "TC": np.isin(mask, (1, 3)),
        "ET": (mask == 3),
    }


def binary_dice_score(pred: np.ndarray, target: np.ndarray, eps: float = 1e-6) -> float:
    """Compute volumetric Dice Similarity Coefficient for binary 3D masks."""
    pred_b = pred.astype(bool)
    targ_b = target.astype(bool)
    pred_sum = int(np.sum(pred_b))
    targ_sum = int(np.sum(targ_b))

    if pred_sum == 0 and targ_sum == 0:
        return 1.0
    intersection = int(np.sum(pred_b & targ_b))
    return float((2.0 * intersection + eps) / (pred_sum + targ_sum + eps))


def binary_hausdorff95(
    pred: np.ndarray,
    target: np.ndarray,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> float:
    """Compute 95th-percentile symmetric Hausdorff Distance (HD95) in millimeters."""
    pred_b = pred.astype(bool)
    targ_b = target.astype(bool)

    if not np.any(pred_b) and not np.any(targ_b):
        return 0.0
    if not np.any(pred_b) or not np.any(targ_b):
        return 373.13  # Standard BraTS diagonal penalty when one mask is empty

    pred_surface = pred_b ^ binary_erosion(pred_b, border_value=0)
    targ_surface = targ_b ^ binary_erosion(targ_b, border_value=0)

    dt_targ = distance_transform_edt(~targ_surface, sampling=spacing)
    dt_pred = distance_transform_edt(~pred_surface, sampling=spacing)

    dist_pred_to_targ = dt_targ[pred_surface]
    dist_targ_to_pred = dt_pred[targ_surface]
    all_dists = np.concatenate([dist_pred_to_targ, dist_targ_to_pred])
    return float(np.percentile(all_dists, 95))


def evaluate_brats_volume(
    pred_mask: np.ndarray,
    target_mask: np.ndarray,
    compute_hd95: bool = False,
) -> Dict[str, float]:
    """Evaluate WT, TC, and ET Dice (and optional HD95) for a single 3D patient volume."""
    pred_regions = compute_region_masks(pred_mask)
    targ_regions = compute_region_masks(target_mask)

    results: Dict[str, float] = {}
    dice_vals = []
    for region in ("WT", "TC", "ET"):
        d = binary_dice_score(pred_regions[region], targ_regions[region])
        results[f"dice_{region}"] = d
        dice_vals.append(d)
        if compute_hd95:
            results[f"hd95_{region}"] = binary_hausdorff95(
                pred_regions[region], targ_regions[region]
            )

    results["dice_mean"] = float(np.mean(dice_vals))
    return results


@torch.no_grad()
def predict_sliding_window_3d(
    model: torch.nn.Module,
    volume: torch.Tensor,
    patch_size: tuple[int, int, int] = (128, 128, 128),
    overlap: float = 0.25,
    num_classes: int = 4,
) -> torch.Tensor:
    """Run memory-safe 3D sliding-window inference over a full MRI volume (1, C, D, H, W)."""
    _, _, d, h, w = volume.shape
    pd, ph, pw = patch_size
    sd = max(1, int(pd * (1.0 - overlap)))
    sh = max(1, int(ph * (1.0 - overlap)))
    sw = max(1, int(pw * (1.0 - overlap)))

    prob_map = torch.zeros((1, num_classes, d, h, w), device=volume.device, dtype=torch.float32)
    count_map = torch.zeros((1, 1, d, h, w), device=volume.device, dtype=torch.float32)

    z_starts = sorted(set(list(range(0, max(1, d - pd + 1), sd)) + [max(0, d - pd)]))
    y_starts = sorted(set(list(range(0, max(1, h - ph + 1), sh)) + [max(0, h - ph)]))
    x_starts = sorted(set(list(range(0, max(1, w - pw + 1), sw)) + [max(0, w - pw)]))

    for z0 in z_starts:
        for y0 in y_starts:
            for x0 in x_starts:
                patch = volume[:, :, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw]
                logits = model(patch)
                probs = torch.softmax(logits, dim=1)
                prob_map[:, :, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += probs
                count_map[:, :, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += 1.0

    return prob_map / count_map.clamp(min=1.0)
