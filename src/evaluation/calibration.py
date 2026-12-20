"""Calibration metrics (ECE, NLL, Brier) and selective prediction evaluation."""

from typing import Dict, List, Sequence
import numpy as np

def compute_calibration_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    num_bins: int = 15,
    eps: float = 1e-8,
) -> Dict[str, object]:
    """Compute Expected Calibration Error (ECE), NLL, Brier score, and reliability bins.

    Args:
        probs: Predicted class probabilities of shape (N, C) or (B, C, D, H, W).
        targets: Integer ground-truth labels of shape (N,) or (B, D, H, W).
        num_bins: Number of equal-width confidence bins in.
        eps: Numerical stability floor for log-likelihood.

    Returns:
        Dictionary with `ece`, `nll`, `brier`, and per-bin `reliability` statistics.
    """
    if probs.ndim == 5:
        c = probs.shape[1]
        probs_flat = np.moveaxis(probs, 1, -1).reshape(-1, c)
        targets_flat = targets.reshape(-1)
    else:
        probs_flat = probs.reshape(-1, probs.shape[-1])
        targets_flat = targets.reshape(-1)

    n_samples, num_classes = probs_flat.shape
    confidences = np.max(probs_flat, axis=1)
    predictions = np.argmax(probs_flat, axis=1)
    accuracies = (predictions == targets_flat).astype(np.float64)

    # Negative Log-Likelihood
    true_class_probs = probs_flat[np.arange(n_samples), targets_flat]
    nll = float(-np.mean(np.log(np.clip(true_class_probs, eps, 1.0))))

    # Multi-class Brier Score
    one_hot = np.eye(num_classes, dtype=np.float64)[targets_flat]
    brier = float(np.mean(np.sum((probs_flat - one_hot) ** 2, axis=1)))

    # Expected Calibration Error & Reliability Diagram bins
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    bins_summary: List[Dict[str, float]] = []

    for b in range(num_bins):
        low, high = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            in_bin = (confidences >= low) & (confidences <= high)
        else:
            in_bin = (confidences > low) & (confidences <= high)

        count = int(np.sum(in_bin))
        if count > 0:
            bin_acc = float(np.mean(accuracies[in_bin]))
            bin_conf = float(np.mean(confidences[in_bin]))
            weight = count / float(n_samples)
            ece += weight * abs(bin_acc - bin_conf)
            bins_summary.append({
                "bin_lower": float(low),
                "bin_upper": float(high),
                "count": float(count),
                "avg_confidence": bin_conf,
                "avg_accuracy": bin_acc,
            })

    return {
        "ece": float(ece),
        "nll": nll,
        "brier": brier,
        "reliability": bins_summary,
    }

def evaluate_selective_prediction(
    predictions: np.ndarray,
    targets: np.ndarray,
    uncertainty: np.ndarray,
    coverages: Sequence[float] = (1.0, 0.95, 0.90, 0.85, 0.80, 0.70),
) -> List[Dict[str, float]]:
    """Evaluate voxel-wise accuracy and foreground Dice when abstaining on uncertain voxels."""
    preds_flat = predictions.reshape(-1)
    targs_flat = targets.reshape(-1)
    unc_flat = uncertainty.reshape(-1)

    order = np.argsort(unc_flat)  # Most certain voxels first
    n_total = len(order)
    results: List[Dict[str, float]] = []

    for cov in coverages:
        k = max(1, int(round(n_total * float(cov))))
        keep_idx = order[:k]
        p_sub = preds_flat[keep_idx]
        t_sub = targs_flat[keep_idx]

        acc = float(np.mean(p_sub == t_sub))
        p_fg = p_sub > 0
        t_fg = t_sub > 0
        inter = float(np.sum(p_fg & t_fg))
        denom = float(np.sum(p_fg) + np.sum(t_fg))
        wt_dice = (2.0 * inter + 1e-5) / (denom + 1e-5)

        results.append({
            "coverage": float(cov),
            "accuracy": acc,
            "wt_dice": float(wt_dice),
            "uncertainty_threshold": float(unc_flat[keep_idx[-1]]),
        })

    return results
