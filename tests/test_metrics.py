"""Unit tests for BraTS clinical region metrics (WT, TC, ET) and 3D sliding-window inference."""

import numpy as np
import torch
from src.evaluation.metrics import (
    evaluate_brats_volume,
    predict_sliding_window_3d,
)
from src.models.bayesian_resunet3d import BayesianResUNet3D


def test_evaluate_brats_volume_perfect_and_partial_overlap() -> None:
    target = np.zeros((16, 16, 16), dtype=np.int64)
    target[2:14, 2:14, 2:14] = 2  # Edema (WT only)
    target[4:12, 4:12, 4:12] = 1  # NCR/NET (WT + TC)
    target[6:10, 6:10, 6:10] = 3  # Enhancing (WT + TC + ET)

    perfect = evaluate_brats_volume(target, target, compute_hd95=True)
    assert abs(perfect["dice_WT"] - 1.0) < 1e-5
    assert abs(perfect["dice_TC"] - 1.0) < 1e-5
    assert abs(perfect["dice_ET"] - 1.0) < 1e-5
    assert perfect["hd95_WT"] == 0.0

    wt_only_pred = (target > 0).astype(np.int64) * 2
    partial = evaluate_brats_volume(wt_only_pred, target, compute_hd95=False)
    assert abs(partial["dice_WT"] - 1.0) < 1e-5
    assert partial["dice_ET"] < 1e-4


def test_predict_sliding_window_3d_output_probabilities() -> None:
    model = BayesianResUNet3D(in_channels=4, num_classes=4, base_channels=4, dropout_rate=0.0)
    model.eval()
    vol = torch.randn(1, 4, 40, 48, 48)
    probs = predict_sliding_window_3d(model, vol, patch_size=(32, 32, 32), overlap=0.25, num_classes=4)
    assert probs.shape == (1, 4, 40, 48, 48)
    assert torch.allclose(probs.sum(dim=1), torch.ones((1, 40, 48, 48)), atol=1e-4)
