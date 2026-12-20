"""Unit tests for MC Dropout decomposition, calibration metrics, and selective prediction."""

import unittest
import numpy as np
from src.evaluation.calibration import (
    compute_calibration_metrics,
    evaluate_selective_prediction,
)

class TestUncertaintyAndCalibration(unittest.TestCase):
    def test_perfect_calibration_has_zero_ece(self) -> None:
        probs = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)
        targets = np.array([0, 1, 2, 3], dtype=np.int64)
        metrics = compute_calibration_metrics(probs, targets, num_bins=10)
        self.assertAlmostEqual(metrics["ece"], 0.0, places=6)
        self.assertAlmostEqual(metrics["brier"], 0.0, places=6)

    def test_selective_prediction_improves_accuracy_when_abstaining_uncertain(self) -> None:
        preds = np.array([1, 1, 2, 0], dtype=np.int64)
        targets = np.array([1, 1, 1, 1], dtype=np.int64)  # Last 2 are errors
        uncertainty = np.array([0.05, 0.10, 0.85, 0.95], dtype=np.float64)

        curve = evaluate_selective_prediction(preds, targets, uncertainty, coverages=(1.0, 0.50))
        acc_full = curve[0]["accuracy"]
        acc_half = curve[1]["accuracy"]
        self.assertAlmostEqual(acc_full, 0.50, places=6)
        self.assertAlmostEqual(acc_half, 1.00, places=6)

if __name__ == "__main__":
    unittest.main()
