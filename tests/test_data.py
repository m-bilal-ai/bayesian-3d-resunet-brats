"""Unit tests for 3D BraTS preprocessing, patch sampling, and patient-level splitting."""

from pathlib import Path
import numpy as np
from src.data.dataset import create_patient_splits
from src.data.preprocessing import (
    extract_3d_patch,
    normalize_multimodal_volume,
    remap_brats_labels,
)


def test_normalize_multimodal_volume_preserves_zero_background() -> None:
    rng = np.random.default_rng(42)
    vol = np.zeros((4, 32, 32, 32), dtype=np.float32)
    vol[:, 8:24, 8:24, 8:24] = rng.normal(loc=150.0, scale=40.0, size=(4, 16, 16, 16)).clip(min=1.0)

    normed = normalize_multimodal_volume(vol)
    assert normed.shape == (4, 32, 32, 32)
    assert np.all(normed[:, :8, :, :] == 0.0)
    for c in range(4):
        fg = normed[c, 8:24, 8:24, 8:24]
        assert abs(float(np.mean(fg))) < 1e-5
        assert abs(float(np.std(fg)) - 1.0) < 1e-4


def test_remap_brats_labels_maps_4_to_3() -> None:
    mask = np.array([[[0, 1], [2, 4]]], dtype=np.int64)
    remapped = remap_brats_labels(mask)
    assert set(np.unique(remapped).tolist()) == {0, 1, 2, 3}
    assert remapped[0, 1, 1] == 3


def test_extract_3d_patch_returns_exact_shape() -> None:
    vol = np.ones((4, 155, 240, 240), dtype=np.float32)
    mask = np.zeros((155, 240, 240), dtype=np.int64)
    mask[70:85, 110:130, 110:130] = 2

    img_p, msk_p = extract_3d_patch(vol, mask, patch_size=(128, 128, 128), foreground_prob=1.0)
    assert img_p.shape == (4, 128, 128, 128)
    assert msk_p.shape == (128, 128, 128)
    assert np.any(msk_p == 2)


def test_create_patient_splits_has_zero_leakage() -> None:
    subjects = [Path(f"/fake/BraTS20_Training_{i:03d}") for i in range(1, 370)]
    splits = create_patient_splits(subjects, train_ratio=0.70, val_ratio=0.15, seed=42)

    train_set = set(splits["train"])
    val_set = set(splits["val"])
    test_set = set(splits["test"])

    assert len(train_set) + len(val_set) + len(test_set) == 369
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)
