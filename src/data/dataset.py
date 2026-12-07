"""Patient-Stratified PyTorch Dataset for Multi-Modal 3D BraTS MRI Volumes."""

from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.preprocessing import (
    extract_3d_patch,
    normalize_multimodal_volume,
    remap_brats_labels,
)


def discover_brats_subjects(dataset_root: str | Path) -> List[Path]:
    """Discover and sort all valid labeled BraTS subject directories."""
    root = Path(dataset_root)
    if not root.exists():
        raise FileNotFoundError(f"BraTS dataset root not found: {root}")

    subjects = sorted(
        [
            p
            for p in root.iterdir()
            if p.is_dir() and any(p.glob("*_seg.nii*"))
        ]
    )
    if not subjects:
        raise RuntimeError(f"No labeled BraTS subject folders found inside {root}")
    return subjects


def create_patient_splits(
    subject_dirs: Sequence[Path],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[Path]]:
    """Create deterministic patient-level train/val/test splits with zero data leakage."""
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("Invalid split ratios; train_ratio + val_ratio must be < 1.0.")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(subject_dirs))

    n_total = len(subject_dirs)
    n_train = int(round(n_total * train_ratio))
    n_val = int(round(n_total * val_ratio))

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    return {
        "train": [subject_dirs[i] for i in train_idx],
        "val": [subject_dirs[i] for i in val_idx],
        "test": [subject_dirs[i] for i in test_idx],
    }


def _find_modality_file(subject_dir: Path, suffix: str) -> Path:
    """Locate .nii or .nii.gz file matching a specific BraTS modality suffix."""
    matches = sorted(subject_dir.glob(f"*_{suffix}.nii*"))
    if not matches:
        raise FileNotFoundError(f"Missing modality '{suffix}' in {subject_dir}")
    return matches[0]


class BraTS3DDataset(Dataset):
    """3D Multi-Modal BraTS Dataset supporting training patch crops and full-volume inference."""

    def __init__(
        self,
        subject_dirs: Sequence[Path],
        modalities: Sequence[str] = ("t1", "t1ce", "t2", "flair"),
        patch_size: Tuple[int, int, int] = (128, 128, 128),
        foreground_prob: float = 0.85,
        is_train: bool = True,
        seed: int = 42,
    ) -> None:
        self.subject_dirs = list(subject_dirs)
        self.modalities = list(modalities)
        self.patch_size = tuple(patch_size)
        self.foreground_prob = foreground_prob
        self.is_train = is_train
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.subject_dirs)

    def _load_subject(self, subject_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
        import nibabel as nib
        channels = []
        for mod in self.modalities:
            mod_path = _find_modality_file(subject_dir, mod)
            arr = nib.load(str(mod_path)).get_fdata(dtype=np.float32)
            # Reorient from (H, W, D) NIfTI convention to (D, H, W) PyTorch 3D convention
            arr = np.transpose(arr, (2, 0, 1))
            channels.append(arr)

        volume = np.stack(channels, axis=0)  # (C, D, H, W)
        volume = normalize_multimodal_volume(volume)

        seg_path = _find_modality_file(subject_dir, "seg")
        mask = nib.load(str(seg_path)).get_fdata(dtype=np.float32)
        mask = np.transpose(mask, (2, 0, 1))
        mask = remap_brats_labels(mask)
        return volume, mask

    def _augment_3d(
        self, volume: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply random axis-aligned 3D flips preserving anatomical symmetry."""
        for spatial_axis in (1, 2, 3):
            if self.rng.random() < 0.5:
                volume = np.flip(volume, axis=spatial_axis).copy()
                mask = np.flip(mask, axis=spatial_axis - 1).copy()
        return volume, mask

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        subject_dir = self.subject_dirs[idx]
        volume, mask = self._load_subject(subject_dir)

        if self.is_train:
            volume, mask = extract_3d_patch(
                volume=volume,
                mask=mask,
                patch_size=self.patch_size,
                foreground_prob=self.foreground_prob,
                rng=self.rng,
            )
            volume, mask = self._augment_3d(volume, mask)

        return {
            "image": torch.from_numpy(np.ascontiguousarray(volume)).float(),
            "mask": torch.from_numpy(np.ascontiguousarray(mask)).long(),
            "subject_id": subject_dir.name,
        }

