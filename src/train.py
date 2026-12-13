"""Reproducible Mixed-Precision Training Pipeline for Deterministic & Bayesian 3D ResUNet."""

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Dict
import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from src.data.dataset import BraTS3DDataset, create_patient_splits, discover_brats_subjects
from src.evaluation.metrics import evaluate_brats_volume, predict_sliding_window_3d
from src.losses.dice_ce import SoftDiceCrossEntropyLoss
from src.models.bayesian_resunet3d import BayesianResUNet3D


def set_deterministic_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch CUDA backends."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def validate_epoch(
    model: BayesianResUNet3D,
    val_loader: DataLoader,
    device: torch.device,
    patch_size: tuple[int, int, int],
    max_val_subjects: int | None = None,
) -> Dict[str, float]:
    """Evaluate full-volume sliding-window Dice scores (WT, TC, ET) on validation cohort."""
    model.eval()
    metrics_accum = {"dice_WT": [], "dice_TC": [], "dice_ET": [], "dice_mean": []}

    for idx, batch in enumerate(val_loader):
        if max_val_subjects is not None and idx >= max_val_subjects:
            break
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].numpy()[0]

        probs = predict_sliding_window_3d(model, images, patch_size=patch_size, overlap=0.25)
        pred_mask = torch.argmax(probs, dim=1).cpu().numpy()[0]

        vol_metrics = evaluate_brats_volume(pred_mask, masks, compute_hd95=False)
        for k in metrics_accum:
            metrics_accum[k].append(vol_metrics[k])

    return {k: float(np.mean(v)) if v else 0.0 for k, v in metrics_accum.items()}


def train(config_path: str, mode: str = "bayesian", epochs_override: int | None = None) -> None:
    """Train either 'deterministic' (dropout=0.0) or 'bayesian' (MC Dropout3d) 3D ResUNet."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["experiment"]["seed"])
    set_deterministic_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dropout_rate = 0.0 if mode == "deterministic" else float(cfg["model"]["dropout_rate"])
    epochs = epochs_override if epochs_override is not None else int(cfg["training"]["epochs"])
    patch_size = tuple(cfg["data"]["patch_size"])

    subjects = discover_brats_subjects(cfg["data"]["dataset_root"])
    splits = create_patient_splits(
        subjects,
        train_ratio=float(cfg["data"]["split_ratios"]["train"]),
        val_ratio=float(cfg["data"]["split_ratios"]["val"]),
        seed=seed,
    )

    train_ds = BraTS3DDataset(
        splits["train"],
        modalities=cfg["data"]["modalities"],
        patch_size=patch_size,
        foreground_prob=float(cfg["data"]["foreground_crop_prob"]),
        is_train=True,
        seed=seed,
    )
    val_ds = BraTS3DDataset(
        splits["val"],
        modalities=cfg["data"]["modalities"],
        patch_size=patch_size,
        is_train=False,
        seed=seed,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["data"]["num_workers"]),
        pin_memory=True,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=1)

    model = BayesianResUNet3D(
        in_channels=int(cfg["model"]["in_channels"]),
        num_classes=int(cfg["model"]["num_classes"]),
        base_channels=int(cfg["model"]["base_channels"]),
        dropout_rate=dropout_rate,
    ).to(device)

    criterion = SoftDiceCrossEntropyLoss(
        num_classes=int(cfg["model"]["num_classes"]),
        dice_weight=float(cfg["training"]["dice_weight"]),
        ce_weight=float(cfg["training"]["ce_weight"]),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and cfg["training"]["use_amp"]))

    ckpt_dir = Path(cfg["training"]["checkpoint_dir"]) / mode
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = ckpt_dir / "training_log.csv"

    with open(ckpt_dir / "splits_manifest.json", "w", encoding="utf-8") as f:
        json.dump({k: [p.name for p in v] for k, v in splits.items()}, f, indent=2)

    best_val_dice = -1.0
    grad_accum = int(cfg["training"]["grad_accum_steps"])

    with open(log_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["epoch", "train_loss", "val_dice_WT", "val_dice_TC", "val_dice_ET", "val_dice_mean", "lr"])

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            optimizer.zero_grad(set_to_none=True)

            for step, batch in enumerate(train_loader, start=1):
                images = batch["image"].to(device, non_blocking=True)
                masks = batch["mask"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=(device.type == "cuda" and cfg["training"]["use_amp"])):
                    logits = model(images)
                    loss = criterion(logits, masks) / grad_accum

                scaler.scale(loss).backward()
                running_loss += float(loss.item()) * grad_accum

                if step % grad_accum == 0 or step == len(train_loader):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

            scheduler.step()
            avg_train_loss = running_loss / max(1, len(train_loader))

            if epoch % 5 == 0 or epoch == epochs:
                val_stats = validate_epoch(model, val_loader, device, patch_size, max_val_subjects=15)
            else:
                val_stats = {"dice_WT": 0.0, "dice_TC": 0.0, "dice_ET": 0.0, "dice_mean": 0.0}

            current_lr = float(optimizer.param_groups[0]["lr"])
            writer.writerow([
                epoch,
                f"{avg_train_loss:.5f}",
                f"{val_stats['dice_WT']:.4f}",
                f"{val_stats['dice_TC']:.4f}",
                f"{val_stats['dice_ET']:.4f}",
                f"{val_stats['dice_mean']:.4f}",
                f"{current_lr:.7f}",
            ])
            csv_file.flush()

            print(
                f"[{mode.upper()}] Epoch {epoch:03d}/{epochs:03d} | "
                f"Loss: {avg_train_loss:.4f} | "
                f"Val Dice (WT/TC/ET): {val_stats['dice_WT']:.4f} / "
                f"{val_stats['dice_TC']:.4f} / {val_stats['dice_ET']:.4f}"
            )

            if val_stats["dice_mean"] > best_val_dice:
                best_val_dice = val_stats["dice_mean"]
                torch.save(
                    {
                        "epoch": epoch,
                        "mode": mode,
                        "model_state_dict": model.state_dict(),
                        "val_metrics": val_stats,
                        "config": cfg,
                    },
                    ckpt_dir / "best_model.pt",
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Deterministic or Bayesian 3D ResUNet on BraTS2020.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--mode", type=str, choices=["deterministic", "bayesian"], default="bayesian")
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    train(config_path=args.config, mode=args.mode, epochs_override=args.epochs)
