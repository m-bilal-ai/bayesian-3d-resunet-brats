"""Reproducible training and smoke-test entrypoint for BayesianResUNet3D on BraTS2020."""

import argparse
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from src.data.dataset import BraTS3DDataset, create_patient_splits, discover_brats_subjects
from src.losses.dice_ce import DiceCELoss
from src.models.bayesian_resunet3d import BayesianResUNet3D, count_trainable_parameters


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_region_dice(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-5) -> dict:
    preds = torch.argmax(logits, dim=1)
    regions = {
        "WT": (preds > 0, targets > 0),
        "TC": ((preds == 1) | (preds == 3), (targets == 1) | (targets == 3)),
        "ET": (preds == 3, targets == 3),
    }
    scores = {}
    for name, (p, t) in regions.items():
        inter = (p & t).sum().float()
        denom = p.sum().float() + t.sum().float()
        scores[name] = float(((2.0 * inter + eps) / (denom + eps)).item())
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--run-name", type=str, default="bayesian_resunet3d")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["experiment"]["seed"])
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    subjects = discover_brats_subjects(cfg["data"]["dataset_root"])
    splits = create_patient_splits(
        subjects,
        train_ratio=float(cfg["data"]["split_ratios"]["train"]),
        val_ratio=float(cfg["data"]["split_ratios"]["val"]),
        seed=seed,
    )
    print(f"Subjects -> train: {len(splits['train'])}, val: {len(splits['val'])}, test: {len(splits['test'])}")

    train_ds = BraTS3DDataset(
        subject_dirs=splits["train"],
        modalities=cfg["data"]["modalities"],
        patch_size=tuple(cfg["data"]["patch_size"]),
        foreground_prob=float(cfg["data"]["foreground_crop_prob"]),
        is_train=True,
        seed=seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["data"]["num_workers"]),
        pin_memory=torch.cuda.is_available(),
    )

    dropout_rate = float(cfg["model"]["dropout_rate"]) if args.dropout is None else args.dropout
    model = BayesianResUNet3D(
        in_channels=int(cfg["model"]["in_channels"]),
        num_classes=int(cfg["model"]["num_classes"]),
        base_channels=int(cfg["model"]["base_channels"]),
        dropout_rate=dropout_rate,
    ).to(device)
    total_p, train_p = count_trainable_parameters(model)
    print(f"Run: {args.run_name} | Dropout3d: {dropout_rate:.2f} | Params: {train_p:,} / {total_p:,}")

    criterion = DiceCELoss(
        num_classes=int(cfg["model"]["num_classes"]),
        dice_weight=float(cfg["training"]["dice_weight"]),
        ce_weight=float(cfg["training"]["ce_weight"]),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    use_amp = bool(cfg["training"]["use_amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    grad_accum = int(cfg["training"]["grad_accum_steps"])
    epochs = int(cfg["training"]["epochs"]) if args.epochs is None else args.epochs

    ckpt_dir = Path(cfg["training"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        steps_done = 0

        for step, batch in enumerate(train_loader, start=1):
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, masks) / grad_accum

            scaler.scale(loss).backward()
            if step % grad_accum == 0 or (args.max_steps and step == args.max_steps):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += float(loss.item()) * grad_accum
            steps_done += 1
            if args.max_steps and step >= args.max_steps:
                break

        region_dice = compute_region_dice(logits.detach(), masks.detach())
        elapsed = time.time() - t0
        print(
            f"Epoch {epoch:03d}/{epochs:03d} | steps={steps_done} | "
            f"loss={running_loss / max(steps_done, 1):.4f} | "
            f"WT={region_dice['WT']:.4f} TC={region_dice['TC']:.4f} ET={region_dice['ET']:.4f} | "
            f"{elapsed:.1f}s"
        )

    ckpt_path = ckpt_dir / f"{args.run_name}.pt"
    torch.save(
        {
            "run_name": args.run_name,
            "dropout_rate": dropout_rate,
            "model_state_dict": model.state_dict(),
            "config": cfg,
        },
        ckpt_path,
    )
    print(f"Saved checkpoint: {ckpt_path}")


if __name__ == "__main__":
    main()
    )
    print(f"Saved CSV log: {csv_path}")
    print(f"Saved best checkpoint (mean Dice={best_mean_dice:.4f}) and last checkpoint: {last_ckpt}")


if __name__ == "__main__":
    main()
