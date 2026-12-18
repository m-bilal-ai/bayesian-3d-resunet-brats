"""Reproducible training entrypoint with validation, best-checkpoint, and CSV logging."""

import argparse
import csv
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
    """Compute BraTS clinical region Dice scores: WT {1,2,3}, TC {1,3}, ET {3}."""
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


@torch.no_grad()
def evaluate_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    use_amp: bool,
    max_steps: int | None = None,
) -> dict:
    """Run deterministic validation pass on foreground-centered 3D patches."""
    model.eval()
    total_loss = wt_sum = tc_sum = et_sum = 0.0
    steps = 0

    for step, batch in enumerate(loader, start=1):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, masks)

        dice = compute_region_dice(logits, masks)
        total_loss += float(loss.item())
        wt_sum += dice["WT"]
        tc_sum += dice["TC"]
        et_sum += dice["ET"]
        steps += 1
        if max_steps and step >= max_steps:
            break

    denom = max(steps, 1)
    wt, tc, et = wt_sum / denom, tc_sum / denom, et_sum / denom
    return {"loss": total_loss / denom, "WT": wt, "TC": tc, "ET": et, "mean_dice": (wt + tc + et) / 3.0}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--run-name", type=str, default="bayesian_resunet3d")
    parser.add_argument("--log-dir", type=str, default="runs")
    parser.add_argument("--ckpt-dir", type=str, default=None)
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

    patch_size = tuple(cfg["data"]["patch_size"])
    train_ds = BraTS3DDataset(
        splits["train"], cfg["data"]["modalities"], patch_size,
        float(cfg["data"]["foreground_crop_prob"]), is_train=True, seed=seed,
    )
    val_ds = BraTS3DDataset(
        splits["val"], cfg["data"]["modalities"], patch_size,
        foreground_prob=1.0, is_train=True, seed=seed + 100,
    )

    bs = int(cfg["training"]["batch_size"])
    nw = int(cfg["data"]["num_workers"])
    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin)

    dropout_rate = float(cfg["model"]["dropout_rate"]) if args.dropout is None else args.dropout
    model = BayesianResUNet3D(
        int(cfg["model"]["in_channels"]),
        int(cfg["model"]["num_classes"]),
        int(cfg["model"]["base_channels"]),
        dropout_rate,
    ).to(device)
    total_p, train_p = count_trainable_parameters(model)
    print(f"Run: {args.run_name} | Dropout3d: {dropout_rate:.2f} | Params: {train_p:,} / {total_p:,}")

    criterion = DiceCELoss(
        int(cfg["model"]["num_classes"]),
        float(cfg["training"]["dice_weight"]),
        float(cfg["training"]["ce_weight"]),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["training"]["learning_rate"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )
    epochs = int(cfg["training"]["epochs"]) if args.epochs is None else args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    use_amp = bool(cfg["training"]["use_amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    grad_accum = int(cfg["training"]["grad_accum_steps"])

    ckpt_dir = Path(cfg["training"]["checkpoint_dir"] if args.ckpt_dir is None else args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    csv_path = log_dir / f"{args.run_name}_history.csv"
    fields = ["epoch", "lr", "train_loss", "val_loss", "val_WT", "val_TC", "val_ET", "val_mean_dice", "elapsed_s"]
    best_mean_dice = -1.0

    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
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

            train_loss = running_loss / max(steps_done, 1)
            val_m = evaluate_epoch(model, val_loader, criterion, device, use_amp, args.max_steps)
            lr_now = float(optimizer.param_groups[0]["lr"])
            scheduler.step()
            elapsed = time.time() - t0
            writer.writerow({
                "epoch": epoch, "lr": f"{lr_now:.8f}", "train_loss": f"{train_loss:.6f}",
                "val_loss": f"{val_m['loss']:.6f}", "val_WT": f"{val_m['WT']:.6f}",
                "val_TC": f"{val_m['TC']:.6f}", "val_ET": f"{val_m['ET']:.6f}",
                "val_mean_dice": f"{val_m['mean_dice']:.6f}", "elapsed_s": f"{elapsed:.2f}",
            })
            csv_file.flush()

            marker = ""
            if val_m["mean_dice"] > best_mean_dice:
                best_mean_dice = val_m["mean_dice"]
                torch.save(
                    {"epoch": epoch, "run_name": args.run_name, "dropout_rate": dropout_rate,
                     "val_metrics": val_m, "model_state_dict": model.state_dict(), "config": cfg},
                    ckpt_dir / f"{args.run_name}_best.pt",
                )
                marker = " *best*"

            print(
                f"Epoch {epoch:03d}/{epochs:03d} | lr={lr_now:.2e} | "
                f"tr_loss={train_loss:.4f} val_loss={val_m['loss']:.4f} | "
                f"WT={val_m['WT']:.4f} TC={val_m['TC']:.4f} ET={val_m['ET']:.4f} | "
                f"{elapsed:.1f}s{marker}",
                flush=True,
            )

    last_ckpt = ckpt_dir / f"{args.run_name}_last.pt"
    torch.save(
        {"epoch": epochs, "run_name": args.run_name, "dropout_rate": dropout_rate,
         "model_state_dict": model.state_dict(), "config": cfg},
        last_ckpt,
    )
    print(f"Saved CSV log: {csv_path}")
    print(f"Saved best checkpoint (mean Dice={best_mean_dice:.4f}) and last checkpoint: {last_ckpt}")


if __name__ == "__main__":
    main()


