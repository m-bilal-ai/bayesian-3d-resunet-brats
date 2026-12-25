"""Full-volume 3D sliding-window test evaluation for Deterministic vs. Bayesian 3D ResUNet."""

import argparse
import csv
import json
from pathlib import Path
import time
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.data.dataset import BraTS3DDataset, create_patient_splits, discover_brats_subjects
from src.evaluation.calibration import compute_calibration_metrics, evaluate_selective_prediction
from src.models.bayesian_resunet3d import BayesianResUNet3D
from src.uncertainty.mc_dropout import mc_dropout_predict_3d

def _sliding_starts(dim_size: int, patch_size: int, stride: int) -> List[int]:
    if dim_size <= patch_size:
        return [0]
    starts = list(range(0, dim_size - patch_size + 1, stride))
    if starts[-1] != dim_size - patch_size:
        starts.append(dim_size - patch_size)
    return starts

@torch.no_grad()
def predict_full_volume(
    model: BayesianResUNet3D,
    volume: torch.Tensor,
    patch_size: Tuple[int, int, int] = (128, 128, 128),
    mc_samples: int = 1,
    device: torch.device = torch.device("cuda"),
    use_amp: bool = True,
) -> Dict[str, np.ndarray]:
    """Run overlapping 3D sliding-window inference over a full (C, D, H, W) MRI volume."""
    _, d, h, w = volume.shape
    pd, ph, pw = patch_size
    num_classes = model.head.out_channels

    pad_d, pad_h, pad_w = max(0, pd - d), max(0, ph - h), max(0, pw - w)
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        vol_padded = F.pad(volume.unsqueeze(0), (0, pad_w, 0, pad_h, 0, pad_d)).squeeze(0)
    else:
        vol_padded = volume

    _, d_p, h_p, w_p = vol_padded.shape
    z_starts = _sliding_starts(d_p, pd, stride=pd // 2)
    y_starts = _sliding_starts(h_p, ph, stride=ph // 2)
    x_starts = _sliding_starts(w_p, pw, stride=pw // 2)

    prob_acc = np.zeros((num_classes, d_p, h_p, w_p), dtype=np.float32)
    ent_acc = np.zeros((d_p, h_p, w_p), dtype=np.float32)
    epi_acc = np.zeros((d_p, h_p, w_p), dtype=np.float32)
    count_acc = np.zeros((d_p, h_p, w_p), dtype=np.float32)

    if mc_samples <= 1:
        model.eval()
    else:
        model.enable_mc_dropout()

    amp_enabled = use_amp and device.type == "cuda"

    for z0 in z_starts:
        for y0 in y_starts:
            for x0 in x_starts:
                patch = vol_padded[:, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw].unsqueeze(0).to(device)
                if mc_samples <= 1:
                    with torch.amp.autocast("cuda", enabled=amp_enabled):
                        logits = model(patch)
                        probs = F.softmax(logits.float(), dim=1)
                    ent = -torch.sum(probs * torch.log(probs.clamp(min=1e-8)), dim=1)
                    p_np = probs.squeeze(0).cpu().numpy()
                    e_np = ent.squeeze(0).cpu().numpy()
                    mi_np = np.zeros_like(e_np)
                else:
                    mc_out = mc_dropout_predict_3d(
                        model=model, volume=patch, mc_samples=mc_samples, use_amp=amp_enabled
                    )
                    p_np = mc_out["mean_probs"].squeeze(0).numpy()
                    e_np = mc_out["predictive_entropy"].squeeze(0).numpy()
                    mi_np = mc_out["epistemic_mi"].squeeze(0).numpy()

                prob_acc[:, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += p_np
                ent_acc[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += e_np
                epi_acc[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += mi_np
                count_acc[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += 1.0

    count_safe = np.maximum(count_acc, 1.0)
    mean_probs = (prob_acc / count_safe[None, ...])[:, :d, :h, :w]
    pred_entropy = (ent_acc / count_safe)[:d, :h, :w]
    epistemic_mi = (epi_acc / count_safe)[:d, :h, :w]
    pred_labels = np.argmax(mean_probs, axis=0).astype(np.int64)
    return {
        "mean_probs": mean_probs,
        "pred_labels": pred_labels,
        "predictive_entropy": pred_entropy,
        "epistemic_mi": epistemic_mi,
    }

def compute_volume_region_dice(preds: np.ndarray, targets: np.ndarray, eps: float = 1e-5) -> Dict[str, float]:
    regions = {
        "WT": (preds > 0, targets > 0),
        "TC": ((preds == 1) | (preds == 3), (targets == 1) | (targets == 3)),
        "ET": (preds == 3, targets == 3),
    }
    out: Dict[str, float] = {}
    for name, (p, t) in regions.items():
        inter = float(np.sum(p & t))
        denom = float(np.sum(p) + np.sum(t))
        out[name] = (2.0 * inter + eps) / (denom + eps)
    out["mean_dice"] = (out["WT"] + out["TC"] + out["ET"]) / 3.0
    return out

def load_checkpoint_model(ckpt_path: Path, cfg: dict, device: torch.device) -> BayesianResUNet3D:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    dropout_rate = float(ckpt.get("dropout_rate", cfg["model"]["dropout_rate"]))
    model = BayesianResUNet3D(
        in_channels=int(cfg["model"]["in_channels"]),
        num_classes=int(cfg["model"]["num_classes"]),
        base_channels=int(cfg["model"]["base_channels"]),
        dropout_rate=dropout_rate,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    return model

def evaluate_model_on_test_set(
    model_name: str,
    model: BayesianResUNet3D,
    test_ds: BraTS3DDataset,
    patch_size: Tuple[int, int, int],
    mc_samples: int,
    coverages: List[float],
    num_bins: int,
    device: torch.device,
    use_amp: bool,
    save_sample_npz: Path | None = None,
) -> Tuple[dict, List[dict]]:
    t0 = time.time()
    wt_list, tc_list, et_list, mean_list = [], [], [], []
    sampled_probs, sampled_targets, sampled_preds, sampled_unc = [], [], [], []
    rng = np.random.default_rng(42)

    for idx in range(len(test_ds)):
        sample = test_ds[idx]
        vol: torch.Tensor = sample["image"]
        mask_np: np.ndarray = sample["mask"].numpy()
        subj_id = str(sample["subject_id"])

        out = predict_full_volume(model, vol, patch_size, mc_samples, device, use_amp)
        dice = compute_volume_region_dice(out["pred_labels"], mask_np)
        wt_list.append(dice["WT"])
        tc_list.append(dice["TC"])
        et_list.append(dice["ET"])
        mean_list.append(dice["mean_dice"])

        brain_idx = np.flatnonzero(np.any(vol.numpy() > 0, axis=0).reshape(-1))
        chosen = rng.choice(brain_idx, size=40000, replace=False) if len(brain_idx) > 40000 else brain_idx
        c = out["mean_probs"].shape[0]
        sampled_probs.append(np.moveaxis(out["mean_probs"], 0, -1).reshape(-1, c)[chosen])
        sampled_targets.append(mask_np.reshape(-1)[chosen])
        sampled_preds.append(out["pred_labels"].reshape(-1)[chosen])
        sampled_unc.append(out["predictive_entropy"].reshape(-1)[chosen])

        if idx == 0 and save_sample_npz is not None:
            best_z = int(np.argmax(np.sum(mask_np > 0, axis=(1, 2))))
            np.savez_compressed(
                save_sample_npz,
                subject_id=subj_id,
                slice_z=best_z,
                flair_slice=vol[3, best_z].numpy(),
                t1ce_slice=vol[1, best_z].numpy(),
                gt_mask_slice=mask_np[best_z],
                pred_mask_slice=out["pred_labels"][best_z],
                predictive_entropy_slice=out["predictive_entropy"][best_z],
                epistemic_mi_slice=out["epistemic_mi"][best_z],
            )

        if (idx + 1) % 10 == 0 or (idx + 1) == len(test_ds):
            print(
                f"[{model_name}] Evaluated {idx + 1:02d}/{len(test_ds):02d} test patients | "
                f"running mean Dice={np.mean(mean_list):.4f} | {time.time() - t0:.1f}s",
                flush=True,
            )

    cal = compute_calibration_metrics(
        np.concatenate(sampled_probs, axis=0),
        np.concatenate(sampled_targets, axis=0),
        num_bins=num_bins,
    )
    sel_curve = evaluate_selective_prediction(
        np.concatenate(sampled_preds, axis=0),
        np.concatenate(sampled_targets, axis=0),
        np.concatenate(sampled_unc, axis=0),
        coverages=coverages,
    )
    for row in sel_curve:
        row["model"] = model_name

    summary = {
        "model": model_name,
        "mc_samples": mc_samples,
        "num_test_patients": len(test_ds),
        "WT_dice_mean": float(np.mean(wt_list)),
        "WT_dice_std": float(np.std(wt_list)),
        "TC_dice_mean": float(np.mean(tc_list)),
        "TC_dice_std": float(np.std(tc_list)),
        "ET_dice_mean": float(np.mean(et_list)),
        "ET_dice_std": float(np.std(et_list)),
        "mean_dice": float(np.mean(mean_list)),
        "ece": float(cal["ece"]),
        "nll": float(cal["nll"]),
        "brier": float(cal["brier"]),
        "reliability_bins": cal["reliability"],
        "eval_seconds": float(time.time() - t0),
    }
    return summary, sel_curve

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--det-ckpt", type=str, required=True)
    parser.add_argument("--bayes-ckpt", type=str, required=True)
    parser.add_argument("--mc-samples", type=int, default=20)
    parser.add_argument("--out-dir", type=str, default="/kaggle/working/eval_results")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["experiment"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg["training"]["use_amp"]) and device.type == "cuda"
    patch_size = tuple(cfg["data"]["patch_size"])

    subjects = discover_brats_subjects(cfg["data"]["dataset_root"])
    splits = create_patient_splits(
        subjects,
        train_ratio=float(cfg["data"]["split_ratios"]["train"]),
        val_ratio=float(cfg["data"]["split_ratios"]["val"]),
        seed=seed,
    )
    test_ds = BraTS3DDataset(
        subject_dirs=splits["test"],
        modalities=cfg["data"]["modalities"],
        patch_size=patch_size,
        is_train=False,
        seed=seed,
    )
    print(f"Loaded held-out test split: {len(test_ds)} patients (full 3D volumes)")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    coverages = [float(c) for c in cfg["uncertainty"]["selective_coverages"]]
    num_bins = int(cfg["uncertainty"]["ece_num_bins"])

    det_model = load_checkpoint_model(Path(args.det_ckpt), cfg, device)
    det_summary, det_curve = evaluate_model_on_test_set(
        "Deterministic_3D_ResUNet", det_model, test_ds, patch_size, 1, coverages, num_bins, device, use_amp
    )

    bayes_model = load_checkpoint_model(Path(args.bayes_ckpt), cfg, device)
    bayes_summary, bayes_curve = evaluate_model_on_test_set(
        "Bayesian_3D_ResUNet_MCD20", bayes_model, test_ds, patch_size, args.mc_samples,
        coverages, num_bins, device, use_amp, save_sample_npz=out_dir / "sample_patient_slices.npz"
    )

    summary_path = out_dir / "test_metrics_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"deterministic": det_summary, "bayesian": bayes_summary}, f, indent=2)

    curve_path = out_dir / "selective_prediction_curves.csv"
    with open(curve_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "coverage", "accuracy", "wt_dice", "uncertainty_threshold"])
        writer.writeheader()
        for row in det_curve + bayes_curve:
            writer.writerow(row)

    print("\n=== FINAL HELD-OUT TEST SET SUMMARY (N=55 PATIENTS) ===")
    for s in (det_summary, bayes_summary):
        print(
            f"{s['model']} | WT={s['WT_dice_mean']:.4f}+/-{s['WT_dice_std']:.4f} "
            f"TC={s['TC_dice_mean']:.4f}+/-{s['TC_dice_std']:.4f} "
            f"ET={s['ET_dice_mean']:.4f}+/-{s['ET_dice_std']:.4f} | "
            f"ECE={s['ece']:.4f} NLL={s['nll']:.4f} Brier={s['brier']:.4f}"
        )
    print(f"Saved summary: {summary_path}")
    print(f"Saved selective curves: {curve_path}")

if __name__ == "__main__":
    main()
