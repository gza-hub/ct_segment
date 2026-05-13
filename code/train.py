from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import create_datasets
from model import UNet2D


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "code" else SCRIPT_DIR
DEFAULT_DATASET_ROOT = REPO_ROOT / "dataset" / "lidc_2d"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "runs" / "lidc_unet_baseline"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2D U-Net tanítás LIDC 2D CT-szeletekre.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=20, help="Végső epochszám. Resume esetén eddig megy tovább.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--resize", type=int, default=256, help="Ha megadod, minden szeletet erre a méretre skáláz.")
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--no-augment", action="store_true")

    # A pozitív szeletek ritkák, ezért alapból aktív a túlmintavételezés.
    parser.add_argument("--no-weighted-sampler", action="store_true", help="Kikapcsolja a pozitív szeletek túlmintavételezését.")
    parser.add_argument(
        "--pos-sampler-weight",
        type=float,
        default=None,
        help=(
            "Pozitív szeletek súlya a samplerben. Ha nincs megadva, automatikus érték: "
            "negatív_szeletek / pozitív_szeletek."
        ),
    )
    parser.add_argument("--positive-only-train", action="store_true", help="Csak pozitív tanító szeleteket használ. Főleg hibakereséshez.")

    # A Dice+Focal loss jobban kezeli a kis objektumokat és az osztály-imbalance problémát,
    # ezért ez lett az új alapértelmezett veszteség.
    parser.add_argument(
        "--loss",
        type=str,
        default="dice_focal",
        choices=["dice_bce", "dice_bce_pos_weight", "dice_focal"],
        help="Tanítási veszteség. Alap: dice_focal.",
    )
    parser.add_argument("--bce-pos-weight", type=float, default=3.0, help="Pozitív pixelek súlya dice_bce_pos_weight esetén.")
    parser.add_argument("--focal-alpha", type=float, default=0.75, help="Focal loss pozitív osztály súlya.")
    parser.add_argument("--focal-gamma", type=float, default=2.0, help="Focal loss gamma paramétere.")
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--aux-loss-weight", type=float, default=1.0, help="BCE vagy Focal tag súlya a Dice mellett.")

    parser.add_argument(
        "--selection-metric",
        type=str,
        default="balanced",
        choices=["val_dice", "val_pos_dice", "balanced"],
        help=(
            "Melyik validációs metrika alapján mentse a best_model.pt-t. "
            "balanced = pozitív Dice * (1 - negatív fals pozitív arány)."
        ),
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint folytatáshoz.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_checkpoint_for_resume(path: Path, device: torch.device) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Resume checkpoint nem található: {path}")
    return torch.load(path, map_location=device, weights_only=False)


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits).flatten(1)
    targets = targets.flatten(1)
    intersection = (probs * targets).sum(dim=1)
    denom = probs.sum(dim=1) + targets.sum(dim=1)
    dice = (2.0 * intersection + smooth) / (denom + smooth)
    return 1.0 - dice.mean()


class DiceBCELoss(nn.Module):
    def __init__(
        self,
        smooth: float = 1e-6,
        pos_weight: float | None = None,
        dice_weight: float = 1.0,
        bce_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.smooth = smooth
        self.dice_weight = float(dice_weight)
        self.bce_weight = float(bce_weight)
        if pos_weight is None:
            self.register_buffer("pos_weight", None)
        else:
            self.register_buffer("pos_weight", torch.tensor([float(pos_weight)], dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        dice = soft_dice_loss(logits, targets, smooth=self.smooth)
        bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=self.pos_weight)
        return self.dice_weight * dice + self.bce_weight * bce


class DiceFocalLoss(nn.Module):
    def __init__(
        self,
        smooth: float = 1e-6,
        alpha: float = 0.75,
        gamma: float = 2.0,
        dice_weight: float = 1.0,
        focal_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.smooth = smooth
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.dice_weight = float(dice_weight)
        self.focal_weight = float(focal_weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        dice = soft_dice_loss(logits, targets, smooth=self.smooth)

        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal = alpha_t * torch.pow(1.0 - p_t, self.gamma) * bce
        return self.dice_weight * dice + self.focal_weight * focal.mean()


def build_criterion(args: argparse.Namespace) -> nn.Module:
    if args.loss == "dice_bce":
        return DiceBCELoss(dice_weight=args.dice_weight, bce_weight=args.aux_loss_weight)
    if args.loss == "dice_bce_pos_weight":
        return DiceBCELoss(
            pos_weight=args.bce_pos_weight,
            dice_weight=args.dice_weight,
            bce_weight=args.aux_loss_weight,
        )
    if args.loss == "dice_focal":
        return DiceFocalLoss(
            alpha=args.focal_alpha,
            gamma=args.focal_gamma,
            dice_weight=args.dice_weight,
            focal_weight=args.aux_loss_weight,
        )
    raise ValueError(f"Ismeretlen loss: {args.loss}")


@torch.no_grad()
def batch_metrics_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-6,
) -> dict[str, float]:
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).float().flatten(1)
    targets = targets.float().flatten(1)

    pred_pixels = preds.sum(dim=1)
    gt_pixels = targets.sum(dim=1)
    intersection = (preds * targets).sum(dim=1)
    denom = pred_pixels + gt_pixels

    dice = (2.0 * intersection + eps) / (denom + eps)
    dice[denom == 0] = 1.0

    positive = gt_pixels > 0
    negative = gt_pixels == 0
    negative_fp = torch.logical_and(negative, pred_pixels > 0)

    return {
        "items": float(targets.size(0)),
        "dice_sum": float(dice.sum().item()),
        "positive_items": float(positive.sum().item()),
        "positive_dice_sum": float(dice[positive].sum().item()) if positive.any() else 0.0,
        "negative_items": float(negative.sum().item()),
        "negative_fp_items": float(negative_fp.sum().item()),
        "negative_pred_pixels_sum": float(pred_pixels[negative].sum().item()) if negative.any() else 0.0,
    }


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    threshold: float,
) -> dict[str, float | None]:
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    total_items = 0.0
    total_dice_sum = 0.0
    positive_items = 0.0
    positive_dice_sum = 0.0
    negative_items = 0.0
    negative_fp_items = 0.0
    negative_pred_pixels_sum = 0.0

    for batch in loader:
        images = batch["image"].to(device=device, dtype=torch.float32)
        masks = batch["mask"].to(device=device, dtype=torch.float32)

        if training:
            optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = criterion(logits, masks)

        if training:
            loss.backward()
            optimizer.step()

        batch_size = float(images.size(0))
        total_loss += float(loss.item()) * batch_size
        metrics = batch_metrics_from_logits(logits, masks, threshold=threshold)
        total_items += metrics["items"]
        total_dice_sum += metrics["dice_sum"]
        positive_items += metrics["positive_items"]
        positive_dice_sum += metrics["positive_dice_sum"]
        negative_items += metrics["negative_items"]
        negative_fp_items += metrics["negative_fp_items"]
        negative_pred_pixels_sum += metrics["negative_pred_pixels_sum"]

    mean_loss = total_loss / max(1.0, total_items)
    mean_dice = total_dice_sum / max(1.0, total_items)
    positive_dice = (positive_dice_sum / positive_items) if positive_items > 0 else None
    negative_fp_rate = (negative_fp_items / negative_items) if negative_items > 0 else None
    mean_negative_pred_pixels = (negative_pred_pixels_sum / negative_items) if negative_items > 0 else None

    return {
        "loss": mean_loss,
        "dice": mean_dice,
        "dice_positive": positive_dice,
        "negative_fp_rate": negative_fp_rate,
        "mean_negative_pred_pixels": mean_negative_pred_pixels,
        "positive_items": positive_items,
        "negative_items": negative_items,
    }


def metric_to_float(value: float | None, fallback: float = 0.0) -> float:
    if value is None:
        return fallback
    return float(value)


def compute_selection_score(metrics: dict[str, float | None], selection_metric: str) -> float:
    if selection_metric == "val_dice":
        return metric_to_float(metrics.get("dice"), fallback=-math.inf)
    if selection_metric == "val_pos_dice":
        return metric_to_float(metrics.get("dice_positive"), fallback=-math.inf)
    if selection_metric == "balanced":
        pos_dice = metrics.get("dice_positive")
        neg_fp_rate = metrics.get("negative_fp_rate")
        if pos_dice is None or neg_fp_rate is None:
            return metric_to_float(metrics.get("dice"), fallback=-math.inf)
        return float(pos_dice) * (1.0 - float(neg_fp_rate))
    raise ValueError(f"Ismeretlen selection metric: {selection_metric}")


def fmt_metric(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.4f}"


def save_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False, default=str)


def append_history_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if not args.dataset_root.exists():
        raise FileNotFoundError(
            f"Dataset mappa nem található: {args.dataset_root}\n"
            "Előbb futtasd a prepare_dataset.py scriptet."
        )

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds = create_datasets(
        root=args.dataset_root,
        resize=args.resize,
        augment_train=not args.no_augment,
        positive_only_train=args.positive_only_train,
    )

    sampler = None
    shuffle = True
    if not args.no_weighted_sampler:
        sampler = train_ds.make_weighted_sampler(pos_weight=args.pos_sampler_weight)
        shuffle = False

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = UNet2D(in_channels=1, out_channels=1, base_channels=args.base_channels).to(device)
    criterion = build_criterion(args)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    start_epoch = 1
    best_selection_score = -math.inf
    best_val_dice = -math.inf
    history: list[dict[str, Any]] = []

    if args.resume is not None:
        ckpt = load_checkpoint_for_resume(args.resume, device)

        model.load_state_dict(ckpt["model_state_dict"])

        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])

        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_dice = float(ckpt.get("best_val_dice", -math.inf))
        best_selection_score = float(ckpt.get("best_selection_score", best_val_dice))

        print(f"Resume checkpoint betöltve: {args.resume}")
        print(f"Folytatás innen: epoch {start_epoch}")
        print(f"Eddigi legjobb val_dice: {best_val_dice:.4f}")
        print(f"Eddigi legjobb selection score: {best_selection_score:.4f}")

        old_config = ckpt.get("config", {})
        if old_config:
            old_resize = old_config.get("resize", None)
            old_base_channels = old_config.get("base_channels", None)
            if old_resize != args.resize:
                print(f"Figyelem: a checkpoint resize={old_resize}, a mostani args.resize={args.resize}")
            if old_base_channels != args.base_channels:
                print(f"Figyelem: a checkpoint base_channels={old_base_channels}, a mostani args.base_channels={args.base_channels}")

    if start_epoch > args.epochs:
        print(
            f"Nincs teendő: a checkpoint már epoch {start_epoch - 1}-ig eljutott, "
            f"de --epochs={args.epochs}. Adj meg nagyobb végső epoch számot."
        )
        return

    config = vars(args).copy()
    config["device_resolved"] = str(device)
    config["train_size"] = len(train_ds)
    config["val_size"] = len(val_ds)
    config["train_positive_fraction"] = train_ds.positive_fraction()
    config["val_positive_fraction"] = val_ds.positive_fraction()
    config["weighted_sampler"] = not args.no_weighted_sampler
    save_json(args.output_dir / "config.json", config)

    print("Dataset root:", args.dataset_root)
    print("Output dir  :", args.output_dir)
    print("Device      :", device)
    print("Train size  :", len(train_ds), f"({100 * train_ds.positive_fraction():.2f}% pozitív)")
    print("Val size    :", len(val_ds), f"({100 * val_ds.positive_fraction():.2f}% pozitív)")
    print("Loss        :", args.loss)
    print("Sampler     :", "weighted" if sampler is not None else "shuffle")
    print("Best metric :", args.selection_metric)

    for epoch in range(start_epoch, args.epochs + 1):
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            threshold=args.threshold,
        )
        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            optimizer=None,
            device=device,
            threshold=args.threshold,
        )
        selection_score = compute_selection_score(val_metrics, args.selection_metric)
        best_val_dice = max(best_val_dice, metric_to_float(val_metrics.get("dice"), fallback=-math.inf))

        row = {
            "epoch": epoch,
            "train_loss": round(metric_to_float(train_metrics["loss"]), 6),
            "train_dice_all": round(metric_to_float(train_metrics["dice"]), 6),
            "train_dice_positive": None if train_metrics["dice_positive"] is None else round(float(train_metrics["dice_positive"]), 6),
            "train_neg_fp_rate": None if train_metrics["negative_fp_rate"] is None else round(float(train_metrics["negative_fp_rate"]), 6),
            "val_loss": round(metric_to_float(val_metrics["loss"]), 6),
            "val_dice_all": round(metric_to_float(val_metrics["dice"]), 6),
            "val_dice_positive": None if val_metrics["dice_positive"] is None else round(float(val_metrics["dice_positive"]), 6),
            "val_neg_fp_rate": None if val_metrics["negative_fp_rate"] is None else round(float(val_metrics["negative_fp_rate"]), 6),
            "val_mean_neg_pred_px": None
            if val_metrics["mean_negative_pred_pixels"] is None
            else round(float(val_metrics["mean_negative_pred_pixels"]), 6),
            "selection_metric": args.selection_metric,
            "selection_score": round(float(selection_score), 6),
        }
        history.append(row)
        append_history_csv(args.output_dir / "history.csv", history)

        print(
            f"[{epoch:03d}/{args.epochs:03d}] "
            f"train_loss={train_metrics['loss']:.4f} "
            f"train_pos_dice={fmt_metric(train_metrics['dice_positive'])} | "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_pos_dice={fmt_metric(val_metrics['dice_positive'])} "
            f"val_neg_fp={fmt_metric(val_metrics['negative_fp_rate'])} "
            f"score={selection_score:.4f}"
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_dice": best_val_dice,
            "selection_metric": args.selection_metric,
            "selection_score": selection_score,
            "best_selection_score": best_selection_score,
            "val_metrics": val_metrics,
            "config": config,
        }
        torch.save(checkpoint, args.output_dir / "last_model.pt")

        if selection_score > best_selection_score:
            best_selection_score = selection_score
            checkpoint["best_selection_score"] = best_selection_score
            torch.save(checkpoint, args.output_dir / "best_model.pt")
            print(
                "  -> új legjobb checkpoint mentve "
                f"({args.selection_metric}={best_selection_score:.4f}, "
                f"val_pos_dice={fmt_metric(val_metrics['dice_positive'])}, "
                f"val_neg_fp={fmt_metric(val_metrics['negative_fp_rate'])})"
            )

    print("\nKész.")
    print("Legjobb checkpoint:", args.output_dir / "best_model.pt")
    print("Utolsó checkpoint :", args.output_dir / "last_model.pt")
    print("Train history      :", args.output_dir / "history.csv")


if __name__ == "__main__":
    main()
