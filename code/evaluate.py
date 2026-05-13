from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from dataset import LIDC2DSliceDataset
from infer import (
    DEFAULT_CHECKPOINT,
    DEFAULT_DATASET_ROOT,
    DEFAULT_MIN_OBJECT_AREA,
    DEFAULT_POSTPROCESS_LUNG_MASK,
    DEFAULT_THRESHOLD,
    load_model_for_inference,
    run_inference_on_image,
)


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "code" else SCRIPT_DIR
DEFAULT_EVAL_DIR = REPO_ROOT / "runs" / "lidc_eval"


def parse_thresholds(value: str) -> list[float]:
    thresholds = [float(x.strip()) for x in value.split(",") if x.strip()]
    if not thresholds:
        raise argparse.ArgumentTypeError("Legalabb egy threshold kell, peldaul: 0.5 vagy 0.5,0.6,0.7")
    for threshold in thresholds:
        if threshold < 0.0 or threshold > 1.0:
            raise argparse.ArgumentTypeError("A threshold erteke 0 es 1 kozott legyen.")
    return thresholds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validacios/test kiértékelés LIDC 2D U-Net modellhez.")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"])
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_EVAL_DIR)
    parser.add_argument("--thresholds", type=parse_thresholds, default=[DEFAULT_THRESHOLD])
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    postprocess_group = parser.add_mutually_exclusive_group()
    postprocess_group.add_argument("--postprocess-lung-mask", dest="postprocess_lung_mask", action="store_true")
    postprocess_group.add_argument("--no-postprocess-lung-mask", dest="postprocess_lung_mask", action="store_false")
    parser.set_defaults(postprocess_lung_mask=DEFAULT_POSTPROCESS_LUNG_MASK)
    parser.add_argument(
        "--min-object-area",
        type=int,
        default=DEFAULT_MIN_OBJECT_AREA,
        help="Predikció utáni komponensszűrés: ekkora pixelterület alatti objektumok törlése. 0 = kikapcsolva.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Gyors próba esetén ennyi mintára korlátozza a kiértékelést. 0 = teljes split.",
    )
    return parser.parse_args()


def compute_metrics(pred_mask: np.ndarray, true_mask: np.ndarray) -> dict[str, float | int]:
    pred = pred_mask.astype(bool)
    true = true_mask.astype(bool)

    tp = int(np.logical_and(pred, true).sum())
    fp = int(np.logical_and(pred, ~true).sum())
    fn = int(np.logical_and(~pred, true).sum())
    pred_pixels = int(pred.sum())
    gt_pixels = int(true.sum())

    dice_den = pred_pixels + gt_pixels
    dice = 1.0 if dice_den == 0 else (2.0 * tp) / dice_den

    iou_den = tp + fp + fn
    iou = 1.0 if iou_den == 0 else tp / iou_den

    precision_den = tp + fp
    precision = 1.0 if precision_den == 0 and gt_pixels == 0 else (tp / precision_den if precision_den else 0.0)

    recall_den = tp + fn
    recall = 1.0 if recall_den == 0 and pred_pixels == 0 else (tp / recall_den if recall_den else 0.0)

    return {
        "gt_pixels": gt_pixels,
        "pred_pixels": pred_pixels,
        "tp_pixels": tp,
        "fp_pixels": fp,
        "fn_pixels": fn,
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
    }


def safe_mean(values: list[float]) -> float | None:
    return float(mean(values)) if values else None


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    positives = [r for r in rows if r["gt_pixels"] > 0]
    negatives = [r for r in rows if r["gt_pixels"] == 0]
    negative_with_fp = [r for r in negatives if r["pred_pixels"] > 0]

    return {
        "samples": len(rows),
        "positive_slices": len(positives),
        "negative_slices": len(negatives),
        "mean_dice_all": safe_mean([r["dice"] for r in rows]),
        "mean_iou_all": safe_mean([r["iou"] for r in rows]),
        "mean_dice_positive": safe_mean([r["dice"] for r in positives]),
        "mean_iou_positive": safe_mean([r["iou"] for r in positives]),
        "mean_precision_positive": safe_mean([r["precision"] for r in positives]),
        "mean_recall_positive": safe_mean([r["recall"] for r in positives]),
        "false_positive_negative_slices": len(negative_with_fp),
        "false_positive_rate_negative_slices": (len(negative_with_fp) / len(negatives)) if negatives else None,
        "mean_pred_pixels_on_negative_slices": safe_mean([r["pred_pixels"] for r in negatives]),
        "mean_pred_pixels_on_positive_slices": safe_mean([r["pred_pixels"] for r in positives]),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model, config, device, checkpoint = load_model_for_inference(args.checkpoint, args.device)
    dataset = LIDC2DSliceDataset(root=args.dataset_root, split=args.split, resize=None, augment=False)
    records = dataset.records[: args.max_samples] if args.max_samples and args.max_samples > 0 else dataset.records

    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    print("Dataset       :", args.dataset_root)
    print("Split         :", args.split)
    print("Checkpoint    :", args.checkpoint)
    print("Device        :", device)
    print("Samples       :", len(records))
    print("Thresholds    :", ", ".join(str(t) for t in args.thresholds))
    print("Postprocess   :", args.postprocess_lung_mask)
    print("Min obj area  :", args.min_object_area)

    for threshold in args.thresholds:
        threshold_rows: list[dict[str, Any]] = []
        for i, record in enumerate(records, start=1):
            image = np.load(record.image_path).astype(np.float32)
            true_mask = np.load(record.label_path).astype(np.uint8)

            _, pred_mask = run_inference_on_image(
                model=model,
                config=config,
                image=image,
                threshold=threshold,
                device=device,
                image_hu=None,
                postprocess_lung_mask=args.postprocess_lung_mask,
                min_object_area=args.min_object_area,
            )
            metrics = compute_metrics(pred_mask, true_mask)
            row: dict[str, Any] = {
                "threshold": threshold,
                "index": i - 1,
                "patient_id": record.patient_id,
                "z_index": record.z_index,
                "is_positive_metadata": int(record.is_positive),
                "image_path": str(record.image_path),
                "label_path": str(record.label_path),
                **metrics,
            }
            threshold_rows.append(row)
            all_rows.append(row)

        summary = summarize(threshold_rows)
        summary_row: dict[str, Any] = {
            "threshold": threshold,
            "postprocess_lung_mask": bool(args.postprocess_lung_mask),
            "min_object_area": int(args.min_object_area),
            "checkpoint_best_val_dice": float(checkpoint.get("best_val_dice", -1.0)),
            **summary,
        }
        summaries.append(summary_row)
        mdp = summary_row["mean_dice_positive"]
        fpr = summary_row["false_positive_rate_negative_slices"]
        mdp_txt = f"{mdp:.4f}" if mdp is not None else "N/A"
        fpr_txt = f"{fpr:.4f}" if fpr is not None else "N/A"
        mean_neg_px = summary_row["mean_pred_pixels_on_negative_slices"]
        print(
            f"threshold={threshold:.3f} | pos Dice={mdp_txt} | "
            f"neg FP rate={fpr_txt} | mean neg pred px={mean_neg_px}"
        )

    csv_path = args.output_dir / f"eval_{args.split}_per_slice.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = list(all_rows[0].keys()) if all_rows else []
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    summary_path = args.output_dir / f"eval_{args.split}_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_root": str(args.dataset_root),
                "split": args.split,
                "checkpoint": str(args.checkpoint),
                "device": str(device),
                "thresholds": args.thresholds,
                "postprocess_lung_mask": bool(args.postprocess_lung_mask),
                "min_object_area": int(args.min_object_area),
                "summaries": summaries,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("Saved CSV     :", csv_path)
    print("Saved summary :", summary_path)


if __name__ == "__main__":
    main()
