from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from ct_preprocessing import (
    DEFAULT_WINDOW_CENTER,
    DEFAULT_WINDOW_WIDTH,
    make_lung_mask,
    make_lung_mask_from_normalized_lung_window,
    read_dicom_hu,
    remove_small_components,
    window_and_normalize,
)
from model import UNet2D


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "code" else SCRIPT_DIR
DEFAULT_CHECKPOINT = REPO_ROOT / "runs" / "lidc_unet_baseline" / "best_model.pt"
DEFAULT_DATASET_ROOT = REPO_ROOT / "dataset" / "lidc_2d"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "runs" / "lidc_inference"
DEFAULT_THRESHOLD = 0.7
DEFAULT_POSTPROCESS_LUNG_MASK = True
DEFAULT_MIN_OBJECT_AREA = 25


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="2D U-Net inferencia .npy, DICOM vagy dataset mintára.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-npy", type=Path, help="Bemeneti 2D .npy kép, már [0, 1] normalizálva.")
    source.add_argument("--input-dicom", type=Path, help="Bemeneti 2D CT DICOM szelet.")
    source.add_argument("--dataset-index", type=int, help="Mintasorszám a datasetből (metadata.csv / evaluate.py sorrend szerint).")
    source.add_argument("--dataset-file", type=str, help="Konkrét .npy fájlnév a dataset splitből, például LIDC-IDRI-0264_z120.npy.")

    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"])
    parser.add_argument("--mask-npy", type=Path, default=None, help="Opcionális ground-truth maszk a Dice számításhoz.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument(
        "--min-object-area",
        type=int,
        default=DEFAULT_MIN_OBJECT_AREA,
        help=(
            "Predikció utáni komponensszűrés: ekkora pixelterület alatti objektumok törlése. "
            "Alapértelmezés: 10, a validációs kompromisszum alapján. 0 = kikapcsolva."
        ),
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--window-center", type=float, default=DEFAULT_WINDOW_CENTER, help="DICOM bemenet CT ablakközepe.")
    parser.add_argument("--window-width", type=float, default=DEFAULT_WINDOW_WIDTH, help="DICOM bemenet CT ablakszélessége.")
    postprocess_group = parser.add_mutually_exclusive_group()
    postprocess_group.add_argument(
        "--postprocess-lung-mask",
        dest="postprocess_lung_mask",
        action="store_true",
        help=(
            "Bekapcsolja a tüdőmaszkos utófeldolgozást. "
            "Ez az alapértelmezett viselkedés."
        ),
    )
    postprocess_group.add_argument(
        "--no-postprocess-lung-mask",
        dest="postprocess_lung_mask",
        action="store_false",
        help="Kikapcsolja a tüdőmaszkos utófeldolgozást.",
    )
    parser.set_defaults(postprocess_lung_mask=DEFAULT_POSTPROCESS_LUNG_MASK)
    return parser.parse_args()


@torch.no_grad()
def dice_score(pred_mask: np.ndarray, true_mask: np.ndarray, eps: float = 1e-6) -> float:
    pred = pred_mask.astype(np.uint8)
    true = true_mask.astype(np.uint8)
    intersection = np.logical_and(pred == 1, true == 1).sum()
    denom = pred.sum() + true.sum()
    if denom == 0:
        return 1.0
    return float((2.0 * intersection + eps) / (denom + eps))


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint nem talalhato: {path}")
    return torch.load(path, map_location=device, weights_only=False)


def resolve_sample_from_dataset(
    dataset_root: Path,
    split: str,
    index: int | None = None,
    dataset_file: str | None = None,
) -> tuple[Path, Path | None]:
    """Resolve a dataset sample using the same metadata.csv order as evaluate.py."""
    from dataset import LIDC2DSliceDataset

    dataset = LIDC2DSliceDataset(root=dataset_root, split=split, resize=None, augment=False)

    if dataset_file is not None:
        wanted_name = Path(dataset_file).name
        matches = [record for record in dataset.records if record.image_path.name == wanted_name]
        if not matches:
            raise FileNotFoundError(f"Nem talaltam ilyen dataset fájlt split={split} alatt: {wanted_name}")
        record = matches[0]
    else:
        if index is None:
            raise ValueError("Adj meg --dataset-index vagy --dataset-file értéket.")
        if index < 0 or index >= len(dataset.records):
            raise IndexError(f"dataset-index kivul esik a tartomanyon: 0..{len(dataset.records)-1}")
        record = dataset.records[index]

    mask_path = record.label_path if record.label_path.exists() else None
    return record.image_path, mask_path


def load_image_and_optional_mask(
    args: argparse.Namespace,
) -> tuple[np.ndarray, Path, np.ndarray | None, Path | None, np.ndarray | None]:
    image_hu: np.ndarray | None = None

    if args.input_npy is not None:
        image_path = args.input_npy
        if not image_path.exists():
            raise FileNotFoundError(f"Bemeneti .npy nem talalhato: {image_path}")
        image = np.load(image_path).astype(np.float32)
        mask_path = args.mask_npy
    elif args.input_dicom is not None:
        image_path = args.input_dicom
        if not image_path.exists():
            raise FileNotFoundError(f"Bemeneti DICOM nem talalhato: {image_path}")
        image_hu = read_dicom_hu(image_path)
        image = window_and_normalize(image_hu, center=args.window_center, width=args.window_width)
        mask_path = args.mask_npy
    elif args.dataset_index is not None or args.dataset_file is not None:
        image_path, default_mask_path = resolve_sample_from_dataset(
            args.dataset_root, args.split, args.dataset_index, args.dataset_file
        )
        image = np.load(image_path).astype(np.float32)
        mask_path = args.mask_npy if args.mask_npy is not None else default_mask_path
    else:
        raise ValueError("Adj meg bemenetet: --input-npy, --input-dicom, --dataset-index vagy --dataset-file.")

    if image.ndim != 2:
        raise ValueError(f"A bemeneti kepnek 2D-nek kell lennie, ezt kaptam: {image.shape}")

    mask = None
    if mask_path is not None:
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask .npy nem talalhato: {mask_path}")
        mask = np.load(mask_path).astype(np.uint8)
        if mask.ndim != 2:
            raise ValueError(f"A maszk 2D kell legyen, ezt kaptam: {mask.shape}")

    return image, image_path, mask, mask_path, image_hu


def normalize_resize_value(value: Any) -> int | None:
    if value in (None, "None"):
        return None
    return int(value)


def build_model_from_checkpoint(checkpoint: dict[str, Any], device: torch.device) -> tuple[UNet2D, dict[str, Any]]:
    config = checkpoint.get("config", {})
    base_channels = int(config.get("base_channels", 32))
    model = UNet2D(in_channels=1, out_channels=1, base_channels=base_channels).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, config


def load_model_for_inference(
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT,
    device_arg: str = "auto",
) -> tuple[UNet2D, dict[str, Any], torch.device, dict[str, Any]]:
    device = resolve_device(device_arg)
    checkpoint = load_checkpoint(Path(checkpoint_path), device)
    model, config = build_model_from_checkpoint(checkpoint, device)
    return model, config, device, checkpoint


@torch.no_grad()
def predict_mask(
    model: UNet2D,
    image: np.ndarray,
    resize: int | None,
    threshold: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    orig_h, orig_w = image.shape

    x = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32)
    if resize is not None:
        x = F.interpolate(x, size=(resize, resize), mode="bilinear", align_corners=False)

    logits = model(x)
    probs = torch.sigmoid(logits)

    if resize is not None and (resize != orig_h or resize != orig_w):
        probs = F.interpolate(probs, size=(orig_h, orig_w), mode="bilinear", align_corners=False)

    prob_map = probs.squeeze().cpu().numpy().astype(np.float32)
    pred_mask = (prob_map >= threshold).astype(np.uint8)
    return prob_map, pred_mask


def run_inference_on_image(
    model: UNet2D,
    config: dict[str, Any],
    image: np.ndarray,
    threshold: float,
    device: torch.device,
    image_hu: np.ndarray | None = None,
    postprocess_lung_mask: bool = False,
    min_object_area: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    resize = normalize_resize_value(config.get("resize", None))
    prob_map, pred_mask = predict_mask(
        model=model,
        image=image,
        resize=resize,
        threshold=threshold,
        device=device,
    )

    if postprocess_lung_mask:
        if image_hu is not None:
            lung_mask = make_lung_mask(image_hu)
        else:
            lung_mask = make_lung_mask_from_normalized_lung_window(image)
        prob_map = (prob_map * lung_mask).astype(np.float32)
        pred_mask = (pred_mask * lung_mask).astype(np.uint8)

    if min_object_area > 0:
        pred_mask = remove_small_components(pred_mask, min_area=min_object_area)

    return prob_map, pred_mask


def save_visualization(
    image: np.ndarray,
    prob_map: np.ndarray,
    pred_mask: np.ndarray,
    out_path: Path,
    true_mask: np.ndarray | None = None,
) -> None:
    cols = 4 if true_mask is not None else 3
    fig, axes = plt.subplots(1, cols, figsize=(4 * cols, 4))
    if cols == 3:
        ax_img, ax_prob, ax_overlay = axes
    else:
        ax_img, ax_prob, ax_overlay, ax_gt = axes

    ax_img.imshow(image, cmap="gray")
    ax_img.set_title("Input image")
    ax_img.axis("off")

    ax_prob.imshow(prob_map, cmap="viridis")
    ax_prob.set_title("Pred. probability")
    ax_prob.axis("off")

    ax_overlay.imshow(image, cmap="gray")
    ax_overlay.imshow(pred_mask, alpha=0.35)
    ax_overlay.set_title("Pred. mask overlay")
    ax_overlay.axis("off")

    if true_mask is not None:
        ax_gt.imshow(image, cmap="gray")
        ax_gt.imshow(true_mask, alpha=0.35)
        ax_gt.set_title("GT mask overlay")
        ax_gt.axis("off")

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    model, config, device, checkpoint = load_model_for_inference(args.checkpoint, args.device)

    image, image_path, true_mask, mask_path, image_hu = load_image_and_optional_mask(args)
    resize = normalize_resize_value(config.get("resize", None))

    prob_map, pred_mask = run_inference_on_image(
        model=model,
        config=config,
        image=image,
        threshold=args.threshold,
        device=device,
        image_hu=image_hu,
        postprocess_lung_mask=args.postprocess_lung_mask,
        min_object_area=args.min_object_area,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem
    prob_path = args.output_dir / f"{stem}_prob.npy"
    pred_path = args.output_dir / f"{stem}_pred.npy"
    viz_path = args.output_dir / f"{stem}_overlay.png"
    meta_path = args.output_dir / f"{stem}_inference.json"

    np.save(prob_path, prob_map)
    np.save(pred_path, pred_mask)
    save_visualization(image=image, prob_map=prob_map, pred_mask=pred_mask, out_path=viz_path, true_mask=true_mask)

    result: dict[str, Any] = {
        "image_path": str(image_path),
        "mask_path": str(mask_path) if mask_path is not None else None,
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "threshold": args.threshold,
        "resize_from_training": resize,
        "postprocess_lung_mask": bool(args.postprocess_lung_mask),
        "min_object_area": int(args.min_object_area),
        "prediction_pixels": int(pred_mask.sum()),
        "prob_min": float(prob_map.min()),
        "prob_max": float(prob_map.max()),
        "prob_mean": float(prob_map.mean()),
        "best_val_dice": float(checkpoint.get("best_val_dice", -1.0)),
        "saved_prob_map": str(prob_path),
        "saved_pred_mask": str(pred_path),
        "saved_visualization": str(viz_path),
    }

    if true_mask is not None:
        result["gt_pixels"] = int(true_mask.sum())
        result["dice_vs_gt"] = dice_score(pred_mask, true_mask)

    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("Input image   :", image_path)
    if mask_path is not None:
        print("GT mask       :", mask_path)
    print("Checkpoint    :", args.checkpoint)
    print("Device        :", device)
    print("Resize(train) :", resize)
    print("Postprocess   :", args.postprocess_lung_mask)
    print("Min obj area  :", args.min_object_area)
    print("Pred pixels   :", int(pred_mask.sum()))
    if true_mask is not None:
        print("Dice vs GT    :", f"{result['dice_vs_gt']:.4f}")
    print("Saved prob    :", prob_path)
    print("Saved pred    :", pred_path)
    print("Saved overlay :", viz_path)
    print("Saved meta    :", meta_path)


if __name__ == "__main__":
    main()
