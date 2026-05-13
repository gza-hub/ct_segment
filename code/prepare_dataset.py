from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import Iterable

import numpy as np

# pylidc + ujabb NumPy kompatibilitasi patch
if not hasattr(np, "int"):
    np.int = int
if not hasattr(np, "bool"):
    np.bool = bool
if not hasattr(np, "float"):
    np.float = float

import pylidc as pl
from pylidc.utils import consensus

from ct_preprocessing import window_and_normalize


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "code" else SCRIPT_DIR
DEFAULT_OUTPUT = REPO_ROOT / "dataset" / "lidc_2d"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LIDC-IDRI DICOM + pylidc annotaciokbol 2D slice datasetet keszit."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Kimeneti mappa. Alapertelmezett: {DEFAULT_OUTPUT}",
    )
    parser.add_argument(
        "--patient-ids",
        nargs="*",
        default=None,
        help="Csak ezeket a betegeket dolgozza fel. Pelda: LIDC-IDRI-0001 LIDC-IDRI-0002",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Legfeljebb ennyi beteget dolgozzon fel a szurt listabol.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validacios beteg-arany. Ha csak 1 beteg van, minden train-be megy.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Veletlen mag a splithez es az ures szeletek mintavetelehez.",
    )
    parser.add_argument(
        "--window-center",
        type=float,
        default=-600.0,
        help="CT ablak kozep. Tudohöz jo kezdes: -600.",
    )
    parser.add_argument(
        "--window-width",
        type=float,
        default=1500.0,
        help="CT ablak szelesseg. Tudohöz jo kezdes: 1500.",
    )
    parser.add_argument(
        "--clevel",
        type=float,
        default=0.5,
        help="Consensus szint a pylidc-hez.",
    )
    parser.add_argument(
        "--pad-xy",
        type=int,
        default=20,
        help="XY padding a consensus bbox korul.",
    )
    parser.add_argument(
        "--pad-z",
        type=int,
        default=0,
        help="Z padding a consensus bbox korul.",
    )
    parser.add_argument(
        "--keep-empty-ratio",
        type=float,
        default=0.15,
        help="Az ures szeletek hanyad reszet tartsuk meg. 0.0 = semmit, 1.0 = mindet.",
    )
    parser.add_argument(
        "--min-mask-pixels",
        type=int,
        default=1,
        help="Ennel kisebb maszk eseten a szelet uresnek tekintjuk.",
    )
    return parser.parse_args()


def ensure_dirs(base_dir: Path) -> dict[str, Path]:
    dirs = {
        "train_images": base_dir / "images" / "train",
        "train_labels": base_dir / "labels" / "train",
        "val_images": base_dir / "images" / "val",
        "val_labels": base_dir / "labels" / "val",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs



def select_scans(patient_ids: list[str] | None, limit: int | None) -> list[pl.Scan]:
    query = pl.query(pl.Scan)
    if patient_ids:
        scans = []
        for pid in patient_ids:
            scan = query.filter(pl.Scan.patient_id == pid).first()
            if scan is None:
                print(f"[WARN] Nem talalhato beteg: {pid}")
                continue
            scans.append(scan)
    else:
        scans = list(query)

    scans = sorted(scans, key=lambda s: s.patient_id)
    if limit is not None:
        scans = scans[:limit]
    return scans


def patient_split(scans: list[pl.Scan], val_ratio: float, seed: int) -> tuple[set[str], set[str]]:
    patient_ids = sorted({scan.patient_id for scan in scans})
    rng = random.Random(seed)
    rng.shuffle(patient_ids)

    if len(patient_ids) <= 1 or val_ratio <= 0:
        return set(patient_ids), set()

    val_count = max(1, int(round(len(patient_ids) * val_ratio)))
    val_count = min(val_count, len(patient_ids) - 1)

    val_ids = set(patient_ids[:val_count])
    train_ids = set(patient_ids[val_count:])
    return train_ids, val_ids


def build_full_mask(scan: pl.Scan, clevel: float, pad_xy: int, pad_z: int) -> tuple[np.ndarray, list[dict]]:
    vol = scan.to_volume()  # (H, W, Z)
    full_mask = np.zeros(vol.shape, dtype=np.uint8)
    cluster_infos: list[dict] = []

    try:
        clusters = scan.cluster_annotations()
    except Exception as exc:
        print(f"[WARN] {scan.patient_id}: cluster_annotations hiba: {exc}")
        clusters = []

    for cluster_idx, anns in enumerate(clusters):
        try:
            cmask, cbbox, _ = consensus(
                anns,
                clevel=clevel,
                pad=[(pad_xy, pad_xy), (pad_xy, pad_xy), (pad_z, pad_z)],
            )
        except Exception as exc:
            print(f"[WARN] {scan.patient_id}: cluster {cluster_idx} consensus hiba: {exc}")
            continue

        roi = full_mask[cbbox]
        roi[...] = np.maximum(roi, cmask.astype(np.uint8))

        cluster_infos.append(
            {
                "cluster_index": cluster_idx,
                "z_start": cbbox[2].start,
                "z_stop": cbbox[2].stop,
                "mask_voxels": int(cmask.sum()),
            }
        )

    return full_mask, cluster_infos


def save_sample(image: np.ndarray, mask: np.ndarray, image_path: Path, mask_path: Path) -> None:
    np.save(image_path, image.astype(np.float32))
    np.save(mask_path, mask.astype(np.uint8))


def iter_slices(vol: np.ndarray, mask_vol: np.ndarray) -> Iterable[tuple[int, np.ndarray, np.ndarray]]:
    for z in range(vol.shape[2]):
        yield z, vol[:, :, z], mask_vol[:, :, z]


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    scans = select_scans(args.patient_ids, args.limit)
    if not scans:
        raise RuntimeError("Nem talaltam feldolgozhato scan-t. Ellenorizd a pylidc.conf path beallitasat.")

    train_ids, val_ids = patient_split(scans, args.val_ratio, args.seed)
    dirs = ensure_dirs(args.output_dir)
    metadata_path = args.output_dir / "metadata.csv"

    print(f"Osszes scan: {len(scans)}")
    print(f"Train betegek: {len(train_ids)} | Val betegek: {len(val_ids)}")
    print(f"Kimenet: {args.output_dir}")

    saved_count = 0
    positive_count = 0
    empty_count = 0

    with metadata_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "patient_id",
                "split",
                "z_index",
                "is_positive",
                "mask_pixels",
                "image_path",
                "label_path",
                "cluster_count",
            ],
        )
        writer.writeheader()

        for scan_idx, scan in enumerate(scans, start=1):
            split = "train" if scan.patient_id in train_ids else "val"
            print(f"[{scan_idx}/{len(scans)}] Feldolgozas: {scan.patient_id} ({split})")

            vol = scan.to_volume().astype(np.float32)
            mask_vol, cluster_infos = build_full_mask(
                scan,
                clevel=args.clevel,
                pad_xy=args.pad_xy,
                pad_z=args.pad_z,
            )

            if split == "train":
                image_dir = dirs["train_images"]
                label_dir = dirs["train_labels"]
            else:
                image_dir = dirs["val_images"]
                label_dir = dirs["val_labels"]

            for z, image_hu, mask in iter_slices(vol, mask_vol):
                mask_pixels = int(mask.sum())
                is_positive = mask_pixels >= args.min_mask_pixels

                if not is_positive and rng.random() > args.keep_empty_ratio:
                    continue

                image = window_and_normalize(
                    image_hu,
                    center=args.window_center,
                    width=args.window_width,
                )

                sample_id = f"{scan.patient_id}_z{z:03d}"
                image_path = image_dir / f"{sample_id}.npy"
                mask_path = label_dir / f"{sample_id}.npy"
                save_sample(image, mask, image_path, mask_path)

                writer.writerow(
                    {
                        "patient_id": scan.patient_id,
                        "split": split,
                        "z_index": z,
                        "is_positive": int(is_positive),
                        "mask_pixels": mask_pixels,
                        "image_path": image_path.relative_to(args.output_dir).as_posix(),
                        "label_path": mask_path.relative_to(args.output_dir).as_posix(),
                        "cluster_count": len(cluster_infos),
                    }
                )

                saved_count += 1
                if is_positive:
                    positive_count += 1
                else:
                    empty_count += 1

    print("\nKeszen vagyunk.")
    print(f"Elmentett szeletek: {saved_count}")
    print(f"Pozitiv szeletek:   {positive_count}")
    print(f"Ures szeletek:      {empty_count}")
    print(f"Metadata:           {metadata_path}")


if __name__ == "__main__":
    main()
