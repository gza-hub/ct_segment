from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, WeightedRandomSampler


@dataclass(frozen=True)
class SampleRecord:
    patient_id: str
    split: str
    z_index: int
    is_positive: bool
    mask_pixels: int
    image_path: Path
    label_path: Path
    cluster_count: int


class LIDC2DSliceDataset(Dataset):
    """Loads the .npy slices emitted by prepare_dataset.py.

    Expected structure:
        dataset/lidc_2d/
          metadata.csv
          images/train/*.npy
          labels/train/*.npy
          images/val/*.npy
          labels/val/*.npy
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        resize: int | None = None,
        augment: bool = False,
        positive_only: bool = False,
    ) -> None:
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'")

        self.root = Path(root)
        self.split = split
        self.resize = resize
        self.augment = augment

        metadata_path = self.root / "metadata.csv"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Nem talalhato metadata.csv: {metadata_path}")

        self.records = self._load_records(metadata_path)
        self.records = [r for r in self.records if r.split == split]
        if positive_only:
            self.records = [r for r in self.records if r.is_positive]

        if not self.records:
            raise RuntimeError(
                f"Nincs egyetlen minta sem split={split} alatt. "
                f"Ellenorizd a dataset mappat: {self.root}"
            )

    def _load_records(self, metadata_path: Path) -> list[SampleRecord]:
        rows: list[SampleRecord] = []
        with metadata_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(
                    SampleRecord(
                        patient_id=row["patient_id"],
                        split=row["split"],
                        z_index=int(row["z_index"]),
                        is_positive=bool(int(row["is_positive"])),
                        mask_pixels=int(row["mask_pixels"]),
                        image_path=self.root / row["image_path"],
                        label_path=self.root / row["label_path"],
                        cluster_count=int(row.get("cluster_count", 0)),
                    )
                )
        return rows

    def __len__(self) -> int:
        return len(self.records)

    def _maybe_resize(self, image: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.resize is None:
            return image, mask

        size = (self.resize, self.resize)
        image = F.interpolate(image.unsqueeze(0), size=size, mode="bilinear", align_corners=False).squeeze(0)
        mask = F.interpolate(mask.unsqueeze(0), size=size, mode="nearest").squeeze(0)
        return image, mask

    def _maybe_augment(self, image: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.augment:
            return image, mask

        if random.random() < 0.5:
            image = torch.flip(image, dims=[2])
            mask = torch.flip(mask, dims=[2])

        if random.random() < 0.5:
            image = torch.flip(image, dims=[1])
            mask = torch.flip(mask, dims=[1])

        k = random.randint(0, 3)
        if k:
            image = torch.rot90(image, k=k, dims=[1, 2])
            mask = torch.rot90(mask, k=k, dims=[1, 2])

        return image, mask

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str | int]:
        record = self.records[index]

        image = np.load(record.image_path).astype(np.float32)
        mask = np.load(record.label_path).astype(np.float32)

        if image.ndim != 2 or mask.ndim != 2:
            raise ValueError(
                f"Minden mintanak 2D-nek kell lennie, de ezt kaptam: image={image.shape}, mask={mask.shape}"
            )

        image_t = torch.from_numpy(image).unsqueeze(0)  # [1, H, W]
        mask_t = torch.from_numpy(mask).unsqueeze(0)    # [1, H, W]

        image_t, mask_t = self._maybe_resize(image_t, mask_t)
        image_t, mask_t = self._maybe_augment(image_t, mask_t)

        return {
            "image": image_t,
            "mask": mask_t,
            "patient_id": record.patient_id,
            "z_index": record.z_index,
            "is_positive": int(record.is_positive),
            "mask_pixels": record.mask_pixels,
        }

    def positive_fraction(self) -> float:
        positives = sum(int(r.is_positive) for r in self.records)
        return positives / max(1, len(self.records))

    def make_weighted_sampler(self, pos_weight: float | None = None) -> WeightedRandomSampler:
        positives = sum(int(r.is_positive) for r in self.records)
        negatives = len(self.records) - positives

        if positives == 0 or negatives == 0:
            weights = [1.0] * len(self.records)
        else:
            if pos_weight is None:
                pos_w = negatives / positives
            else:
                pos_w = float(pos_weight)
            neg_w = 1.0
            weights = [pos_w if r.is_positive else neg_w for r in self.records]

        return WeightedRandomSampler(weights=weights, num_samples=len(weights), replacement=True)


def create_datasets(
    root: str | Path,
    resize: int | None = None,
    augment_train: bool = True,
    positive_only_train: bool = False,
) -> tuple[LIDC2DSliceDataset, LIDC2DSliceDataset]:
    train_ds = LIDC2DSliceDataset(
        root=root,
        split="train",
        resize=resize,
        augment=augment_train,
        positive_only=positive_only_train,
    )
    val_ds = LIDC2DSliceDataset(
        root=root,
        split="val",
        resize=resize,
        augment=False,
        positive_only=False,
    )
    return train_ds, val_ds


if __name__ == "__main__":
    root = Path("dataset/lidc_2d")
    if not root.exists():
        print(f"Dataset mappa nem talalhato: {root.resolve()}")
    else:
        train_ds, val_ds = create_datasets(root=root, resize=256)
        print("Train mintak:", len(train_ds))
        print("Val mintak:", len(val_ds))
        sample = train_ds[0]
        print("Image tensor:", sample["image"].shape, sample["image"].dtype)
        print("Mask tensor:", sample["mask"].shape, sample["mask"].dtype)
        print("Train pozitiv arany:", f"{100 * train_ds.positive_fraction():.2f}%")
