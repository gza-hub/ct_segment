from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

try:
    import pydicom
except ImportError:  # pydicom is only required for direct DICOM input.
    pydicom = None


DEFAULT_WINDOW_CENTER = -600.0
DEFAULT_WINDOW_WIDTH = 1500.0


def dicom_to_hu(ds: Any) -> np.ndarray:
    """Return a DICOM slice converted to Hounsfield Units.

    CT models are trained on comparable intensity values. The raw DICOM
    pixel_array is not always comparable by itself, therefore RescaleSlope and
    RescaleIntercept must be applied before windowing/normalization.
    """
    image = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    return image * slope + intercept


def read_dicom_hu(path: str | Path) -> np.ndarray:
    """Read one DICOM file and return a 2D HU image."""
    if pydicom is None:
        raise ImportError("A DICOM beolvasáshoz telepíteni kell a pydicom csomagot: pip install pydicom")
    ds = pydicom.dcmread(str(path))
    image_hu = dicom_to_hu(ds)
    if image_hu.ndim != 2:
        raise ValueError(f"Csak 2D DICOM szelet tamogatott, ezt kaptam: {image_hu.shape}")
    return image_hu.astype(np.float32)


def window_and_normalize(
    image_hu: np.ndarray,
    center: float = DEFAULT_WINDOW_CENTER,
    width: float = DEFAULT_WINDOW_WIDTH,
) -> np.ndarray:
    """Clip a HU image to a CT window and normalize it to [0, 1]."""
    if width <= 0:
        raise ValueError("A window width ertekenek pozitivnak kell lennie.")

    low = center - width / 2.0
    high = center + width / 2.0
    image = np.clip(image_hu.astype(np.float32), low, high)
    image = (image - low) / (high - low)
    return image.astype(np.float32)


def make_lung_mask(
    image_hu: np.ndarray,
    threshold_hu: float = -320.0,
    min_area_fraction: float = 0.005,
    max_components: int = 2,
    close_iterations: int = 2,
    dilate_iterations: int = 2,
) -> np.ndarray:
    """Create a conservative 2D lung-region mask from one CT slice.

    The mask is intended for post-processing, not as a replacement for the
    neural network. If a usable lung component cannot be found, the function
    returns an all-one mask so it does not accidentally delete predictions.
    """
    try:
        import cv2
    except ImportError:
        return np.ones(image_hu.shape, dtype=np.uint8)

    if image_hu.ndim != 2:
        raise ValueError(f"A tüdőmaszkhoz 2D kep kell, ezt kaptam: {image_hu.shape}")

    h, w = image_hu.shape
    min_area = int(h * w * min_area_fraction)

    air = (image_hu < threshold_hu).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(air, connectivity=8)

    candidates: list[tuple[int, int]] = []
    for label in range(1, num_labels):
        x, y, comp_w, comp_h, area = stats[label]
        touches_border = x <= 0 or y <= 0 or (x + comp_w) >= w or (y + comp_h) >= h
        if touches_border or area < min_area:
            continue
        candidates.append((int(area), label))

    if not candidates:
        return np.ones_like(air, dtype=np.uint8)

    candidates.sort(reverse=True)
    selected = [label for _, label in candidates[:max_components]]
    mask = np.isin(labels, selected).astype(np.uint8)

    kernel_size = max(3, int(round(min(h, w) * 0.02)))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    if close_iterations > 0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=close_iterations)
    if dilate_iterations > 0:
        mask = cv2.dilate(mask, kernel, iterations=dilate_iterations)

    return (mask > 0).astype(np.uint8)


def make_lung_mask_from_normalized_lung_window(
    image: np.ndarray,
    center: float = DEFAULT_WINDOW_CENTER,
    width: float = DEFAULT_WINDOW_WIDTH,
    threshold_hu: float = -320.0,
) -> np.ndarray:
    """Create a lung mask from a normalized [0, 1] lung-window image.

    Dataset .npy images are usually already windowed and normalized, so they do
    not contain raw HU values. This helper reconstructs the approximate HU scale
    from the configured CT window and then reuses the same lung-mask logic used
    for DICOM inputs.
    """
    if image.ndim != 2:
        raise ValueError(f"A tüdőmaszkhoz 2D kep kell, ezt kaptam: {image.shape}")
    if width <= 0:
        raise ValueError("A window width ertekenek pozitivnak kell lennie.")

    low = center - width / 2.0
    image_hu_approx = image.astype(np.float32) * width + low
    return make_lung_mask(image_hu_approx, threshold_hu=threshold_hu)


def remove_small_components(mask: np.ndarray, min_area: int = 0) -> np.ndarray:
    """Remove connected components smaller than min_area pixels.

    This is useful for suppressing tiny false-positive islands after thresholding.
    Keep min_area at 0 to disable the filter. The function intentionally returns
    the original mask if OpenCV is unavailable.
    """
    if min_area <= 0:
        return (mask > 0).astype(np.uint8)

    try:
        import cv2
    except ImportError:
        return (mask > 0).astype(np.uint8)

    binary = (mask > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cleaned = np.zeros_like(binary, dtype=np.uint8)
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area >= int(min_area):
            cleaned[labels == label] = 1
    return cleaned

