"""Training-time augmentation.

Uses Albumentations when it is installed (the usual case) and otherwise falls back
to an equivalent NumPy implementation, so the project still runs in a minimal
environment. Boxes are handled in COCO ``[x, y, w, h]`` pixel format throughout.
"""

from __future__ import annotations

import logging
from typing import List, Sequence, Tuple

import numpy as np

LOGGER = logging.getLogger("helmet_det")

try:  # pragma: no cover - availability depends on the environment
    import albumentations as A

    _HAS_ALBUMENTATIONS = True
except Exception:  # pragma: no cover
    A = None
    _HAS_ALBUMENTATIONS = False


BoxList = List[List[float]]


class NumpyAugment:
    """Dependency-free fallback: horizontal flip + brightness/contrast/saturation jitter."""

    def __init__(
        self,
        hflip: float = 0.5,
        brightness_contrast: float = 0.3,
        hue_saturation: float = 0.2,
        seed: int | None = None,
    ) -> None:
        self.hflip = hflip
        self.brightness_contrast = brightness_contrast
        self.hue_saturation = hue_saturation
        self.rng = np.random.default_rng(seed)

    def __call__(
        self, image: np.ndarray, boxes: BoxList, labels: Sequence[int]
    ) -> Tuple[np.ndarray, BoxList, List[int]]:
        boxes = [list(map(float, b)) for b in boxes]
        labels = list(labels)
        height, width = image.shape[:2]

        if self.rng.random() < self.hflip:
            image = np.ascontiguousarray(image[:, ::-1])
            boxes = [[width - (x + w), y, w, h] for x, y, w, h in boxes]

        if self.rng.random() < self.brightness_contrast:
            brightness = 1.0 + self.rng.uniform(-0.2, 0.2)
            contrast = 1.0 + self.rng.uniform(-0.2, 0.2)
            arr = image.astype(np.float32)
            mean = arr.mean()
            arr = (arr - mean) * contrast + mean * brightness
            image = np.clip(arr, 0, 255).astype(np.uint8)

        if self.rng.random() < self.hue_saturation:
            arr = image.astype(np.float32)
            grey = arr.mean(axis=2, keepdims=True)
            saturation = 1.0 + self.rng.uniform(-0.25, 0.25)
            image = np.clip(grey + (arr - grey) * saturation, 0, 255).astype(np.uint8)

        return image, boxes, labels


class AlbumentationsAugment:
    """Albumentations pipeline kept intentionally conservative.

    Heads and helmets are small objects, so aggressive cropping throws away a large
    share of the positives; flips and photometric jitter are the safe wins here.
    """

    def __init__(
        self,
        hflip: float = 0.5,
        brightness_contrast: float = 0.3,
        hue_saturation: float = 0.2,
        blur: float = 0.0,
        safe_crop: float = 0.0,
        crop_size: int = 480,
        min_visibility: float = 0.2,
        min_area: float = 4.0,
    ) -> None:
        transforms = []
        if safe_crop > 0:
            transforms.append(
                A.RandomSizedBBoxSafeCrop(height=crop_size, width=crop_size, p=safe_crop)
            )
        if hflip > 0:
            transforms.append(A.HorizontalFlip(p=hflip))
        if brightness_contrast > 0:
            transforms.append(
                A.RandomBrightnessContrast(
                    brightness_limit=0.2, contrast_limit=0.2, p=brightness_contrast
                )
            )
        if hue_saturation > 0:
            transforms.append(
                A.HueSaturationValue(
                    hue_shift_limit=8, sat_shift_limit=20, val_shift_limit=10, p=hue_saturation
                )
            )
        if blur > 0:
            transforms.append(A.GaussNoise(p=blur))

        self.pipeline = A.Compose(
            transforms,
            bbox_params=A.BboxParams(
                format="coco",
                label_fields=["category"],
                min_visibility=min_visibility,
                min_area=min_area,
                clip=True,
            ),
        )

    def __call__(
        self, image: np.ndarray, boxes: BoxList, labels: Sequence[int]
    ) -> Tuple[np.ndarray, BoxList, List[int]]:
        if not boxes:
            # Albumentations needs at least the keys present; an empty list is valid.
            out = self.pipeline(image=image, bboxes=[], category=[])
            return out["image"], [], []
        out = self.pipeline(image=image, bboxes=boxes, category=list(labels))
        return (
            out["image"],
            [list(map(float, b)) for b in out["bboxes"]],
            [int(c) for c in out["category"]],
        )


def build_train_transform(augment_cfg: dict | None):
    """Return a callable ``(image, boxes, labels) -> (image, boxes, labels)`` or None."""
    cfg = dict(augment_cfg or {})
    if not cfg.get("enabled", True):
        LOGGER.info("Augmentation disabled.")
        return None

    backend = str(cfg.get("backend", "albumentations")).lower()
    kwargs = {
        "hflip": float(cfg.get("hflip", 0.5)),
        "brightness_contrast": float(cfg.get("brightness_contrast", 0.3)),
        "hue_saturation": float(cfg.get("hue_saturation", 0.2)),
    }

    if backend == "albumentations":
        if not _HAS_ALBUMENTATIONS:
            LOGGER.warning("Albumentations not installed -> using the NumPy fallback.")
            return NumpyAugment(**kwargs)
        try:
            aug = AlbumentationsAugment(
                blur=float(cfg.get("blur", 0.0)),
                safe_crop=float(cfg.get("safe_crop", 0.0)),
                crop_size=int(cfg.get("crop_size", 480)),
                min_visibility=float(cfg.get("min_visibility", 0.2)),
                min_area=float(cfg.get("min_area", 4.0)),
                **kwargs,
            )
            LOGGER.info("Augmentation backend: albumentations (%s)", A.__version__)
            return aug
        except Exception as exc:  # pragma: no cover - guards API drift between versions
            LOGGER.warning("Albumentations pipeline failed to build (%s) -> NumPy fallback.", exc)
            return NumpyAugment(**kwargs)

    LOGGER.info("Augmentation backend: numpy")
    return NumpyAugment(**kwargs)
