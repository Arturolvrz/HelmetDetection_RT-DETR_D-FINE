"""COCO-format dataset loading for the Hard Hat / helmet detection project.

The Roboflow export ships one ``_annotations.coco.json`` per split. Its category
list contains a placeholder supercategory (``Workers``, id 0) that carries no
annotations, so category ids are remapped to a contiguous 0..N-1 range before the
data ever reaches a model.
"""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence

import numpy as np
from PIL import Image, ImageOps
from torch.utils.data import Dataset

LOGGER = logging.getLogger("helmet_det")


@dataclass
class CategoryMapping:
    """Maps original COCO category ids to contiguous model label ids."""

    coco_id_to_label: Dict[int, int]
    id2label: Dict[int, str]

    @property
    def label2id(self) -> Dict[str, int]:
        return {name: idx for idx, name in self.id2label.items()}

    @property
    def num_labels(self) -> int:
        return len(self.id2label)

    @property
    def names(self) -> List[str]:
        return [self.id2label[i] for i in sorted(self.id2label)]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "coco_id_to_label": {str(k): v for k, v in self.coco_id_to_label.items()},
            "id2label": {str(k): v for k, v in self.id2label.items()},
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "CategoryMapping":
        return cls(
            coco_id_to_label={int(k): int(v) for k, v in payload["coco_id_to_label"].items()},
            id2label={int(k): str(v) for k, v in payload["id2label"].items()},
        )


def _read_coco(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def build_category_mapping(
    ann_file: Path,
    drop_categories: Sequence[str] = (),
    drop_empty: bool = True,
) -> CategoryMapping:
    """Derive the label space from a split (normally ``train``).

    Categories named in ``drop_categories`` are removed, and — when ``drop_empty``
    is set — so are categories that carry no annotation at all in this split.
    """
    raw = _read_coco(ann_file)
    counts = Counter(ann["category_id"] for ann in raw["annotations"])
    dropped_names = {name.lower() for name in drop_categories}

    kept = []
    for cat in sorted(raw["categories"], key=lambda c: c["id"]):
        if cat["name"].lower() in dropped_names:
            LOGGER.info("Dropping category %r (explicitly excluded).", cat["name"])
            continue
        if drop_empty and counts.get(cat["id"], 0) == 0:
            LOGGER.info("Dropping category %r (no annotations in %s).", cat["name"], ann_file.name)
            continue
        kept.append(cat)

    if not kept:
        raise ValueError(f"No categories survived filtering for {ann_file}")

    coco_id_to_label = {cat["id"]: idx for idx, cat in enumerate(kept)}
    id2label = {idx: cat["name"] for idx, cat in enumerate(kept)}
    LOGGER.info("Label space: %s", id2label)
    return CategoryMapping(coco_id_to_label=coco_id_to_label, id2label=id2label)


class CocoDetectionDataset(Dataset):
    """Returns raw RGB arrays plus COCO-style annotations.

    Image preprocessing (resize / normalise / pad) is deliberately *not* done here:
    it happens in the collator so that a single ``AutoImageProcessor`` governs it
    for every architecture we compare.
    """

    def __init__(
        self,
        image_dir: str | Path,
        ann_file: str | Path,
        category_mapping: CategoryMapping,
        transform: Callable | None = None,
        max_samples: int | None = None,
        skip_empty_images: bool = False,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.ann_file = Path(ann_file)
        self.category_mapping = category_mapping
        self.transform = transform

        raw = _read_coco(self.ann_file)
        # Deliberately not kept on the instance: spawn-based dataloader workers pickle
        # the dataset, and the raw COCO dict is tens of MB of nothing we need again.

        anns_by_image: Dict[int, List[dict]] = defaultdict(list)
        for ann in raw["annotations"]:
            if ann["category_id"] not in category_mapping.coco_id_to_label:
                continue
            anns_by_image[ann["image_id"]].append(ann)

        images = sorted(raw["images"], key=lambda im: im["id"])
        if skip_empty_images:
            images = [im for im in images if anns_by_image.get(im["id"])]
        if max_samples is not None:
            images = images[: int(max_samples)]

        self.images = images
        self.anns_by_image = anns_by_image
        # Provenance written by merge_datasets.py. Drives the per-source validation
        # metrics and the block bootstrap for video frames; None when absent.
        self.image_sources: Dict[int, str | None] = {im["id"]: im.get("source_dataset") for im in images}

        n_boxes = sum(len(anns_by_image.get(im["id"], [])) for im in images)
        LOGGER.info(
            "Loaded %s: %d images, %d boxes (%.1f boxes/image).",
            self.ann_file.parent.name,
            len(images),
            n_boxes,
            n_boxes / max(len(images), 1),
        )

    def __len__(self) -> int:
        return len(self.images)

    def _load_image(self, file_name: str) -> np.ndarray:
        with Image.open(self.image_dir / file_name) as img:
            img = ImageOps.exif_transpose(img)
            return np.asarray(img.convert("RGB"))

    def __getitem__(self, index: int) -> Dict[str, Any]:
        meta = self.images[index]
        image = self._load_image(meta["file_name"])
        height, width = image.shape[:2]

        boxes: List[List[float]] = []
        labels: List[int] = []
        for ann in self.anns_by_image.get(meta["id"], []):
            x, y, w, h = [float(v) for v in ann["bbox"]]
            # Clip to the image: Roboflow exports occasionally overshoot by a pixel.
            x0, y0 = max(0.0, x), max(0.0, y)
            x1, y1 = min(float(width), x + w), min(float(height), y + h)
            if x1 - x0 <= 1.0 or y1 - y0 <= 1.0:
                continue  # degenerate box, would produce NaNs in the GIoU loss
            boxes.append([x0, y0, x1 - x0, y1 - y0])
            labels.append(self.category_mapping.coco_id_to_label[ann["category_id"]])

        if self.transform is not None:
            image, boxes, labels = self.transform(image, boxes, labels)

        annotations = [
            {
                "image_id": meta["id"],
                "category_id": int(label),
                "bbox": [float(v) for v in box],
                "area": float(box[2] * box[3]),
                "iscrowd": 0,
            }
            for box, label in zip(boxes, labels)
        ]

        return {
            "image": image,
            "annotations": {"image_id": meta["id"], "annotations": annotations},
            "file_name": meta["file_name"],
        }


class CocoCollator:
    """Batch raw samples through the model's own image processor.

    Running the processor here (instead of per-sample) lets it pad a batch to a
    common size and emit the ``pixel_mask`` that DETR-family models expect.

    This is a class rather than a closure on purpose: on Windows and macOS, dataloader
    workers are started with ``spawn`` and the collate function has to be pickled. A
    nested function cannot be pickled, so a closure here would crash any run with
    ``num_workers > 0`` -- which is precisely what happens once a GPU is detected.
    """

    def __init__(self, image_processor) -> None:
        self.image_processor = image_processor

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        encoding = self.image_processor(
            images=[item["image"] for item in batch],
            annotations=[item["annotations"] for item in batch],
            return_tensors="pt",
        )
        out = {"pixel_values": encoding["pixel_values"], "labels": encoding["labels"]}
        if "pixel_mask" in encoding:
            out["pixel_mask"] = encoding["pixel_mask"]
        return out


def make_collate_fn(image_processor) -> Callable:
    return CocoCollator(image_processor)


def dataset_statistics(dataset: CocoDetectionDataset) -> Dict[str, Any]:
    """Class balance and box-size breakdown, useful for the report."""
    id2label = dataset.category_mapping.id2label
    mapping = dataset.category_mapping.coco_id_to_label
    per_class = Counter()
    areas: List[float] = []
    per_image = []

    for meta in dataset.images:
        anns = dataset.anns_by_image.get(meta["id"], [])
        per_image.append(len(anns))
        for ann in anns:
            per_class[id2label[mapping[ann["category_id"]]]] += 1
            areas.append(float(ann["bbox"][2]) * float(ann["bbox"][3]))

    areas_arr = np.array(areas) if areas else np.zeros(1)
    per_source: Dict[str, Dict[str, int]] = {}
    for meta in dataset.images:
        source = meta.get("source_dataset")
        if source is None:
            continue
        entry = per_source.setdefault(source, {"images": 0, "boxes": 0})
        entry["images"] += 1
        entry["boxes"] += len(dataset.anns_by_image.get(meta["id"], []))
    return {
        "num_images": len(dataset),
        "per_source": per_source,
        "num_boxes": int(sum(per_image)),
        "boxes_per_image_mean": float(np.mean(per_image)) if per_image else 0.0,
        "boxes_per_image_max": int(np.max(per_image)) if per_image else 0,
        "images_without_boxes": int(sum(1 for n in per_image if n == 0)),
        "per_class": dict(per_class),
        "box_area_px": {
            "median": float(np.median(areas_arr)),
            "p05": float(np.percentile(areas_arr, 5)),
            "p95": float(np.percentile(areas_arr, 95)),
        },
        # COCO size buckets: small < 32^2, medium < 96^2, large otherwise.
        "coco_size_split": {
            "small": int((areas_arr < 32**2).sum()),
            "medium": int(((areas_arr >= 32**2) & (areas_arr < 96**2)).sum()),
            "large": int((areas_arr >= 96**2).sum()),
        },
    }
