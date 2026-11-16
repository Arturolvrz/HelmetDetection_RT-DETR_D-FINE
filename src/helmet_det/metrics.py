"""Evaluation: COCO mAP via torchmetrics, plus raw COCO-json predictions and latency.

A hand-written evaluation loop is used instead of ``Trainer``'s ``compute_metrics``
hook because the hook's payload layout (tuple ordering of model outputs, batch
concatenation) differs between DETR, Deformable DETR and RT-DETR and between
``transformers`` releases. Doing it explicitly keeps the three models strictly
comparable.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchmetrics.detection.mean_ap import MeanAveragePrecision

LOGGER = logging.getLogger("helmet_det")


def cxcywh_norm_to_xyxy_abs(boxes: torch.Tensor, height: float, width: float) -> torch.Tensor:
    """Convert normalised centre-format boxes to absolute corner format."""
    if boxes.numel() == 0:
        return boxes.new_zeros((0, 4))
    cx, cy, w, h = boxes.unbind(-1)
    xyxy = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)
    scale = torch.tensor([width, height, width, height], dtype=xyxy.dtype, device=xyxy.device)
    return xyxy * scale


def _targets_to_xyxy(labels: List[Dict[str, torch.Tensor]]) -> List[Dict[str, torch.Tensor]]:
    targets = []
    for label in labels:
        orig_h, orig_w = [float(v) for v in label["orig_size"].tolist()]
        targets.append(
            {
                "boxes": cxcywh_norm_to_xyxy_abs(label["boxes"].float().cpu(), orig_h, orig_w),
                "labels": label["class_labels"].cpu().long(),
            }
        )
    return targets


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    image_processor,
    dataloader: DataLoader,
    device: torch.device,
    id2label: Dict[int, str],
    threshold: float = 0.001,
    compute_loss: bool = True,
    max_batches: int | None = None,
    collect_predictions: bool = False,
    image_ids: List[int] | None = None,
    image_sources: Dict[int, str | None] | None = None,
    confidence_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Run the model over a dataloader and return COCO-style detection metrics.

    With ``image_sources`` (image id -> source dataset) the metrics are also broken
    down per source under ``per_source``, and ``map_macro`` is their unweighted mean
    -- a selection metric in which a small source counts as much as a large one.

    Every call also reports how *confident* the model is on real objects:
    ``conf_obj_median`` / ``conf_obj_p10`` are the median / 10th percentile, over all
    ground-truth boxes, of the best same-class score among detections overlapping
    the box at IoU >= 0.5 (0 when nothing overlaps); ``recall_conf`` is the share of
    boxes found at IoU >= 0.5 with a score of at least ``confidence_threshold``.
    mAP cannot see this: it ranks detections and ignores their absolute scores.
    """
    model.eval()
    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True)
    per_source_metric: Dict[str, MeanAveragePrecision] = {}

    losses: List[float] = []
    coco_predictions: List[Dict[str, Any]] = []
    object_confidence: List[float] = []
    max_score = 0.0
    n_images = 0

    for step, batch in enumerate(dataloader):
        if max_batches is not None and step >= max_batches:
            break

        labels = batch.pop("labels")
        inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        labels_on_device = [
            {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in label.items()}
            for label in labels
        ]

        if compute_loss:
            outputs = model(**inputs, labels=labels_on_device)
            if outputs.loss is not None and torch.isfinite(outputs.loss):
                losses.append(float(outputs.loss.detach().cpu()))
        else:
            outputs = model(**inputs)

        orig_sizes = torch.stack([label["orig_size"] for label in labels]).to(device)
        processed = image_processor.post_process_object_detection(
            outputs, threshold=threshold, target_sizes=orig_sizes
        )

        preds = [
            {
                "boxes": p["boxes"].float().cpu(),
                "scores": p["scores"].float().cpu(),
                "labels": p["labels"].cpu().long(),
            }
            for p in processed
        ]
        targets = _targets_to_xyxy(labels)
        metric.update(preds, targets)
        n_images += len(targets)

        for label, pred, target in zip(labels, preds, targets):
            object_confidence.extend(_object_confidence(pred, target))
            if len(pred["scores"]):
                max_score = max(max_score, float(pred["scores"].max()))
            if image_sources:
                source = image_sources.get(int(label["image_id"].item()))
                if source is not None:
                    if source not in per_source_metric:
                        per_source_metric[source] = MeanAveragePrecision(
                            box_format="xyxy", iou_type="bbox", class_metrics=True
                        )
                    per_source_metric[source].update([pred], [target])

        if collect_predictions:
            for label, pred in zip(labels, preds):
                image_id = int(label["image_id"].item())
                boxes = pred["boxes"].numpy()
                for box, score, cls in zip(boxes, pred["scores"].numpy(), pred["labels"].numpy()):
                    x0, y0, x1, y1 = [float(v) for v in box]
                    coco_predictions.append(
                        {
                            "image_id": image_id,
                            "category_id": int(cls),
                            # Rounded: halves the file size, changes AP by < 1e-4.
                            "bbox": [round(x0, 2), round(y0, 2), round(x1 - x0, 2), round(y1 - y0, 2)],
                            "score": round(float(score), 6),
                        }
                    )

    raw = metric.compute()
    results = _flatten_map_result(raw, id2label)
    results["num_images"] = n_images
    if losses:
        results["loss"] = float(np.mean(losses))

    if per_source_metric:
        results["per_source"] = {
            source: _flatten_map_result(m.compute(), id2label)
            for source, m in sorted(per_source_metric.items())
        }
        maps = [r["map"] for r in results["per_source"].values() if r["map"] == r["map"]]
        results["map_macro"] = float(np.mean(maps)) if maps else float("nan")

    results.update(_confidence_summary(object_confidence, max_score, confidence_threshold))

    if collect_predictions:
        results["_coco_predictions"] = coco_predictions
    return results


def _box_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """IoU between two sets of xyxy boxes."""
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(dim=2)
    union = area_a[:, None] + area_b[None, :] - inter
    return torch.where(union > 0, inter / union, torch.zeros_like(union))


def _object_confidence(pred: Dict[str, torch.Tensor], target: Dict[str, torch.Tensor]) -> List[float]:
    """Per ground-truth box: the best same-class score at IoU >= 0.5 (0 if none)."""
    gt_boxes, gt_labels = target["boxes"], target["labels"]
    if gt_boxes.numel() == 0:
        return []
    out = torch.zeros(len(gt_boxes))
    if pred["boxes"].numel():
        ious = _box_iou(gt_boxes, pred["boxes"])                        # (G, D)
        same = gt_labels[:, None] == pred["labels"][None, :]
        ok = (ious >= 0.5) & same
        scores = pred["scores"][None, :].expand_as(ious)
        out = torch.where(ok, scores, torch.zeros_like(scores)).max(dim=1).values
    return out.tolist()


def _confidence_summary(values: List[float], max_score: float, threshold: float) -> Dict[str, float]:
    if not values:
        return {"conf_obj_median": float("nan"), "conf_obj_p10": float("nan"),
                "conf_max": max_score, "recall_conf": float("nan"), "confidence_threshold": threshold}
    arr = np.asarray(values)
    return {
        "conf_obj_median": float(np.median(arr)),
        "conf_obj_p10": float(np.percentile(arr, 10)),
        "conf_max": float(max_score),
        "recall_conf": float((arr >= threshold).mean()),
        "confidence_threshold": float(threshold),
    }


def _flatten_map_result(raw: Dict[str, Any], id2label: Dict[int, str]) -> Dict[str, Any]:
    """Turn torchmetrics tensors into plain floats, expanding the per-class entries."""

    def scalar(key: str) -> float:
        value = raw.get(key)
        if value is None:
            return float("nan")
        value = value.detach().cpu() if torch.is_tensor(value) else torch.tensor(value)
        if value.numel() != 1:
            return float("nan")
        out = float(value.item())
        return out if out >= 0 else float("nan")  # torchmetrics uses -1 for "undefined"

    out: Dict[str, Any] = {
        "map": scalar("map"),
        "map_50": scalar("map_50"),
        "map_75": scalar("map_75"),
        "map_small": scalar("map_small"),
        "map_medium": scalar("map_medium"),
        "map_large": scalar("map_large"),
        "mar_1": scalar("mar_1"),
        "mar_10": scalar("mar_10"),
        "mar_100": scalar("mar_100"),
    }

    classes = raw.get("classes")
    per_class = raw.get("map_per_class")
    recall_per_class = raw.get("mar_100_per_class")
    if classes is not None and per_class is not None and torch.is_tensor(per_class):
        classes_list = classes.detach().cpu().tolist()
        if not isinstance(classes_list, list):
            classes_list = [classes_list]
        values = per_class.detach().cpu().flatten().tolist()
        recalls = (
            recall_per_class.detach().cpu().flatten().tolist()
            if torch.is_tensor(recall_per_class)
            else [float("nan")] * len(values)
        )
        for cls_id, ap, ar in zip(classes_list, values, recalls):
            name = id2label.get(int(cls_id), str(cls_id))
            out[f"map_{name}"] = float(ap) if ap >= 0 else float("nan")
            out[f"mar_100_{name}"] = float(ar) if ar >= 0 else float("nan")

    return out


@torch.no_grad()
def benchmark_latency(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    warmup_batches: int = 3,
    measure_batches: int = 20,
) -> Dict[str, float]:
    """Measure pure inference throughput (no loss, no post-processing)."""
    model.eval()
    timings: List[float] = []
    images = 0

    for step, batch in enumerate(dataloader):
        batch.pop("labels", None)
        inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        batch_size = inputs["pixel_values"].shape[0]

        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        model(**inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        if step >= warmup_batches:
            timings.append(elapsed)
            images += batch_size
        if step >= warmup_batches + measure_batches:
            break

    if not timings:
        return {"latency_ms_per_image": float("nan"), "fps": float("nan")}

    total = float(np.sum(timings))
    return {
        "latency_ms_per_image": 1000.0 * total / max(images, 1),
        "fps": images / total if total > 0 else float("nan"),
    }


def format_metrics(metrics: Dict[str, Any]) -> str:
    keys = ["map", "map_50", "map_75", "map_small", "map_medium", "map_large", "mar_100"]
    parts = [f"{k}={metrics.get(k, float('nan')):.4f}" for k in keys if k in metrics]
    extras = [
        f"{k}={v:.4f}"
        for k, v in metrics.items()
        if k.startswith("map_") and k not in keys and k != "map_macro" and isinstance(v, float)
    ]
    if "loss" in metrics:
        parts.insert(0, f"loss={metrics['loss']:.4f}")
    if "map_macro" in metrics:
        extras.append(f"map_macro={metrics['map_macro']:.4f}")
    for source, values in (metrics.get("per_source") or {}).items():
        short = source[len("helmet_dataset_"):] if source.startswith("helmet_dataset_") else source
        extras.append(f"map[{short}]={values.get('map', float('nan')):.4f}")
    if "conf_obj_median" in metrics:
        extras.append(f"conf_med={metrics['conf_obj_median']:.3f}")
        extras.append(f"conf_max={metrics.get('conf_max', float('nan')):.3f}")
    return " | ".join(parts + extras)
