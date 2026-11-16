"""Qualitative check: draw predictions (and optionally ground truth) on test images.

    python predict.py --model runs/rtdetr_r50/best_model --num-images 8

Score thresholds: when the checkpoint folder holds a ``thresholds.json`` (written
by the evaluation at the end of training, or by scripts/evaluate_run.py) the
per-class thresholds chosen on the *validation* split are used, picked for each
image's source dataset when it has one. ``--threshold`` overrides them with a
single value; ``--threshold-source`` forces one group's thresholds (e.g. the
target camera's) for every image.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from transformers import AutoImageProcessor, AutoModelForObjectDetection  # noqa: E402

from .data import CocoDetectionDataset, build_category_mapping  # noqa: E402
from .utils import resolve_runtime, setup_logging  # noqa: E402

LOGGER = logging.getLogger("helmet_det")

PRED_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
GT_COLOR = "#52514e"


def draw(ax, boxes, labels, scores, id2label, colors, linestyle="-", show_score=True):
    for box, label, score in zip(boxes, labels, scores):
        x0, y0, x1, y1 = [float(v) for v in box]
        color = colors[int(label) % len(colors)] if isinstance(colors, list) else colors
        ax.add_patch(
            patches.Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                linewidth=1.8,
                edgecolor=color,
                facecolor="none",
                linestyle=linestyle,
            )
        )
        text = id2label.get(int(label), str(label))
        if show_score and score is not None:
            text = f"{text} {score:.2f}"
        ax.text(
            x0,
            max(y0 - 3, 8),
            text,
            fontsize=7,
            color="#ffffff",
            bbox=dict(facecolor=color, edgecolor="none", pad=1.2, alpha=0.9),
        )


def load_thresholds(model_dir: Path) -> Optional[Dict]:
    path = model_dir / "thresholds.json"
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def thresholds_for(table: Optional[Dict], group: Optional[str], id2label: Dict[int, str],
                   fixed: Optional[float]) -> Dict[int, float]:
    """Per-label threshold for one image. NaN (a class never detected on
    validation) falls back to the pooled threshold, then to 0.5."""
    if fixed is not None:
        return {label: fixed for label in id2label}
    groups = (table or {}).get("groups", {})
    default = groups.get((table or {}).get("default_group", "ALL"), {})
    chosen = groups.get(group, default) if group else default
    out = {}
    for label, name in id2label.items():
        value = chosen.get(name, default.get(name))
        if value is None or (isinstance(value, float) and math.isnan(value)):
            value = default.get(name)
        if value is None or (isinstance(value, float) and math.isnan(value)):
            value = 0.5
        out[label] = float(value)
    return out


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Visualise detections on test images.")
    parser.add_argument("--model", required=True, help="Path to a saved best_model directory.")
    parser.add_argument("--data-root", default="helmet_dataset")
    parser.add_argument("--split", default="test")
    parser.add_argument("--num-images", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=None,
                        help="One score threshold for every class. Default: the validation-chosen "
                             "per-class thresholds in <model>/thresholds.json, else 0.5.")
    parser.add_argument("--threshold-source", default=None,
                        help="Use this group's thresholds for every image (e.g. "
                             "helmet_dataset_industrial). Default: each image's own source.")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--show-gt", action="store_true", help="Overlay ground-truth boxes.")
    parser.add_argument("--out", default="reports/predictions.png")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    setup_logging()
    runtime = resolve_runtime(device=args.device, precision="fp32", num_workers=0)

    root = Path(args.data_root)
    split_dir = root / args.split
    ann_file = split_dir / "_annotations.coco.json"
    categories = build_category_mapping(
        root / "train" / "_annotations.coco.json", drop_categories=["Workers"]
    )
    dataset = CocoDetectionDataset(split_dir, ann_file, categories)

    processor = AutoImageProcessor.from_pretrained(args.model)
    model = AutoModelForObjectDetection.from_pretrained(args.model).to(runtime.device).eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}

    table = load_thresholds(Path(args.model))
    if args.threshold is not None:
        LOGGER.info("Using a fixed threshold of %.3f for every class.", args.threshold)
    elif table:
        LOGGER.info("Using validation-chosen thresholds from %s (rule: %s): %s",
                    Path(args.model) / "thresholds.json", table.get("rule"), table.get("groups"))
    else:
        LOGGER.warning(
            "No thresholds.json in %s and no --threshold given: falling back to 0.5. DETR-family "
            "scores can sit far below 0.5 (this project's RT-DETR runs never exceeded 0.27), in "
            "which case nothing will be drawn. Run: python scripts/evaluate_run.py <run folder>",
            args.model,
        )

    indices = list(range(args.start, min(args.start + args.num_images, len(dataset))))
    cols = min(4, len(indices))
    rows = (len(indices) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.4 * rows))
    axes = [axes] if rows * cols == 1 else list(axes.flatten())

    for ax, index in zip(axes, indices):
        sample = dataset[index]
        image = sample["image"]
        height, width = image.shape[:2]

        group = args.threshold_source or dataset.images[index].get("source_dataset")
        per_label = thresholds_for(table, group, id2label, args.threshold)

        inputs = processor(images=[image], return_tensors="pt").to(runtime.device)
        with torch.no_grad():
            outputs = model(**inputs)
        result = processor.post_process_object_detection(
            outputs, threshold=min(per_label.values()), target_sizes=[(height, width)]
        )[0]
        keep = torch.tensor(
            [float(s) >= per_label.get(int(l), 0.5) for s, l in zip(result["scores"], result["labels"])],
            dtype=torch.bool,
        )
        if len(keep):
            result = {k: v[keep] for k, v in result.items()}

        ax.imshow(image)
        if args.show_gt:
            gt_boxes = [
                [a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                for a in sample["annotations"]["annotations"]
            ]
            gt_labels = [a["category_id"] for a in sample["annotations"]["annotations"]]
            draw(ax, gt_boxes, gt_labels, [None] * len(gt_boxes), id2label, GT_COLOR, "--", False)

        draw(
            ax,
            result["boxes"].cpu().numpy(),
            result["labels"].cpu().numpy(),
            result["scores"].cpu().numpy(),
            id2label,
            PRED_COLORS,
        )
        ax.set_title(f"{sample['file_name'][:24]} — {len(result['scores'])} det.", fontsize=8)
        ax.axis("off")

    for ax in axes[len(indices) :]:
        ax.axis("off")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170, facecolor="#fcfcfb")
    plt.close(fig)
    LOGGER.info("Wrote %s", out_path)


if __name__ == "__main__":
    main()
