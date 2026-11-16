#!/usr/bin/env python3
"""Split a finished run's test metrics by source dataset. No GPU, no retraining.

The merged dataset pools two very different corpora -- ~4.9k Chinese construction
photos and ~570 frames from the industrial nave -- and the headline mAP is a
box-weighted average in which the nave contributes about 4%. That number can look
healthy while the half you actually deploy on does not. This script reads the
predictions each run already wrote to disk and scores each source separately.

    python scripts/eval_by_source.py                        # every run under runs/
    python scripts/eval_by_source.py --runs runs/rtdetr_probe2
    python scripts/eval_by_source.py --split valid

TWO PASSES, AND WHY
  native      boxes exactly as annotated. AP / AP50 / AP75 / AR are ratios of
              overlap, so they are scale-free and directly comparable between the
              two sources.
  normalised  every box rescaled as if its image were 640x640 -- what the model
              actually sees. COCO's small/medium/large split is computed from raw
              annotation area, so at native scale a 2160x2160 nave frame reports
              94% "large" boxes purely because its coordinates are big. Only the
              normalised pass makes those three columns mean the same thing for
              both sources.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent

try:
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
except ImportError as exc:  # pragma: no cover
    raise SystemExit(f"ERROR: this script needs pycocotools and numpy ({exc})")


PRED_NAME = "test_predictions_coco.json"
ANN_NAME = "_annotations.coco.json"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="*", default=None,
                   help="Run directories. Default: every folder under runs/ holding predictions.")
    p.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    p.add_argument("--data-root", type=Path, default=ROOT / "helmet_dataset")
    p.add_argument("--split", default="test", help="Split the predictions belong to (default: test).")
    p.add_argument("--out", type=Path, default=None,
                   help="Output file. Default: reports/by_source_<run>.json, one file per run.")
    return p.parse_args()


def find_runs(args: argparse.Namespace) -> List[Path]:
    if args.runs:
        return [Path(r) for r in args.runs]
    return sorted(p.parent for p in args.runs_dir.glob("*/" + PRED_NAME))


def build_coco(images: List[dict], annotations: List[dict], categories: List[dict]) -> COCO:
    coco = COCO()
    coco.dataset = {"images": images, "annotations": annotations, "categories": categories}
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
    return coco


def rescale(images: List[dict], annotations: List[dict], predictions: List[dict], side: int = 640):
    """Rescale every box as if its image were side x side -- the model's own frame."""
    scale = {i["id"]: (side / i["width"], side / i["height"]) for i in images}
    new_images = [{**i, "width": side, "height": side} for i in images]

    def fix(record: dict) -> dict:
        sx, sy = scale[record["image_id"]]
        x, y, w, h = record["bbox"]
        box = [x * sx, y * sy, w * sx, h * sy]
        return {**record, "bbox": box, "area": box[2] * box[3]}

    return new_images, [fix(a) for a in annotations], [fix(p) for p in predictions]


def evaluate(gt: COCO, predictions: List[dict], cat_ids: List[int]) -> Dict[str, float]:
    if not predictions:
        return {}
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes([dict(p) for p in predictions])
        ev = COCOeval(gt, dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    s = ev.stats
    out = {"AP": s[0], "AP50": s[1], "AP75": s[2], "AP_small": s[3],
           "AP_medium": s[4], "AP_large": s[5], "AR100": s[8]}

    # Per-class AP needs its own pass: COCOeval's stats are averaged over classes.
    for cat_id in cat_ids:
        with contextlib.redirect_stdout(io.StringIO()):
            ev_c = COCOeval(gt, dt, "bbox")
            ev_c.params.catIds = [cat_id]
            ev_c.evaluate(); ev_c.accumulate(); ev_c.summarize()
        name = gt.cats[cat_id]["name"]
        out[f"AP_{name}"] = ev_c.stats[0]
        out[f"AR100_{name}"] = ev_c.stats[8]
    return {k: (float(v) if v is not None and v >= 0 else float("nan")) for k, v in out.items()}


def main() -> int:
    args = parse_args()
    ann_path = args.data_root / args.split / ANN_NAME
    if not ann_path.is_file():
        raise SystemExit(f"ERROR: annotations not found at {ann_path}")

    with ann_path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    if any(a["id"] == 0 for a in data["annotations"]):
        # pycocotools reads a matched annotation's id as a boolean, so id 0 would be
        # scored as a miss. Shift in memory; merge_datasets.py now starts at 1.
        data["annotations"] = [{**a, "id": a["id"] + 1} for a in data["annotations"]]
    categories = data["categories"]
    cat_ids = [c["id"] for c in categories]

    if not any("source_dataset" in i for i in data["images"]):
        raise SystemExit(
            f"ERROR: {ann_path} has no `source_dataset` field on its images.\n"
            "Re-run scripts/merge_datasets.py -- it tags every image with the dataset it came from."
        )

    by_source: Dict[str, List[dict]] = defaultdict(list)
    for image in data["images"]:
        by_source[image.get("source_dataset", "unknown")].append(image)
    groups = {"ALL": data["images"], **{k: v for k, v in sorted(by_source.items())}}

    anns_by_image = defaultdict(list)
    for ann in data["annotations"]:
        anns_by_image[ann["image_id"]].append(ann)

    print(f"\nsplit: {args.split}   ({len(data['images'])} images, {len(data['annotations'])} boxes)")
    for name, images in groups.items():
        boxes = sum(len(anns_by_image[i["id"]]) for i in images)
        print(f"  {name:<28} {len(images):>5} images  {boxes:>6} boxes")

    runs = find_runs(args)
    if not runs:
        raise SystemExit(f"No {PRED_NAME} found under {args.runs_dir}/. Train a model first.")

    report: Dict[str, Any] = {"split": args.split, "runs": {}}

    for run_dir in runs:
        pred_path = run_dir / PRED_NAME
        if not pred_path.is_file():
            print(f"\n!! {run_dir} has no {PRED_NAME}, skipping")
            continue
        with pred_path.open(encoding="utf-8") as fh:
            all_predictions = json.load(fh)

        preds_by_image = defaultdict(list)
        for pred in all_predictions:
            preds_by_image[pred["image_id"]].append(pred)

        print(f"\n{'=' * 96}")
        print(f"{run_dir.name}   ({len(all_predictions):,} detections)")
        print("=" * 96)

        reference = None
        results_path = run_dir / "results.json"
        if results_path.is_file():
            with results_path.open(encoding="utf-8") as fh:
                reference = (json.load(fh).get(f"{args.split}_metrics") or {}).get("map")

        run_report: Dict[str, Any] = {}
        for pass_name in ("native", "normalised"):
            rows = []
            for name, images in groups.items():
                ids = [i["id"] for i in images]
                anns = [a for i in ids for a in anns_by_image[i]]
                preds = [p for i in ids for p in preds_by_image[i]]
                if not anns:
                    continue
                imgs = images
                if pass_name == "normalised":
                    imgs, anns, preds = rescale(images, anns, preds)
                gt = build_coco(imgs, anns, categories)
                stats = evaluate(gt, preds, cat_ids)
                rows.append((name, stats))
                run_report.setdefault(pass_name, {})[name] = stats

            if not rows:
                continue
            keys = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR100"]
            keys += [k for k in rows[0][1] if k.startswith(("AP_h", "AR100_h"))]
            keys = list(dict.fromkeys(keys))

            note = ("boxes as annotated -- AP/AP50/AP75/AR comparable across sources,\n"
                    "             size columns NOT comparable (different coordinate scales)"
                    if pass_name == "native" else
                    "every box rescaled to a 640x640 frame -- size columns now comparable")
            print(f"\n  [{pass_name}]  {note}")
            header = f"  {'source':<28}" + "".join(f"{k:>14}" for k in keys)
            print(header)
            print("  " + "-" * (len(header) - 2))
            for name, stats in rows:
                line = f"  {name:<28}"
                for k in keys:
                    v = stats.get(k, float("nan"))
                    line += f"{'--':>14}" if v != v else f"{v:>14.4f}"
                print(line)

        if reference is not None and "native" in run_report:
            here = run_report["native"].get("ALL", {}).get("AP", float("nan"))
            print(f"\n  sanity check: ALL AP {here:.4f} here vs map {reference:.4f} in results.json")
            if here == here and abs(here - reference) > 0.02:
                print("               they should agree closely -- a gap this size means the"
                      "\n               predictions and annotations may not correspond. Check first.")

        # ------------------------------------------------------------- verdict
        native = run_report.get("native", {})
        sources = [k for k in native if k != "ALL"]
        if len(sources) == 2:
            a, b = sorted(sources, key=lambda s: native[s]["AP"])
            low, high = native[a]["AP"], native[b]["AP"]
            gap = (high - low) / high * 100 if high else float("nan")
            print(f"\n  VERDICT  {b} AP {high:.4f}  vs  {a} AP {low:.4f}")
            if gap != gap:
                pass
            elif gap < 5:
                print(f"           gap {gap:.1f}% -- the two sources perform the same. There is no")
                print( "           domain problem to fix; treat the pooled number as trustworthy.")
            elif gap < 15:
                print(f"           gap {gap:.1f}% -- a real but modest gap. Worth oversampling the")
                print(f"           weaker source and selecting checkpoints on it, before anything bigger.")
            else:
                print(f"           gap {gap:.1f}% -- large. The pooled mAP is hiding it, and the weaker")
                print( "           source needs its own validation split and probably its own data.")
            print( "           Note AP on a few hundred images is noisy; treat <5% as a tie.")

        report["runs"][run_dir.name] = run_report

        if args.out is None:
            # One file per run, so evaluating a new run never overwrites an old report.
            path = ROOT / "reports" / f"by_source_{run_dir.name}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", encoding="utf-8") as fh:
                json.dump({"split": args.split, "runs": {run_dir.name: run_report}}, fh, indent=2)
            print(f"\nWritten to {path}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"\nWritten to {args.out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
