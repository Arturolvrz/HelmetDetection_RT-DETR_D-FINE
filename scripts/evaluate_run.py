#!/usr/bin/env python3
"""Score finished runs: thresholds on validation, test with confidence intervals.

train.py already does this at the end of every run. Use this script to
re-evaluate with different settings, or for runs that predate it:

    python scripts/evaluate_run.py runs/paper/ft_s0
    python scripts/evaluate_run.py runs/rtdetr_probe2_temporal --regenerate
    python scripts/evaluate_run.py runs/X --rule recall:0.95      # safety-first thresholds

--regenerate re-runs the saved best_model over any split whose predictions are
missing, or were made for a different annotation file (it needs torch and, for
speed, a GPU; about a minute per split). Before it does, the run's training data
is checked against the current train split: a model trained on a different split
may have seen today's test frames, and scoring it would repeat the leak the
temporal split removed. That check refuses rather than warns.

Writes, per run:  evaluation.json  evaluation.md  best_model/thresholds.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from helmet_det.evaluation import (  # noqa: E402
    ALL,
    check_training_data,
    evaluate_run_dir,
    read_run,
    short_source,
    split_fingerprints,
    stale_predictions,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path, help="Run folders (each with results.json and best_model/).")
    p.add_argument("--data-root", type=Path, default=None,
                   help="Dataset root. Default: the data.root the run was trained with.")
    p.add_argument("--rule", default="f1", help="Threshold rule on validation: 'f1' or 'recall:<target>'.")
    p.add_argument("--n-boot", type=int, default=1000, help="Bootstrap resamples (0 = no intervals).")
    p.add_argument("--block-len", type=int, default=10,
                   help="Consecutive video frames per bootstrap block (default 10).")
    p.add_argument("--seed", type=int, default=0, help="Bootstrap RNG seed.")
    p.add_argument("--regenerate", action="store_true",
                   help="Re-run best_model over splits whose predictions are missing or stale.")
    p.add_argument("--force-regenerate", action="store_true",
                   help="Re-run best_model over valid and test even if the predictions look current.")
    p.add_argument("--device", default="auto")
    p.add_argument("--allow-train-mismatch", action="store_true",
                   help="Score a model trained on a different split (deliberate cross-dataset tests only).")
    return p.parse_args()


def data_root_of(run_dir: Path, override: Path | None) -> Path:
    if override is not None:
        return override
    run = read_run(run_dir)
    root = ((run.results.get("config") or {}).get("data") or {}).get("root", "helmet_dataset")
    path = Path(root)
    return path if path.is_absolute() else (ROOT / path if not path.exists() else path)


def regenerate(run_dir: Path, data_root: Path, splits, device: str) -> None:
    """Run the saved checkpoint over `splits` and rewrite their predictions."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    from helmet_det.data import CocoDetectionDataset, CategoryMapping, make_collate_fn
    from helmet_det.metrics import evaluate
    from helmet_det.utils import resolve_runtime, setup_logging

    setup_logging()
    run = read_run(run_dir)
    cfg = run.results.get("config") or {}
    categories = CategoryMapping.from_dict(run.results["categories"])
    runtime = resolve_runtime(device=device, precision="fp32", num_workers=0)
    best = run_dir / "best_model"
    processor = AutoImageProcessor.from_pretrained(best)
    model = AutoModelForObjectDetection.from_pretrained(best).to(runtime.device).eval()
    batch = int((cfg.get("train") or {}).get("eval_batch_size", 4))
    threshold = float((cfg.get("eval") or {}).get("threshold", 0.001))
    fingerprints = split_fingerprints(data_root)

    manifest_path = run_dir / "predictions_manifest.json"
    manifest: Dict = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    for split in splits:
        split_dir = data_root / split
        ds = CocoDetectionDataset(split_dir, split_dir / "_annotations.coco.json", categories)
        loader = DataLoader(ds, batch_size=batch, shuffle=False, collate_fn=make_collate_fn(processor))
        metrics = evaluate(model, processor, loader, runtime.device, categories.id2label, threshold,
                           compute_loss=False, collect_predictions=True, image_sources=ds.image_sources)
        preds = metrics.pop("_coco_predictions", [])
        with open(run_dir / f"{split}_predictions_coco.json", "w", encoding="utf-8") as fh:
            json.dump(preds, fh, separators=(",", ":"))
        manifest[split] = {
            "file": f"{split}_predictions_coco.json",
            "annotations_fingerprint": fingerprints.get(split),
            "checkpoint": "best_model",
            "detections": len(preds),
            "image_ids": [int(im["id"]) for im in ds.images],
            "regenerated": True,
        }
        print(f"  regenerated {split}: {len(preds):,} detections, mAP {metrics.get('map', float('nan')):.4f}")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> int:
    args = parse_args()
    failures = 0
    for run_dir in args.runs:
        print(f"\n{'=' * 78}\n{run_dir}\n{'=' * 78}")
        try:
            data_root = data_root_of(run_dir, args.data_root)
            run = read_run(run_dir)
            if not run.results:
                raise ValueError("no results.json -- is this a finished run folder?")
            for w in check_training_data(run, data_root, args.allow_train_mismatch):
                print(f"  note: {w}")

            todo = (["valid", "test"] if args.force_regenerate else list(stale_predictions(run, data_root)))
            if todo:
                if not (args.regenerate or args.force_regenerate):
                    raise ValueError(
                        "predictions missing or stale for " + ", ".join(todo)
                        + " -- re-run with --regenerate to rebuild them from best_model"
                    )
                print(f"  regenerating predictions for: {', '.join(todo)}")
                regenerate(run_dir, data_root, todo, args.device)

            report = evaluate_run_dir(run_dir, data_root=data_root, rule=args.rule, n_boot=args.n_boot,
                                      block_len=args.block_len, seed=args.seed,
                                      allow_train_mismatch=args.allow_train_mismatch)
            for w in report["warnings"]:
                print(f"  note: {w}")
            for group, res in report["test"].items():
                ap = res["AP"]
                print(f"  {short_source(group):<11} AP {ap['value']:.4f} [{ap['ci'][0]:.4f}, {ap['ci'][1]:.4f}]")
                for name, op in res["operating"].items():
                    r, pr = op["recall"], op["precision"]
                    print(f"      {name:<7} threshold {op['threshold']:.3f}   recall {r['value']:.3f} "
                          f"[{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]   precision {pr['value']:.3f} "
                          f"[{pr['ci'][0]:.3f}, {pr['ci'][1]:.3f}]")
            print(f"  -> {run_dir / 'evaluation.md'}")
        except Exception as exc:
            failures += 1
            print(f"  FAILED: {exc}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
