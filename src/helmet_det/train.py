"""Fine-tune one Hugging Face object detector on the helmet dataset.

    python train.py --config configs/detr_resnet50.yaml
    python train.py --config configs/rtdetr_r50.yaml --set train.epochs=30 runtime.device=cuda
"""

from __future__ import annotations

import argparse
import logging
import math
import platform
import time
import uuid
from pathlib import Path
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader

from .config import Config, load_config
from .data import (
    CocoDetectionDataset,
    build_category_mapping,
    dataset_statistics,
    make_collate_fn,
)
from .engine import ValidationCallback
from .evaluation import split_fingerprints
from .metrics import benchmark_latency, evaluate, format_metrics
from .modeling import (
    build_image_processor,
    build_model,
    build_param_groups,
    freeze_parameters,
    model_family,
)
from .training_args import make_trainer, make_training_args
from .transforms import build_train_transform
from .utils import (
    count_parameters,
    human_millions,
    resolve_runtime,
    save_json,
    set_seed,
    setup_logging,
)

LOGGER = logging.getLogger("helmet_det")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a detector on the helmet COCO dataset.")
    parser.add_argument("--config", required=True, help="Path to a YAML config file.")
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="Override config entries, e.g. --set train.epochs=5 runtime.device=cpu",
    )
    parser.add_argument("--run-name", default=None, help="Override the run directory name.")
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Do not evaluate the best checkpoint on the test split.",
    )
    return parser.parse_args(argv)


def build_datasets(cfg: Config, transform):
    data_cfg = cfg.get_path("data", {})
    root = Path(data_cfg.get("root", "helmet_dataset"))
    ann_name = data_cfg.get("ann_file", "_annotations.coco.json")

    train_dir = root / data_cfg.get("train_split", "train")
    val_dir = root / data_cfg.get("val_split", "valid")
    test_dir = root / data_cfg.get("test_split", "test")

    categories = build_category_mapping(
        train_dir / ann_name,
        drop_categories=data_cfg.get("drop_categories", []),
        drop_empty=bool(data_cfg.get("drop_empty_categories", True)),
    )

    train_ds = CocoDetectionDataset(
        train_dir,
        train_dir / ann_name,
        categories,
        transform=transform,
        max_samples=data_cfg.get("max_train_samples"),
        skip_empty_images=bool(data_cfg.get("skip_empty_train_images", False)),
    )
    val_ds = CocoDetectionDataset(
        val_dir, val_dir / ann_name, categories, max_samples=data_cfg.get("max_eval_samples")
    )
    test_ds = CocoDetectionDataset(
        test_dir, test_dir / ann_name, categories, max_samples=data_cfg.get("max_test_samples")
    )
    return categories, train_ds, val_ds, test_ds


def run(cfg: Config, run_name: str | None = None, skip_test: bool = False) -> Dict[str, Any]:
    model_name = cfg.get_path("model.name")
    run_name = run_name or cfg.get_path("run_name") or model_name.replace("/", "__")
    output_dir = Path(cfg.get_path("output_dir", "runs")) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    setup_logging(log_file=output_dir / "train.log")
    set_seed(int(cfg.get_path("seed", 42)))

    runtime = resolve_runtime(
        device=cfg.get_path("runtime.device", "auto"),
        precision=cfg.get_path("runtime.precision", "auto"),
        num_workers=cfg.get_path("train.num_workers", "auto"),
    )
    LOGGER.info("=" * 78)
    LOGGER.info("Run: %s", run_name)
    LOGGER.info("Model: %s (%s)", model_name, model_family(model_name))
    LOGGER.info("Runtime: %s", runtime.describe())
    LOGGER.info("=" * 78)

    # ---------------------------------------------------------------- data
    transform = build_train_transform(cfg.get_path("augment", {}))
    categories, train_ds, val_ds, test_ds = build_datasets(cfg, transform)
    data_root = Path(cfg.get_path("data.root", "helmet_dataset"))
    # Content hashes of the annotation files: every prediction file and result is
    # tied to the exact split it was made on, so it can never be scored against
    # (or mistaken for a result on) a different one.
    split_names = {
        "train": cfg.get_path("data.train_split", "train"),
        "valid": cfg.get_path("data.val_split", "valid"),
        "test": cfg.get_path("data.test_split", "test"),
    }
    on_disk = split_fingerprints(data_root, list(split_names.values()))
    fingerprints = {role: on_disk.get(name) for role, name in split_names.items()}
    LOGGER.info("Data fingerprints: %s", fingerprints)

    image_processor = build_image_processor(
        model_name,
        image_size=cfg.get_path("model.image_size"),
        **(cfg.get_path("model.processor_kwargs", {}) or {}),
    )
    collate_fn = make_collate_fn(image_processor)

    eval_bs = int(cfg.get_path("train.eval_batch_size", 4))
    loader_kwargs = dict(
        batch_size=eval_bs,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=runtime.num_workers,
        pin_memory=runtime.pin_memory,
        # Worker startup is expensive on Windows; keep them alive between epochs.
        persistent_workers=runtime.num_workers > 0,
    )
    val_loader = DataLoader(val_ds, **loader_kwargs)
    test_loader = DataLoader(test_ds, **loader_kwargs)

    # ---------------------------------------------------------------- model
    model = build_model(model_name, categories, cfg.get_path("model.extra_config", {}))

    train_cfg = cfg.get_path("train", {})
    freeze_info = freeze_parameters(
        model,
        preset=train_cfg.get("freeze", "none"),
        freeze_patterns=train_cfg.get("freeze_patterns"),
        trainable_patterns=train_cfg.get("trainable_patterns"),
    )

    model.to(runtime.device)
    params = count_parameters(model)
    LOGGER.info(
        "Parameters: %s total / %s trainable",
        human_millions(params["total"]),
        human_millions(params["trainable"]),
    )

    batch_size = int(train_cfg.get("train_batch_size", 4))
    grad_accum = int(train_cfg.get("grad_accum", 1))
    epochs = float(train_cfg.get("epochs", 10))
    max_steps = train_cfg.get("max_steps")

    steps_per_epoch = max(1, math.ceil(len(train_ds) / (batch_size * grad_accum)))
    total_steps = int(max_steps) if max_steps else int(steps_per_epoch * epochs)
    warmup_steps = train_cfg.get("warmup_steps")
    if warmup_steps is None:
        warmup_steps = int(total_steps * float(train_cfg.get("warmup_ratio", 0.05)))
    LOGGER.info(
        "Schedule: %d steps/epoch x %.1f epochs = %d steps (warmup %d).",
        steps_per_epoch,
        epochs,
        total_steps,
        warmup_steps,
    )

    param_groups = build_param_groups(
        model,
        lr=float(train_cfg.get("lr", 1e-4)),
        backbone_lr=train_cfg.get("backbone_lr"),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    optimizer = torch.optim.AdamW(param_groups)

    training_args = make_training_args(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=epochs,
        max_steps=int(max_steps) if max_steps else -1,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=eval_bs,
        gradient_accumulation_steps=grad_accum,
        learning_rate=float(train_cfg.get("lr", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        warmup_steps=int(warmup_steps),
        lr_scheduler_type=str(train_cfg.get("lr_scheduler", "cosine")),
        max_grad_norm=float(train_cfg.get("max_grad_norm", 0.1)),
        logging_steps=int(train_cfg.get("logging_steps", 50)),
        save_strategy="no",  # the validation callback saves the best checkpoint itself
        eval_strategy="no",
        remove_unused_columns=False,
        label_names=["labels"],
        dataloader_num_workers=runtime.num_workers,
        dataloader_pin_memory=runtime.pin_memory,
        dataloader_persistent_workers=runtime.num_workers > 0,
        fp16=runtime.fp16,
        bf16=runtime.bf16,
        use_cpu=runtime.use_cpu,
        seed=int(cfg.get_path("seed", 42)),
        report_to=[],
        gradient_checkpointing=bool(train_cfg.get("gradient_checkpointing", False)),
        disable_tqdm=bool(train_cfg.get("disable_tqdm", False)),
    )

    validation_callback = ValidationCallback(
        model=model,
        image_processor=image_processor,
        val_loader=val_loader,
        device=runtime.device,
        id2label=categories.id2label,
        output_dir=output_dir,
        metric_key=str(cfg.get_path("eval.metric_key", "map")),
        threshold=float(cfg.get_path("eval.threshold", 0.001)),
        early_stopping_patience=train_cfg.get("early_stopping_patience"),
        eval_every=int(train_cfg.get("eval_every", 1)),
        max_eval_batches=cfg.get_path("eval.max_eval_batches"),
        image_sources=val_ds.image_sources,
        confidence_threshold=float(cfg.get_path("eval.viz_threshold", 0.5)),
    )

    trainer = make_trainer(
        model=model,
        args=training_args,
        data_collator=collate_fn,
        train_dataset=train_ds,
        processor=image_processor,
        optimizers=(optimizer, None),
        callbacks=[validation_callback],
    )

    # ---------------------------------------------------------------- train
    started = time.perf_counter()
    train_output = trainer.train()
    train_seconds = time.perf_counter() - started
    LOGGER.info("Training finished in %.1f min.", train_seconds / 60)

    # ------------------------------------------------------- final evaluation
    best_dir = output_dir / "best_model"
    if best_dir.exists():
        LOGGER.info("Reloading best checkpoint (epoch %d).", validation_callback.best_epoch)
        from transformers import AutoModelForObjectDetection

        model = AutoModelForObjectDetection.from_pretrained(best_dir).to(runtime.device)
    else:
        LOGGER.warning("No best checkpoint was saved; evaluating the final weights.")
        model.save_pretrained(best_dir)
        image_processor.save_pretrained(best_dir)

    results: Dict[str, Any] = {
        "run_name": run_name,
        "model_name": model_name,
        "model_family": model_family(model_name),
        "parameters": params,
        "freeze": freeze_info,
        "categories": categories.to_dict(),
        "runtime": {
            "device": runtime.device_type,
            "precision": runtime.precision,
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
        "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        "dataset": {
            "train": dataset_statistics(train_ds),
            "valid": dataset_statistics(val_ds),
            "test": dataset_statistics(test_ds),
        },
        "train_seconds": train_seconds,
        "train_minutes": train_seconds / 60,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "train_loss_final": float(train_output.training_loss),
        "history": validation_callback.history,
        "best_epoch": validation_callback.best_epoch,
        "best_val_metric": validation_callback.best_score,
        "selection": {
            "metric_key": validation_callback.metric_key,
            "best_epoch": validation_callback.best_epoch,
            "best_value": validation_callback.best_score,
        },
        "data": {"root": str(data_root), "splits": split_names, "fingerprints": fingerprints},
        "run_id": uuid.uuid4().hex,
        "init_from": model_name if Path(model_name).is_dir() else None,
        # When initialised from another run's checkpoint (LP-FT stage 2), which run:
        # lets run_experiments.py notice that the parent was retrained since.
        "init_from_run_id": _parent_run_id(model_name),
    }

    threshold = float(cfg.get_path("eval.threshold", 0.001))
    confidence_threshold = float(cfg.get_path("eval.viz_threshold", 0.5))
    manifest: Dict[str, Any] = {}

    # Validation predictions are kept too: they are what the operating thresholds
    # are chosen on, so that the test split is only ever used to report.
    val_metrics = evaluate(
        model, image_processor, val_loader, runtime.device, categories.id2label, threshold,
        collect_predictions=True, image_sources=val_ds.image_sources,
        confidence_threshold=confidence_threshold,
    )
    manifest["valid"] = save_predictions(
        val_metrics.pop("_coco_predictions", []), output_dir / "valid_predictions_coco.json",
        fingerprints["valid"], val_ds,
    )
    results["val_metrics"] = val_metrics
    LOGGER.info("VALID | %s", format_metrics(val_metrics))

    if not skip_test:
        test_metrics = evaluate(
            model,
            image_processor,
            test_loader,
            runtime.device,
            categories.id2label,
            threshold,
            collect_predictions=True,
            image_sources=test_ds.image_sources,
            confidence_threshold=confidence_threshold,
        )
        manifest["test"] = save_predictions(
            test_metrics.pop("_coco_predictions", []), output_dir / "test_predictions_coco.json",
            fingerprints["test"], test_ds,
        )
        results["test_metrics"] = test_metrics
        LOGGER.info("TEST  | %s", format_metrics(test_metrics))
    save_json(manifest, output_dir / "predictions_manifest.json")

    results["latency"] = benchmark_latency(model, test_loader, runtime.device)
    LOGGER.info(
        "Inference: %.1f ms/image (%.1f FPS) at batch size %d on %s.",
        results["latency"]["latency_ms_per_image"],
        results["latency"]["fps"],
        eval_bs,
        runtime.device_type,
    )

    save_json(results, output_dir / "results.json")
    cfg.dump(output_dir / "config_resolved.yaml")
    LOGGER.info("Results written to %s", output_dir / "results.json")

    # ------------------------------------------ thresholds + test with intervals
    eval_cfg = cfg.get_path("eval", {}) or {}
    if skip_test:
        LOGGER.info("Skipping the post-training evaluation (--skip-test).")
    elif eval_cfg.get("run_evaluation", True):
        try:
            from .evaluation import evaluate_run_dir, short_source

            report = evaluate_run_dir(
                output_dir,
                data_root=data_root,
                rule=str(eval_cfg.get("threshold_rule", "f1")),
                n_boot=int(eval_cfg.get("bootstrap", 1000)),
                block_len=int(eval_cfg.get("bootstrap_block", 10)),
                seed=int(eval_cfg.get("bootstrap_seed", 0)),
            )
            for group, res in report["test"].items():
                ops = res["operating"]
                LOGGER.info(
                    "EVAL  | %-11s AP=%.4f [%.4f, %.4f] | %s",
                    short_source(group), res["AP"]["value"], *res["AP"]["ci"],
                    " | ".join(
                        f"{name}: thr={op['threshold']:.3f} R={op['recall']['value']:.3f} "
                        f"P={op['precision']['value']:.3f}"
                        for name, op in ops.items()
                    ),
                )
            LOGGER.info("Evaluation written to %s (thresholds: best_model/thresholds.json)",
                        output_dir / "evaluation.json")
        except Exception as exc:  # the training result must survive a reporting failure
            LOGGER.warning("Post-training evaluation failed (%s: %s). Re-run it with: "
                           "python scripts/evaluate_run.py %s", type(exc).__name__, exc, output_dir)
    return results


def _parent_run_id(model_name: str):
    """run_id of the run whose best_model we start from, if it is one."""
    results = Path(model_name).parent / "results.json"
    if Path(model_name).is_dir() and results.is_file():
        import json

        try:
            return json.loads(results.read_text(encoding="utf-8")).get("run_id")
        except (OSError, ValueError):
            return None
    return None


def save_predictions(predictions, path: Path, annotations_fingerprint, dataset) -> Dict[str, Any]:
    """Write COCO predictions compactly and describe them for later verification."""
    import json

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(predictions, fh, separators=(",", ":"))
    return {
        "file": path.name,
        "annotations_fingerprint": annotations_fingerprint,
        "checkpoint": "best_model",
        "detections": len(predictions),
        # The images actually scored (a subset when max_*_samples is set).
        "image_ids": [int(im["id"]) for im in dataset.images],
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config, args.set)
    run(cfg, run_name=args.run_name, skip_test=args.skip_test)


if __name__ == "__main__":
    main()
