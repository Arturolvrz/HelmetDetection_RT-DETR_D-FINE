"""Training callbacks: per-epoch validation, best-checkpoint tracking, early stopping."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import TrainerCallback

from .metrics import evaluate, format_metrics
from .utils import save_json

LOGGER = logging.getLogger("helmet_det")


def resolve_metric(metrics: Dict[str, Any], key: str) -> float:
    """Read a selection metric out of an evaluate() result.

    ``map`` / ``map_50`` / ``map_macro`` ...   a top-level value
    ``map@helmet_dataset_industrial``         a per-source value (``map@industrial`` also works)
    """
    value = metrics.get(key)
    if isinstance(value, (int, float)):
        return float(value)
    if "@" in key:
        name, source = key.split("@", 1)
        for src, values in (metrics.get("per_source") or {}).items():
            if source in (src, src.replace("helmet_dataset_", "", 1)):
                v = values.get(name)
                return float(v) if isinstance(v, (int, float)) else float("nan")
    return float("nan")


class ValidationCallback(TrainerCallback):
    """Runs the project's own COCO evaluation at the end of every epoch.

    Keeps a history for the learning curves, saves the best weights by ``metric_key``
    and can stop training early when validation stops improving. ``metric_key`` can
    name a per-source metric (see ``resolve_metric``) or ``map_macro``, the mean of
    the per-source mAPs, so that a small target domain is not outvoted by a large
    auxiliary one when the checkpoint is chosen.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        image_processor,
        val_loader,
        device: torch.device,
        id2label: Dict[int, str],
        output_dir: str | Path,
        metric_key: str = "map",
        threshold: float = 0.001,
        early_stopping_patience: int | None = None,
        eval_every: int = 1,
        max_eval_batches: int | None = None,
        image_sources: Dict[int, str | None] | None = None,
        confidence_threshold: float = 0.5,
    ) -> None:
        self.image_sources = image_sources
        self.confidence_threshold = confidence_threshold
        self._warned_metric = False
        self.model = model
        self.image_processor = image_processor
        self.val_loader = val_loader
        self.device = device
        self.id2label = id2label
        self.output_dir = Path(output_dir)
        self.metric_key = metric_key
        self.threshold = threshold
        self.early_stopping_patience = early_stopping_patience
        self.eval_every = max(1, int(eval_every))
        self.max_eval_batches = max_eval_batches

        self.history: List[Dict[str, Any]] = []
        self.best_score = -float("inf")
        self.best_epoch = -1
        self.epochs_without_improvement = 0
        self._epoch_start = time.perf_counter()
        self._train_loss_buffer: List[float] = []

    # ------------------------------------------------------------------ hooks
    def on_epoch_begin(self, args, state, control, **kwargs):
        self._epoch_start = time.perf_counter()
        self._train_loss_buffer = []
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            self._train_loss_buffer.append(float(logs["loss"]))
        return control

    def on_epoch_end(self, args, state, control, **kwargs):
        epoch = int(round(state.epoch or 0))
        train_seconds = time.perf_counter() - self._epoch_start

        if epoch % self.eval_every != 0:
            return control

        metrics = evaluate(
            model=self.model,
            image_processor=self.image_processor,
            dataloader=self.val_loader,
            device=self.device,
            id2label=self.id2label,
            threshold=self.threshold,
            compute_loss=True,
            max_batches=self.max_eval_batches,
            image_sources=self.image_sources,
            confidence_threshold=self.confidence_threshold,
        )
        self.model.train()

        record: Dict[str, Any] = {
            "epoch": epoch,
            "train_loss": (
                float(sum(self._train_loss_buffer) / len(self._train_loss_buffer))
                if self._train_loss_buffer
                else float("nan")
            ),
            "train_seconds": train_seconds,
            "learning_rate": _current_lr(kwargs.get("optimizer")),
        }
        record.update({k: v for k, v in metrics.items() if not k.startswith("_")})
        record["val_loss"] = metrics.get("loss", float("nan"))
        score = resolve_metric(metrics, self.metric_key)
        record["selection_metric"] = {"key": self.metric_key, "value": score}
        self.history.append(record)

        LOGGER.info(
            "[epoch %d] train_loss=%.4f | %s | %.1fs",
            epoch,
            record["train_loss"],
            format_metrics(metrics),
            train_seconds,
        )
        save_json(self.history, self.output_dir / "history.json")

        if score != score and not self._warned_metric:
            self._warned_metric = True
            available = [k for k, v in metrics.items() if isinstance(v, (int, float))]
            sources = list((metrics.get("per_source") or {}))
            LOGGER.error(
                "Selection metric %r is not available (NaN); no checkpoint will be chosen on it. "
                "Top-level keys: %s. Per-source keys use name@source with sources %s.",
                self.metric_key, available, sources,
            )
        if score == score and score > self.best_score:  # score == score filters NaN
            self.best_score = float(score)
            self.best_epoch = epoch
            self.epochs_without_improvement = 0
            best_dir = self.output_dir / "best_model"
            self.model.save_pretrained(best_dir)
            self.image_processor.save_pretrained(best_dir)
            save_json(
                {"epoch": epoch, self.metric_key: self.best_score, **{k: v for k, v in metrics.items() if not k.startswith("_")}},
                best_dir / "val_metrics.json",
            )
            LOGGER.info("New best %s=%.4f at epoch %d -> saved to %s", self.metric_key, score, epoch, best_dir)
        else:
            self.epochs_without_improvement += 1
            if (
                self.early_stopping_patience is not None
                and self.epochs_without_improvement >= self.early_stopping_patience
            ):
                LOGGER.info(
                    "Early stopping: no %s improvement for %d evaluations (best=%.4f @ epoch %d).",
                    self.metric_key,
                    self.epochs_without_improvement,
                    self.best_score,
                    self.best_epoch,
                )
                control.should_training_stop = True

        return control


def _current_lr(optimizer) -> float:
    try:
        return float(optimizer.param_groups[0]["lr"])
    except Exception:
        return float("nan")
