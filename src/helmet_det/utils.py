"""Device / precision resolution, seeding and small helpers."""

from __future__ import annotations

import json
import logging
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

LOGGER = logging.getLogger("helmet_det")


def setup_logging(level: int = logging.INFO, log_file: str | os.PathLike | None = None) -> None:
    fmt = "%(asctime)s | %(levelname)-7s | %(message)s"
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(level=level, format=fmt, handlers=handlers, force=True)
    logging.getLogger("transformers").setLevel(logging.WARNING)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class RuntimeInfo:
    """Everything the rest of the code needs to know about where it is running."""

    device: torch.device
    device_type: str          # "cuda" | "mps" | "cpu"
    precision: str            # "fp32" | "fp16" | "bf16"
    use_cpu: bool
    num_workers: int
    pin_memory: bool

    @property
    def fp16(self) -> bool:
        return self.precision == "fp16"

    @property
    def bf16(self) -> bool:
        return self.precision == "bf16"

    @property
    def autocast_dtype(self):
        if self.precision == "fp16":
            return torch.float16
        if self.precision == "bf16":
            return torch.bfloat16
        return None

    def describe(self) -> str:
        name = self.device_type
        if self.device_type == "cuda":
            name = f"cuda ({torch.cuda.get_device_name(0)})"
        return (
            f"device={name} | precision={self.precision} | "
            f"dataloader_workers={self.num_workers} | pin_memory={self.pin_memory}"
        )


def resolve_runtime(
    device: str = "auto",
    precision: str = "auto",
    num_workers: int | str = "auto",
) -> RuntimeInfo:
    """Pick a device and a numeric precision that actually work on this machine.

    ``device`` and ``precision`` may be "auto"; anything else is honoured as-is so a
    CPU-only laptop and a CUDA workstation can run the exact same config file.
    """
    requested = (device or "auto").lower()

    if requested == "auto":
        if torch.cuda.is_available():
            device_type = "cuda"
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            device_type = "mps"
        else:
            device_type = "cpu"
    else:
        device_type = requested
        if device_type == "cuda" and not torch.cuda.is_available():
            LOGGER.warning("device=cuda requested but CUDA is unavailable -> falling back to CPU.")
            device_type = "cpu"
        if device_type == "mps" and not (
            getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
        ):
            LOGGER.warning("device=mps requested but MPS is unavailable -> falling back to CPU.")
            device_type = "cpu"

    requested_precision = (precision or "auto").lower()
    if requested_precision == "auto":
        if device_type == "cuda":
            resolved_precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        else:
            # Mixed precision on CPU/MPS is slower and numerically fragile for DETR-style losses.
            resolved_precision = "fp32"
    else:
        resolved_precision = requested_precision
        if device_type != "cuda" and resolved_precision in {"fp16", "bf16"}:
            LOGGER.warning(
                "precision=%s is only supported on CUDA here -> falling back to fp32.",
                resolved_precision,
            )
            resolved_precision = "fp32"

    if num_workers == "auto" or num_workers is None:
        cpu_count = os.cpu_count() or 2
        resolved_workers = 0 if device_type == "cpu" else min(8, max(2, cpu_count // 2))
    else:
        resolved_workers = int(num_workers)

    return RuntimeInfo(
        device=torch.device(device_type if device_type != "cuda" else "cuda:0"),
        device_type=device_type,
        precision=resolved_precision,
        use_cpu=device_type == "cpu",
        num_workers=resolved_workers,
        pin_memory=device_type == "cuda",
    )


def count_parameters(model: torch.nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def human_millions(value: int) -> str:
    return f"{value / 1e6:.1f}M"


def save_json(obj: Any, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    def _default(o: Any):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, torch.Tensor):
            return o.detach().cpu().tolist()
        if isinstance(o, Path):
            return str(o)
        return str(o)

    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, default=_default)


def load_json(path: str | os.PathLike) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
