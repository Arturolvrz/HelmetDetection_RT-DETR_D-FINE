"""Model + image-processor construction, kept architecture-agnostic.

Every model in the comparison is loaded through ``AutoModelForObjectDetection`` and
``AutoImageProcessor``, so swapping ``model.name`` in a YAML file is all it takes to
add a fourth candidate.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Tuple

import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection

from .data import CategoryMapping
from .utils import human_millions

LOGGER = logging.getLogger("helmet_det")


# The key sets Hugging Face image processors accept for `size`. These are alternative
# spellings, never combinable: mixing them raises deep inside the processor with a
# message that gives no hint about which config produced it.
VALID_SIZE_KEYSETS: List[set] = [
    {"height", "width"},
    {"shortest_edge"},
    {"shortest_edge", "longest_edge"},
    {"longest_edge"},
    {"max_height", "max_width"},
    {"min_pixels", "max_pixels"},
]


def _normalise_size(image_size: Any) -> Dict[str, int] | None:
    """Accept either {'shortest_edge','longest_edge'} or {'height','width'}."""
    if image_size is None:
        return None
    if isinstance(image_size, int):
        return {"height": image_size, "width": image_size}
    if not isinstance(image_size, dict):
        raise TypeError(f"Unsupported model.image_size: {image_size!r}")

    keys = set(image_size)
    if keys not in VALID_SIZE_KEYSETS:
        allowed = " or ".join("{" + ", ".join(sorted(k)) + "}" for k in VALID_SIZE_KEYSETS)
        raise ValueError(
            f"model.image_size has keys {sorted(keys)}, which is not a valid combination.\n"
            f"Use exactly one of: {allowed}.\n"
            "If your config inherits from another one, note that image_size replaces the "
            "inherited value rather than merging with it — set every key you need in one place."
        )
    return {k: int(v) for k, v in image_size.items()}


def build_image_processor(model_name: str, image_size: Any = None, **kwargs):
    size = _normalise_size(image_size)
    processor_kwargs: Dict[str, Any] = dict(kwargs)
    if size is not None:
        processor_kwargs["size"] = size

    processor = AutoImageProcessor.from_pretrained(model_name, **processor_kwargs)
    LOGGER.info("Image processor: %s | size=%s", type(processor).__name__, getattr(processor, "size", None))
    return processor


def build_model(
    model_name: str,
    categories: CategoryMapping,
    extra_config: Dict[str, Any] | None = None,
) -> torch.nn.Module:
    """Load a COCO-pretrained detector and re-head it for our label space."""
    config_kwargs: Dict[str, Any] = {
        "id2label": categories.id2label,
        "label2id": categories.label2id,
        # The pretrained classification head has 91 COCO classes; ours has 2.
        "ignore_mismatched_sizes": True,
    }
    config_kwargs.update(extra_config or {})

    model = AutoModelForObjectDetection.from_pretrained(model_name, **config_kwargs)
    LOGGER.info(
        "Model: %s (%s) | num_labels=%d",
        model_name,
        type(model).__name__,
        model.config.num_labels,
    )
    return model


# Parameter-name prefixes are consistent across DETR, Deformable DETR, RT-DETR and
# D-FINE: the CNN lives under `model.backbone.`, the transformer encoder under
# `model.encoder.`.
#
# Parameters that are constants of the architecture, never learned. D-FINE declares
# `reg_scale` and `up` (the scale of its box-distribution bins) as parameters with
# requires_grad=False, but a freeze preset that marks "everything else trainable"
# would quietly turn them on. They stay frozen whatever the preset. No RT-DETR or
# DETR parameter matches these names.
ALWAYS_FROZEN: List[str] = [r"\.decoder\.(reg_scale|up)$"]

FREEZE_PRESETS: Dict[str, Dict[str, List[str]]] = {
    "none": {},
    # Standard cheap fine-tune: adapt the detector, keep the COCO-pretrained CNN features.
    "backbone": {"freeze": [r"^model\.backbone\."]},
    # Also freezes the encoder / hybrid encoder. Faster still, noticeably lower mAP.
    "backbone_encoder": {
        "freeze": [
            r"^model\.backbone\.",
            r"^model\.encoder\.",
            r"^model\.(input_projection|input_proj|encoder_input_proj)\b",
        ]
    },
    # Maximum freezing: only the detection heads and query embeddings learn. Fastest,
    # weakest -- included for completeness, not recommended for a real result.
    "heads_only": {
        "trainable": [
            r"class_labels_classifier",
            r"bbox_predictor",
            r"class_embed",
            r"bbox_embed",
            r"enc_score_head",
            r"enc_bbox_head",
            r"query_position_embeddings",
            r"query_pos_head",
            r"denoising_class_embed",
            r"reference_points",
            # D-FINE only: the first decoder layer's box head and the localization
            # quality estimator that adjusts the class scores. They are D-FINE's
            # counterparts of the heads above; no RT-DETR parameter has these names.
            r"pre_bbox_head",
            r"lqe_layers",
        ]
    },
}


def freeze_parameters(
    model: torch.nn.Module,
    preset: str = "none",
    freeze_patterns: List[str] | None = None,
    trainable_patterns: List[str] | None = None,
) -> Dict[str, Any]:
    """Freeze part of the network so only the rest is fine-tuned.

    ``preset`` selects one of ``FREEZE_PRESETS``; ``freeze_patterns`` adds extra regexes
    to the deny-list and ``trainable_patterns``, when given, switches to an allow-list
    where everything *not* matching is frozen. Returns a summary for ``results.json``.
    """
    preset = (preset or "none").lower()
    if preset not in FREEZE_PRESETS:
        raise ValueError(f"Unknown freeze preset {preset!r}; choose from {sorted(FREEZE_PRESETS)}")

    spec = FREEZE_PRESETS[preset]
    deny = list(spec.get("freeze", [])) + list(freeze_patterns or [])
    allow = list(spec.get("trainable", [])) + list(trainable_patterns or [])
    constants = [re.compile(p) for p in ALWAYS_FROZEN]
    fixed = [n for n, _ in model.named_parameters() if any(r.search(n) for r in constants)]

    if not deny and not allow:
        for name, param in model.named_parameters():
            param.requires_grad = name not in fixed
        total = sum(p.numel() for p in model.parameters())
        LOGGER.info("Freezing: none — full fine-tuning, all %s parameters update.", human_millions(total))
        return {"preset": "none", "frozen_parameters": 0, "trainable_parameters": total}

    deny = deny + ALWAYS_FROZEN if fixed else deny
    deny_re = [re.compile(p) for p in deny]
    allow_re = [re.compile(p) for p in allow]

    frozen = trainable = 0
    frozen_top: Dict[str, int] = {}
    for name, param in model.named_parameters():
        if allow_re:
            should_train = any(r.search(name) for r in allow_re)
        else:
            should_train = not any(r.search(name) for r in deny_re)
        # A deny pattern always wins, so the two can be combined.
        if should_train and deny_re and any(r.search(name) for r in deny_re):
            should_train = False

        param.requires_grad = should_train
        if should_train:
            trainable += param.numel()
        else:
            frozen += param.numel()
            top = ".".join(name.split(".")[:2])
            frozen_top[top] = frozen_top.get(top, 0) + param.numel()

    total = frozen + trainable
    LOGGER.info(
        "Freezing preset %r: %s frozen / %s trainable (%.1f%% of the model is frozen).",
        preset,
        human_millions(frozen),
        human_millions(trainable),
        100.0 * frozen / max(total, 1),
    )
    for module, count in sorted(frozen_top.items(), key=lambda kv: -kv[1]):
        LOGGER.info("    frozen: %-32s %s", module, human_millions(count))

    if trainable == 0:
        raise ValueError(
            "Every parameter was frozen — nothing would train. Check freeze/trainable patterns."
        )
    return {
        "preset": preset,
        "freeze_patterns": deny,
        "trainable_patterns": allow,
        "frozen_parameters": frozen,
        "trainable_parameters": trainable,
        "frozen_fraction": frozen / max(total, 1),
    }


def build_param_groups(
    model: torch.nn.Module,
    lr: float,
    backbone_lr: float | None,
    weight_decay: float,
) -> List[Dict[str, Any]]:
    """DETR-family models train best with a lower LR on the pretrained CNN backbone.

    Norm layers and biases are additionally excluded from weight decay.
    """
    backbone_lr = lr if backbone_lr is None else backbone_lr
    no_decay_keys = ("bias", "norm", "bn", "layernorm", "reference_points", "sampling_offsets")

    groups: Dict[Tuple[bool, bool], Dict[str, Any]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_backbone = "backbone" in name
        no_decay = any(key in name.lower() for key in no_decay_keys)
        key = (is_backbone, no_decay)
        if key not in groups:
            groups[key] = {
                "params": [],
                "lr": backbone_lr if is_backbone else lr,
                "weight_decay": 0.0 if no_decay else weight_decay,
                "name": f"{'backbone' if is_backbone else 'head'}_{'nodecay' if no_decay else 'decay'}",
            }
        groups[key]["params"].append(param)

    ordered = sorted(groups.values(), key=lambda g: g["name"])
    for group in ordered:
        LOGGER.info(
            "Param group %-18s | %5d tensors | lr=%.2e | wd=%.2e",
            group["name"],
            len(group["params"]),
            group["lr"],
            group["weight_decay"],
        )
    return ordered


def model_family(model_name: str) -> str:
    # A local checkpoint (e.g. stage two of LP-FT starting from a previous run's
    # best_model) is named after its folder, not its architecture: ask its config.
    from pathlib import Path
    import json

    config_file = Path(model_name) / "config.json"
    if config_file.is_file():
        try:
            with open(config_file, "r", encoding="utf-8") as fh:
                model_type = str(json.load(fh).get("model_type", ""))
            if model_type:
                return model_family(model_type)
        except (OSError, ValueError):
            pass

    lowered = model_name.lower().replace("_", "")
    if "rtdetr" in lowered or "rt-detr" in lowered:
        return "RT-DETR"
    if "deformable" in lowered:
        return "Deformable DETR"
    if "conditional" in lowered:
        return "Conditional DETR"
    if "yolos" in lowered:
        return "YOLOS"
    if "dfine" in lowered or "d-fine" in lowered:
        return "D-FINE"
    if "detr" in lowered:
        return "DETR"
    return model_name.split("/")[-1]
