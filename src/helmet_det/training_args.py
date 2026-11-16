"""Version-tolerant construction of ``TrainingArguments``.

The Transformers Trainer API keeps moving (``warmup_ratio`` disappeared in v5,
``evaluation_strategy`` became ``eval_strategy`` in 4.41, ``tokenizer`` became
``processing_class``). Rather than pinning one exact release, unsupported keyword
arguments are dropped with a warning so the same project runs on a 4.4x install
and on a 5.x install.
"""

from __future__ import annotations

import inspect
import logging
from typing import Any, Dict

from transformers import Trainer, TrainingArguments

LOGGER = logging.getLogger("helmet_det")


def _supported(cls) -> set[str]:
    return set(inspect.signature(cls.__init__).parameters)


def make_training_args(**kwargs: Any) -> TrainingArguments:
    supported = _supported(TrainingArguments)
    accepted: Dict[str, Any] = {}
    dropped: list[str] = []

    for key, value in kwargs.items():
        if value is None:
            continue
        if key in supported:
            accepted[key] = value
        elif key == "eval_strategy" and "evaluation_strategy" in supported:
            accepted["evaluation_strategy"] = value
        elif key == "warmup_ratio" and "warmup_ratio" not in supported:
            dropped.append(key)  # handled by the caller, which computes warmup_steps
        else:
            dropped.append(key)

    if dropped:
        LOGGER.debug("TrainingArguments: unsupported in this version, ignored -> %s", dropped)

    return TrainingArguments(**accepted)


def make_trainer(model, args, data_collator, train_dataset, processor, optimizers, callbacks):
    supported = _supported(Trainer)
    kwargs: Dict[str, Any] = {
        "model": model,
        "args": args,
        "data_collator": data_collator,
        "train_dataset": train_dataset,
        "optimizers": optimizers,
        "callbacks": callbacks,
    }
    if "processing_class" in supported:
        kwargs["processing_class"] = processor
    elif "tokenizer" in supported:
        kwargs["tokenizer"] = processor
    return Trainer(**kwargs)
