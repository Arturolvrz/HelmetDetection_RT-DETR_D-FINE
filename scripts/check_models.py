#!/usr/bin/env python3
"""Preflight for the model study: does every model load, fit and train here?

    python scripts/check_models.py --plan configs/experiments/models.yaml
    python scripts/check_models.py --plan configs/experiments/models.yaml --only rtdetr_r50 --steps 8

Run it once before the study (about 5 minutes; it also downloads the checkpoints,
so the long runs start straight away). For every model in the plan it:

  * loads the checkpoint and re-heads it for our two classes
  * reports the parameters trained in stage 1 (heads only) and stage 2 (backbone frozen)
  * runs a few real training steps on real training images, with the batch size,
    precision and freezing the study will use, and reports peak GPU memory and the
    time per step
  * runs one validation batch through post-processing
  * estimates minutes per epoch and hours for the model's part of the study

Nothing is trained or saved except runs/models/_preflight.json. If a model does not
fit in GPU memory, the report says so and which `set:` line to put in the plan.

The time estimate assumes ~6 epochs for stage 1 and ~8 for stage 2 (early stopping
decides the real number), and 3 stage-1 runs + 5.5 stage-2 runs per model.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

STAGE1_EPOCHS, STAGE2_EPOCHS = 6, 8          # typical lengths with early stopping
STAGE1_RUNS, STAGE2_RUNS = 3, 5.5            # per model: 3 seeds; 3 grid + ~0.5 edge + 2 final


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--steps", type=int, default=6, help="Timed training steps per model and stage.")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    import torch
    import transformers

    from helmet_det.config import load_config
    from helmet_det.data import make_collate_fn
    from helmet_det.metrics import evaluate
    from helmet_det.modeling import build_image_processor, build_model, freeze_parameters
    from helmet_det.train import build_datasets
    from helmet_det.transforms import build_train_transform
    from helmet_det.utils import resolve_runtime, set_seed, setup_logging

    setup_logging()
    plan = yaml.safe_load(args.plan.read_text(encoding="utf-8"))
    models = [m for m in plan["models"] if not args.only or m["name"] in args.only]
    stage1_cfg = ROOT / plan["stage1"]["config"]
    stage2_cfg = ROOT / plan["stage2"]["config"]

    runtime = resolve_runtime(device="auto", precision="auto", num_workers=0)
    gpu = {"device": runtime.device_type, "precision": runtime.precision}
    if runtime.device_type == "cuda":
        props = torch.cuda.get_device_properties(0)
        gpu.update(name=props.name, memory_gb=round(props.total_memory / 1024 ** 3, 1))
    print(f"\ntransformers {transformers.__version__} | torch {torch.__version__} | {gpu}\n")

    report: Dict[str, Any] = {"transformers": transformers.__version__, "torch": torch.__version__,
                              "gpu": gpu, "models": {}}
    problems: List[str] = []
    for m in models:
        print("=" * 78 + f"\n{m.get('label', m['name'])}  ({m['checkpoint']})\n" + "=" * 78)
        entry: Dict[str, Any] = {"checkpoint": m["checkpoint"]}
        try:
            overrides = [*args.set, *(m.get("set") or []), f"model.name={m['checkpoint']}"]
            cfg2 = load_config(stage2_cfg, overrides)
            cfg1 = load_config(stage1_cfg, overrides)
            set_seed(0)
            categories, train_ds, val_ds, _ = build_datasets(cfg2, build_train_transform(cfg2.get_path("augment", {})))
            processor = build_image_processor(m["checkpoint"], image_size=cfg2.get_path("model.image_size"),
                                              **(cfg2.get_path("model.processor_kwargs", {}) or {}))
            collate = make_collate_fn(processor)

            for stage, cfg in (("stage1", cfg1), ("stage2", cfg2)):
                model = build_model(m["checkpoint"], categories, cfg.get_path("model.extra_config", {}))
                info = freeze_parameters(model, preset=cfg.get_path("train.freeze", "none"),
                                         freeze_patterns=cfg.get_path("train.freeze_patterns"),
                                         trainable_patterns=cfg.get_path("train.trainable_patterns"))
                model.to(runtime.device).train()
                bs = int(cfg.get_path("train.train_batch_size", 8))
                accum = int(cfg.get_path("train.grad_accum", 1))
                opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                        lr=float(cfg.get_path("train.lr", 1e-4)))
                batches = [collate([train_ds[(i * bs + j) % len(train_ds)] for j in range(bs)])
                           for i in range(args.steps + 2)]
                if runtime.device_type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                times = []
                for i, batch in enumerate(batches):
                    labels = [{k: (v.to(runtime.device) if torch.is_tensor(v) else v) for k, v in lab.items()}
                              for lab in batch.pop("labels")]
                    inputs = {k: v.to(runtime.device) for k, v in batch.items()}
                    if runtime.device_type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    with torch.autocast(runtime.device_type, dtype=runtime.autocast_dtype,
                                        enabled=runtime.precision in ("fp16", "bf16")):
                        loss = model(**inputs, labels=labels).loss
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"non-finite training loss ({float(loss)}) at step {i}")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get_path("train.max_grad_norm", 0.1)))
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    if runtime.device_type == "cuda":
                        torch.cuda.synchronize()
                    if i >= 2:                       # the first steps include warm-up
                        times.append(time.perf_counter() - t0)
                step = sum(times) / len(times)
                steps_per_epoch = math.ceil(len(train_ds) / (bs * accum)) * accum
                peak = torch.cuda.max_memory_allocated() / 1024 ** 3 if runtime.device_type == "cuda" else float("nan")
                entry[stage] = {
                    "trainable_m": info["trainable_parameters"] / 1e6,
                    "total_m": (info["trainable_parameters"] + info["frozen_parameters"]) / 1e6,
                    "batch_size": bs, "grad_accum": accum, "seconds_per_step": step,
                    "train_minutes_per_epoch": step * steps_per_epoch / 60, "peak_memory_gb": peak,
                    "final_loss": float(loss.detach()),
                }
                print(f"  {stage}: {info['trainable_parameters'] / 1e6:.2f}M of "
                      f"{entry[stage]['total_m']:.2f}M trained | batch {bs}x{accum} | {step:.3f} s/step | "
                      f"~{entry[stage]['train_minutes_per_epoch']:.1f} min/epoch of training | "
                      f"peak GPU memory {peak:.1f} GB")
                del opt
                if stage == "stage2":
                    eval_model = model
                else:
                    del model

            # Validation: one batch through the same post-processing the study uses.
            from torch.utils.data import DataLoader, Subset

            ebs = int(cfg2.get_path("train.eval_batch_size", 8))
            loader = DataLoader(Subset(val_ds, list(range(min(len(val_ds), ebs * 2)))), batch_size=ebs,
                                shuffle=False, collate_fn=collate)
            t0 = time.perf_counter()
            metrics = evaluate(eval_model, processor, loader, runtime.device, categories.id2label, 0.001)
            per_image = (time.perf_counter() - t0) / max(1, min(len(val_ds), ebs * 2))
            val_minutes = per_image * len(val_ds) / 60
            entry["validation_minutes_per_epoch"] = val_minutes
            print(f"  validation pass: ok (post-processing works; its map {metrics.get('map', float('nan')):.3f} "
                  f"is meaningless after {args.steps} steps) | ~{val_minutes:.1f} min per epoch")
            del eval_model
            if runtime.device_type == "cuda":
                torch.cuda.empty_cache()

            hours = (STAGE1_RUNS * STAGE1_EPOCHS * (entry["stage1"]["train_minutes_per_epoch"] + val_minutes)
                     + STAGE2_RUNS * STAGE2_EPOCHS * (entry["stage2"]["train_minutes_per_epoch"] + val_minutes)) / 60
            if m.get("reuse_stage1_from"):
                hours -= STAGE1_RUNS * STAGE1_EPOCHS * (entry["stage1"]["train_minutes_per_epoch"] + val_minutes) / 60
            entry["estimated_hours"] = hours
            print(f"  estimated share of the study: ~{hours:.1f} h"
                  + (" (stage-1 runs reused from the recipe study)" if m.get("reuse_stage1_from") else ""))

            if gpu.get("memory_gb"):
                worst = max(entry["stage1"]["peak_memory_gb"], entry["stage2"]["peak_memory_gb"])
                if worst > 0.9 * gpu["memory_gb"]:
                    msg = (f"{m['name']}: peak memory {worst:.1f} GB is close to the GPU's {gpu['memory_gb']} GB. "
                           "In the plan, give this model: set: [train.train_batch_size=4, train.grad_accum=2, "
                           "train.eval_batch_size=4]  (same effective batch).")
                    problems.append(msg)
                    print("  WARNING: " + msg)
            entry["ok"] = True
        except torch.cuda.OutOfMemoryError:
            entry["ok"] = False
            msg = (f"{m['name']}: out of GPU memory. In the plan, give this model: "
                   "set: [train.train_batch_size=4, train.grad_accum=2, train.eval_batch_size=4]")
            problems.append(msg)
            print("  FAILED: " + msg)
            torch.cuda.empty_cache()
        except Exception as exc:  # report and continue with the next model
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
            problems.append(f"{m['name']}: {entry['error']}")
            print(f"  FAILED: {entry['error']}")
        report["models"][m["name"]] = entry
        print()

    total = sum(e.get("estimated_hours", 0) for e in report["models"].values())
    report["estimated_total_hours"] = total
    report["problems"] = problems
    out = ROOT / plan["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "_preflight.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=" * 78)
    print(f"Estimated total: ~{total:.0f} h of training (rough; early stopping decides the real length).")
    if problems:
        print("Fix before starting the study:\n  - " + "\n  - ".join(problems))
        return 1
    print("All models load, fit and train. Start the study with:\n"
          f"  python scripts/run_model_study.py --plan {args.plan.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
