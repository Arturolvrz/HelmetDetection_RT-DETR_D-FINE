#!/usr/bin/env python3
"""Run the model study: LP-FT for every model, a learning-rate grid, 3 seeds.

    python scripts/run_model_study.py --plan configs/experiments/models.yaml
    python scripts/run_model_study.py --plan configs/experiments/models.yaml --dry-run
    python scripts/run_model_study.py --plan configs/experiments/models.yaml --phase grid
    python scripts/run_model_study.py --plan configs/experiments/models.yaml --only dfine_m
    python scripts/run_model_study.py --plan configs/experiments/models.yaml --phase report

PHASES (the default, --phase all, runs them in this order)
  grid    for every model: stage 1 on the grid seed, then stage 2 at every grid
          learning rate, all WITHOUT looking at the test split; pick the rate with
          the best validation score; if it sits at an edge of the grid, run one
          extra point beyond that edge and pick again; then score the selected run
          (and only that one) on test. After this phase a one-seed comparison of all
          models already exists.
  final   for every model: stage 1 + stage 2 at the selected rate on the remaining
          seeds, scored on test.
  report  grid tables and figure, then the multi-seed comparison of the selected
          configurations (scripts/compare_experiments.py). Rebuilt after each phase.

LAYOUT
  runs/models/<model>/lp_s<seed>/                stage 1 (heads only)
  runs/models/<model>/lpft_lr<rate>_s<seed>/     stage 2 (one per grid point / seed)
  runs/models/<model>/grid.json                  the search and its selection
  runs/models/_report/                           grid.md, grid.csv, fig_grid.png,
                                                 comparison.md, figures, ...
  runs/models/_status.json                       every run started, ok or not, minutes

Resumable: a finished run is never retrained. A folder without results.json (an
interrupted run) is moved aside to <name>.incomplete-<time>; a stage-2 run whose
stage 1 was retrained since is moved aside to <name>.stale-<time>. A failed run
does not stop the other models.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


# ------------------------------------------------------------------ helpers
def rel(path: Path) -> str:
    """A path as the training scripts receive it: relative to the project when possible."""
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def under_root(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def rate_tag(value: float) -> str:
    """1e-05 -> '1e-05' (folder names); stable for every value in the plan."""
    return f"{value:.0e}"


def yaml_float(value: float) -> str:
    """A float that YAML (and so --set) reads back as a float: '1.0e-05', never '1e-05'."""
    return f"{value:.1e}"


def read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def is_trained(run: Path) -> bool:
    return (run / "results.json").is_file() and (run / "best_model").is_dir()


def is_evaluated(run: Path) -> bool:
    return (run / "evaluation.json").is_file()


def move_aside(run: Path, why: str) -> Path:
    aside = run.with_name(f"{run.name}.{why}-{datetime.now():%Y%m%d-%H%M%S}")
    run.rename(aside)
    return aside


def val_score(run: Path) -> Dict[str, Any]:
    """Validation numbers at the selected epoch of a finished run."""
    res = read_json(run / "results.json")
    sel = res.get("selection") or {}
    best_epoch = sel.get("best_epoch", res.get("best_epoch"))
    entry = next((h for h in res.get("history") or [] if h.get("epoch") == best_epoch), {})
    per_source = {k: v.get("map") for k, v in (entry.get("per_source") or {}).items()}
    value = sel.get("best_value", res.get("best_val_metric"))
    return {
        "value": float(value) if value is not None else float("nan"),
        "metric": sel.get("metric_key", "map_macro"),
        "best_epoch": best_epoch,
        "epochs_run": len(res.get("history") or []),
        "map": entry.get("map"), "map_50": entry.get("map_50"), "per_source_map": per_source,
        "train_minutes": res.get("train_minutes"),
    }


# ------------------------------------------------------------------ the study
class Study:
    def __init__(self, plan_path: Path, args: argparse.Namespace):
        self.plan_path = plan_path
        self.plan = yaml.safe_load(plan_path.read_text(encoding="utf-8")) or {}
        for key in ("output_dir", "seeds", "models", "stage1", "stage2"):
            if key not in self.plan:
                raise SystemExit(f"ERROR: plan {plan_path} is missing {key!r}")
        self.args = args
        self.out = under_root(self.plan["output_dir"])
        self.seeds = [int(s) for s in self.plan["seeds"]]
        self.grid_seed = int(self.plan.get("grid_seed", self.seeds[0]))
        grid = self.plan["stage2"]["grid"]
        if grid.get("key", "train.lr") != "train.lr":
            raise SystemExit("ERROR: this runner searches train.lr only.")
        self.values = sorted(float(v) for v in grid["values"])
        self.extend_low = grid.get("extend_low")
        self.extend_high = grid.get("extend_high")
        self.models = [m for m in self.plan["models"] if not args.only or m["name"] in args.only]
        unknown = set(args.only or []) - {m["name"] for m in self.plan["models"]}
        if unknown:
            raise SystemExit(f"ERROR: --only names not in the plan: {sorted(unknown)}")
        self.status_path = self.out / "_status.json"
        self.status = read_json(self.status_path)
        self.failed: List[str] = []

    # ---- paths
    def model_dir(self, m) -> Path:
        return self.out / m["name"]

    def lp_dir(self, m, seed: int) -> Path:
        return self.model_dir(m) / f"lp_s{seed}"

    def ft_dir(self, m, rate: float, seed: int) -> Path:
        return self.model_dir(m) / f"lpft_lr{rate_tag(rate)}_s{seed}"

    # ---- running things
    def _overrides(self, m, seed: int) -> List[str]:
        return [f"seed={seed}", f"output_dir={rel(self.model_dir(m))}", *self.args.set, *(m.get("set") or [])]

    def _run(self, key: str, command: List[str], target: Path) -> bool:
        print(f"  $ {' '.join(command)}", flush=True)
        if self.args.dry_run:
            return True
        started = time.perf_counter()
        result = subprocess.run(command, cwd=ROOT)
        minutes = (time.perf_counter() - started) / 60
        ok = result.returncode == 0 and is_trained(target)
        self.status[key] = {"ok": ok, "minutes": round(minutes, 1),
                            "finished": datetime.now().isoformat(timespec="seconds"),
                            "evaluated": is_evaluated(target)}
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        self.status_path.write_text(json.dumps(self.status, indent=2), encoding="utf-8")
        print(f"  {'==' if ok else '!!'} {key} {'finished' if ok else f'FAILED (exit {result.returncode})'} "
              f"after {minutes:.1f} min\n", flush=True)
        if not ok:
            self.failed.append(key)
        return ok

    def _clear_incomplete(self, run: Path) -> None:
        if run.exists() and not is_trained(run) and not self.args.dry_run:
            aside = move_aside(run, "incomplete")
            print(f"  moved an interrupted run aside to {aside.name}")

    # ---- stage 1
    def _reuse_stage1(self, m, seed: int, target: Path) -> bool:
        """Copy an identical, already-trained stage-1 run instead of retraining it."""
        template = m.get("reuse_stage1_from")
        if not template:
            return False
        source = under_root(template.format(seed=seed))
        if not is_trained(source):
            print(f"  (no finished run at {rel(source)} to reuse; training stage 1)")
            return False
        from helmet_det.config import load_config
        from helmet_det.evaluation import split_fingerprints

        expected = load_config(under_root(self.plan["stage1"]["config"]),
                               self._overrides(m, seed) + [f"model.name={m['checkpoint']}"])
        got = read_json(source / "results.json")
        have = got.get("config") or {}

        def pick(cfg, path):
            node = cfg
            for part in path.split("."):
                node = node.get(part) if isinstance(node, dict) else None
            return node

        keys = ["seed", "model.name", "model.image_size", "data.root", "augment", "eval.metric_key",
                "train.freeze", "train.lr", "train.backbone_lr", "train.epochs", "train.early_stopping_patience",
                "train.train_batch_size", "train.grad_accum", "train.weight_decay", "train.lr_scheduler",
                "train.warmup_ratio", "train.max_grad_norm", "train.freeze_patterns", "train.trainable_patterns"]
        diffs = [k for k in keys if pick(expected, k) != pick(have, k)]
        data_root = under_root(expected.get_path("data.root", "helmet_dataset"))
        current = split_fingerprints(data_root)
        recorded = (got.get("data") or {}).get("fingerprints") or {}
        if any(recorded.get(role) != current.get(name) for role, name in
               (("train", "train"), ("valid", "valid"), ("test", "test"))):
            diffs.append("data fingerprints")
        if diffs:
            print(f"  (not reusing {rel(source)}: differs in {', '.join(diffs)}; training stage 1)")
            return False
        if self.args.dry_run:
            print(f"  would copy the identical stage-1 run {rel(source)} -> {rel(target)}")
            return True
        shutil.copytree(source, target, ignore=shutil.ignore_patterns("checkpoints"))
        (target / "reused_from.json").write_text(json.dumps(
            {"source": rel(source), "run_id": got.get("run_id"), "copied": datetime.now().isoformat(timespec="seconds"),
             "note": "identical stage-1 config and data; copied instead of retrained"}, indent=2), encoding="utf-8")
        print(f"  copied the identical stage-1 run {rel(source)} -> {rel(target)}")
        return True

    def ensure_stage1(self, m, seed: int) -> Optional[Path]:
        target = self.lp_dir(m, seed)
        key = f"{m['name']}/lp_s{seed}"
        if is_trained(target):
            print(f"[{key}] done")
            return target
        print(f"[{key}] stage 1 (heads only)")
        self._clear_incomplete(target)
        if self._reuse_stage1(m, seed, target):
            return target
        command = [sys.executable, str(ROOT / "train.py"), "--config", str(under_root(self.plan["stage1"]["config"])),
                   "--run-name", target.name, "--skip-test",
                   "--set", *self._overrides(m, seed), f"model.name={m['checkpoint']}"]
        return target if self._run(key, command, target) else None

    # ---- stage 2
    def ensure_stage2(self, m, rate: float, seed: int, score_test: bool) -> Optional[Path]:
        parent = self.lp_dir(m, seed)
        target = self.ft_dir(m, rate, seed)
        key = f"{m['name']}/{target.name}"
        if is_trained(target):
            mine = read_json(target / "results.json").get("init_from_run_id")
            theirs = read_json(parent / "results.json").get("run_id")
            if mine == theirs:
                print(f"[{key}] done")
                if score_test and not is_evaluated(target):
                    self.score_on_test(m, target)
                return target
            print(f"[{key}] STALE: its stage 1 was retrained since -> retraining")
            if not self.args.dry_run:
                print(f"  moved aside to {move_aside(target, 'stale').name}")
        else:
            print(f"[{key}] stage 2 at lr {rate:g}" + ("" if score_test else " (validation only)"))
            self._clear_incomplete(target)
        if not is_trained(parent) and not self.args.dry_run:
            print(f"  SKIPPED: needs stage 1 at {rel(parent)}")
            self.failed.append(key)
            return None
        command = [sys.executable, str(ROOT / "train.py"), "--config", str(under_root(self.plan["stage2"]["config"])),
                   "--run-name", target.name, *([] if score_test else ["--skip-test"]),
                   "--set", *self._overrides(m, seed), f"model.name={rel(parent / 'best_model')}",
                   f"train.lr={yaml_float(rate)}"]
        if not self._run(key, command, target):
            return None
        if score_test and not self.args.dry_run and not is_evaluated(target):
            self.score_on_test(m, target)        # the in-training evaluation failed; retry once
        return target

    def score_on_test(self, m, run: Path) -> bool:
        """Thresholds on validation, then the test split with intervals (test predictions made here)."""
        cfg = (read_json(run / "results.json").get("config") or {}).get("eval") or {}
        command = [sys.executable, str(ROOT / "scripts" / "evaluate_run.py"), str(run), "--regenerate",
                   "--rule", str(cfg.get("threshold_rule", "f1")), "--n-boot", str(cfg.get("bootstrap", 1000)),
                   "--block-len", str(cfg.get("bootstrap_block", 10)), "--seed", str(cfg.get("bootstrap_seed", 0))]
        for item in self.args.set:
            if item.startswith("runtime.device="):
                command += ["--device", item.split("=", 1)[1]]
        print(f"[{m['name']}/{run.name}] scoring the selected configuration on test")
        print(f"  $ {' '.join(command)}", flush=True)
        if self.args.dry_run:
            return True
        ok = subprocess.run(command, cwd=ROOT).returncode == 0 and is_evaluated(run)
        if not ok:
            self.failed.append(f"{m['name']}/{run.name} (test scoring)")
        return ok

    # ---- the grid
    def _points(self, m, rates: List[float]) -> List[Dict[str, Any]]:
        points = []
        for rate in rates:
            run = self.ft_dir(m, rate, self.grid_seed)
            if is_trained(run):
                points.append({"lr": rate, "run": rel(run), **val_score(run)})
        return points

    @staticmethod
    def _best(points: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        valid = [p for p in points if p["value"] == p["value"]]
        return max(valid, key=lambda p: p["value"]) if valid else None

    def grid(self, m) -> Optional[float]:
        print(f"\n{'=' * 78}\n{m.get('label', m['name'])}: grid search on seed {self.grid_seed}\n{'=' * 78}")
        if self.ensure_stage1(m, self.grid_seed) is None and not self.args.dry_run:
            return None
        for rate in self.values:
            self.ensure_stage2(m, rate, self.grid_seed, score_test=False)
        if self.args.dry_run:
            print("  (selection, an edge point if the best rate is at an edge, then test scoring of the selected run)")
            return None

        base = self._points(m, self.values)
        if len(base) < len(self.values):
            print(f"  grid incomplete for {m['name']} ({len(base)}/{len(self.values)} points); no selection")
            return None
        best = self._best(base)
        extension = None
        if best and best["lr"] == self.values[-1] and self.extend_high:
            extension = float(self.extend_high)
        elif best and best["lr"] == self.values[0] and self.extend_low:
            extension = float(self.extend_low)
        rates = list(self.values)
        if extension is not None:
            print(f"  best rate {best['lr']:g} is at the edge of the grid -> one extra point at {extension:g}")
            self.ensure_stage2(m, extension, self.grid_seed, score_test=False)
            rates = sorted(rates + [extension])
        points = self._points(m, rates)
        best = self._best(points)
        if best is None:
            print(f"  no usable validation score for {m['name']}")
            return None

        record = {
            "model": m["name"], "label": m.get("label", m["name"]), "checkpoint": m["checkpoint"],
            "seed": self.grid_seed, "metric": best["metric"], "grid": self.values,
            "extension": extension, "rule": "highest validation score at the selected epoch; "
            "one extra point beyond an edge if the best of the base grid is at that edge",
            "points": points, "selected_lr": best["lr"], "selected_run": best["run"],
            "decided": datetime.now().isoformat(timespec="seconds"),
        }
        (self.model_dir(m) / "grid.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        for p in points:
            mark = "  <- selected" if p is best else ""
            print(f"  lr {p['lr']:<8g} validation {p['metric']} {p['value']:.4f} (epoch {p['best_epoch']}/"
                  f"{p['epochs_run']}){mark}")
        winner = under_root(best["run"])
        if not is_evaluated(winner):
            self.score_on_test(m, winner)
        return best["lr"]

    def selected(self, m) -> Optional[float]:
        record = read_json(self.model_dir(m) / "grid.json")
        return record.get("selected_lr")

    def final(self, m) -> None:
        rate = self.selected(m)
        print(f"\n{'=' * 78}\n{m.get('label', m['name'])}: final seeds\n{'=' * 78}")
        if rate is None:
            if self.args.dry_run:
                print("  (after the grid: stage 1 + stage 2 at the selected rate, seeds "
                      + ", ".join(str(s) for s in self.seeds if s != self.grid_seed) + ")")
            else:
                print(f"  no selection yet for {m['name']} (run --phase grid first); skipped")
            return
        for seed in self.seeds:
            if seed == self.grid_seed:
                run = self.ft_dir(m, rate, seed)
                if is_trained(run) and not is_evaluated(run):
                    self.score_on_test(m, run)
                continue
            if self.ensure_stage1(m, seed) is not None or self.args.dry_run:
                self.ensure_stage2(m, rate, seed, score_test=True)

    # ---- reports
    def report(self) -> None:
        if self.args.dry_run:
            print("\n(report: grid.md, grid.csv, fig_grid.png, then compare_experiments.py)")
            return
        out = self.out / "_report"
        out.mkdir(parents=True, exist_ok=True)
        records = [r for r in (read_json(self.model_dir(m) / "grid.json") for m in self.plan["models"]) if r]
        if not records:
            print("\nNo grid finished yet; nothing to report.")
            return
        write_grid_report(records, out)

        # The comparison: every model's selected configuration, over the seeds.
        experiments, names = [], {}
        for m in self.plan["models"]:
            rate = self.selected(m)
            if rate is None:
                continue
            name = f"{m['name']}/lpft_lr{rate_tag(rate)}"
            names[m["name"]] = name
            experiments.append({"name": name, "label": m.get("label", m["name"])})
        compare_plan = {
            "name": self.plan.get("name", "models"), "output_dir": self.plan["output_dir"],
            "seeds": self.seeds, "experiments": experiments,
            "compare": [[names[a], names[b]] for a, b in self.plan.get("compare", []) if a in names and b in names],
        }
        plan_file = out / "comparison_plan.yaml"
        plan_file.write_text("# Written by run_model_study.py: the selected configuration of every model.\n"
                             + yaml.safe_dump(compare_plan, sort_keys=False), encoding="utf-8")
        print("\nBuilding the comparison ...", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "compare_experiments.py"), "--plan", str(plan_file)],
                       cwd=ROOT)


# ------------------------------------------------------------------ grid report
def write_grid_report(records: List[Dict[str, Any]], out: Path) -> None:
    rows = []
    for r in records:
        for p in r["points"]:
            ps = p.get("per_source_map") or {}
            rows.append({
                "model": r["model"], "label": r["label"], "lr": p["lr"],
                "selected": p["lr"] == r["selected_lr"], "extension": p["lr"] == r.get("extension"),
                "val_" + r["metric"]: p["value"], "val_map": p.get("map"), "val_map_50": p.get("map_50"),
                **{f"val_map_{k.replace('helmet_dataset_', '')}": v for k, v in ps.items()},
                "best_epoch": p["best_epoch"], "epochs_run": p["epochs_run"], "train_minutes": p.get("train_minutes"),
            })
    fields: List[str] = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with open(out / "grid.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    def f(v, d=3):
        return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}"

    metric = records[0]["metric"]
    lines = ["# Grid search — stage-2 learning rate", "",
             f"Seed {records[0]['seed']}, validation split only (the test split is not used here). "
             f"Selection: highest validation `{metric}` at the selected epoch. Base grid "
             + " / ".join(f"{v:g}" for v in records[0]["grid"])
             + "; one extra point beyond an edge when the best base rate is at that edge. "
             "**Bold** = selected.", "",
             f"| model | lr | val {metric} | val mAP50-95 | val mAP50 | chinese | industrial | best epoch | train min |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in records:
        for p in sorted(r["points"], key=lambda p: p["lr"]):
            ps = p.get("per_source_map") or {}
            sel = p["lr"] == r["selected_lr"]
            b = "**" if sel else ""
            note = " (extra edge point)" if p["lr"] == r.get("extension") else ""
            lines.append(
                f"| {r['label']} | {b}{p['lr']:g}{b}{note} | {b}{f(p['value'])}{b} | {f(p.get('map'))} | "
                f"{f(p.get('map_50'))} | {f(ps.get('helmet_dataset_chinese'))} | "
                f"{f(ps.get('helmet_dataset_industrial'))} | {p['best_epoch']}/{p['epochs_run']} | "
                f"{f(p.get('train_minutes'), 0)} |")
    lines += ["", "![grid](fig_grid.png)", ""]
    (out / "grid.md").write_text("\n".join(lines), encoding="utf-8")
    try:
        draw_grid_figure(records, out / "fig_grid.png")
    except Exception as exc:  # the tables matter more than the picture
        print(f"  (grid figure skipped: {type(exc).__name__}: {exc})")
    print(f"\nGrid report: {out / 'grid.md'}")


def draw_grid_figure(records: List[Dict[str, Any]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        from helmet_det.compare import THEME
        theme = THEME["light"]
    except Exception:  # pragma: no cover
        theme = {"surface": "#fcfcfb", "text": "#0b0b0b", "text_secondary": "#52514e", "grid": "#e4e3df",
                 "series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]}
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    fig.set_facecolor(theme["surface"])
    ax.set_facecolor(theme["surface"])
    ax.grid(axis="y", color=theme["grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(theme["grid"])
    ax.tick_params(colors=theme["text_secondary"], length=0, labelsize=9)
    all_rates = sorted({p["lr"] for r in records for p in r["points"]})
    ends = []
    for i, r in enumerate(records):          # colour follows the model in plan order
        color = theme["series"][i % len(theme["series"])]
        pts = sorted(r["points"], key=lambda p: p["lr"])
        xs, ys = [p["lr"] for p in pts], [p["value"] for p in pts]
        ax.plot(xs, ys, color=color, linewidth=2, zorder=2, label=r["label"])
        ax.scatter(xs, ys, s=64, facecolor=theme["surface"], edgecolor=color, linewidth=2, zorder=3)
        sel = next(p for p in pts if p["lr"] == r["selected_lr"])
        ax.scatter([sel["lr"]], [sel["value"]], s=110, color=color, edgecolor=theme["surface"], linewidth=2, zorder=4)
        ends.append((xs[-1], ys[-1], r["label"].split(" (")[0], color))
    ax.set_xscale("log")
    ax.set_xticks(all_rates)
    ax.set_xticklabels([f"{v:g}" for v in all_rates])
    ax.minorticks_off()
    lo, hi = ax.get_ylim()
    gap, placed = (hi - lo) * 0.07, []
    x_right = max(all_rates)
    for _, y, name, _c in sorted(ends, key=lambda t: t[1]):
        y_text = y if not placed else max(y, placed[-1] + gap)
        placed.append(y_text)
        ax.annotate(name, xy=(x_right * 1.12, y_text), fontsize=9, color=theme["text_secondary"],
                    va="center", ha="left", annotation_clip=False)
    ax.set_xlim(min(all_rates) / 1.4, x_right * 2.6)
    metric = records[0]["metric"]
    ax.set_xlabel("stage-2 learning rate (log scale)", color=theme["text_secondary"], fontsize=9)
    ax.set_ylabel(f"validation {metric} (best epoch)", color=theme["text_secondary"], fontsize=9)
    ax.set_title(f"Grid search on seed {records[0]['seed']} (filled marker: selected rate)",
                 color=theme["text"], fontsize=10.5, loc="left", pad=10, fontweight="600")
    legend = ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.15), ncol=3)
    for t in legend.get_texts():
        t.set_color(theme["text_secondary"])
    fig.tight_layout()
    fig.savefig(path, dpi=180, facecolor=theme["surface"])
    plt.close(fig)


# ------------------------------------------------------------------ main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--phase", choices=["all", "grid", "final", "report"], default="all")
    parser.add_argument("--only", nargs="*", default=None, help="Subset of the plan's models.")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="Extra overrides for every run, e.g. runtime.device=cuda")
    parser.add_argument("--dry-run", action="store_true", help="Print what would run; run nothing.")
    args = parser.parse_args()

    study = Study(args.plan.resolve(), args)
    n = len(study.models)
    print(f"model study {study.plan.get('name', args.plan.stem)}: {n} models | grid "
          + " / ".join(f"{v:g}" for v in study.values) + f" on seed {study.grid_seed} | seeds {study.seeds}")
    print(f"output: {rel(study.out)}")

    if args.phase in ("all", "grid"):
        for m in study.models:
            study.grid(m)
        study.report()
    if args.phase in ("all", "final"):
        for m in study.models:
            study.final(m)
        study.report()
    if args.phase == "report":
        study.report()

    if study.failed:
        print(f"\nFailed or skipped: {', '.join(study.failed)}")
        return 1
    print("\nDone." if not args.dry_run else "\n(dry run: nothing was trained)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
