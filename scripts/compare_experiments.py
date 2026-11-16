#!/usr/bin/env python3
"""Compare the recipes of an experiment plan: tables, paired tests, figures.

    python scripts/compare_experiments.py --plan configs/experiments/paper.yaml
    python scripts/compare_experiments.py --plan configs/experiments/paper.yaml --n-boot 2000

Reads every <output_dir>/<experiment>_s<seed>/ that has an evaluation.json and
writes to <output_dir>/_report/:

  comparison.md        tables for the paper: mean +- sd over seeds per source,
                       size and speed, and paired differences with 95% bootstrap
                       intervals
  comparison.json      everything, including per-seed values and intervals
  comparison_long.csv  one row per (experiment, seed, group, metric)
  fig_test_results.png AP and head recall per source, per recipe, with intervals
  fig_validation.png   the selection metric per epoch (mean over seeds, min-max band)

TWO KINDS OF UNCERTAINTY, REPORTED SEPARATELY
  sd over seeds       how much the result moves when only the training randomness
                      changes (initialisation of the new heads, data order)
  bootstrap interval  how much it would move on a different draw of test images;
                      stratified by source, and by blocks of consecutive frames for
                      video. The interval is for the *seed-averaged* metric.
  paired difference   candidate minus reference, both averaged over their seeds,
                      recomputed on each of the same resampled test sets. When its
                      95% interval excludes zero the difference is marked with *.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from helmet_det.evaluation import (  # noqa: E402
    ALL,
    build_run_scores,
    draw_resamples,
    flatten,
    groups_of,
    load_predictions,
    match,
    percentile_ci,
    read_run,
    resampling_units,
    restrict,
    short_source,
)


# ------------------------------------------------------------------ loading
def load_plan(path: Path) -> Dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def plan_dir(plan: Dict[str, Any]) -> Path:
    out = Path(plan["output_dir"])
    return out if out.is_absolute() else ROOT / out


def collect(plan: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """experiment -> finished runs (with evaluation.json), in seed order."""
    runs: Dict[str, List[Dict[str, Any]]] = {}
    base = plan_dir(plan)
    for exp in plan["experiments"]:
        found = []
        for seed in plan["seeds"]:
            d = base / f"{exp['name']}_s{seed}"
            if (d / "evaluation.json").is_file():
                found.append({
                    "seed": seed, "dir": d,
                    "evaluation": json.loads((d / "evaluation.json").read_text(encoding="utf-8")),
                    "results": json.loads((d / "results.json").read_text(encoding="utf-8")),
                })
        runs[exp["name"]] = found
    return runs


def metric_list(class_names: List[str]) -> List[Tuple[str, str]]:
    """(display name, flattened key) for every reported metric."""
    out = [("AP", "AP"), ("AP50", "AP50"), ("AP75", "AP75")]
    for c in class_names:
        out += [(f"{c} recall", f"operating.{c}.recall"),
                (f"{c} precision", f"operating.{c}.precision"),
                (f"{c} F1", f"operating.{c}.f1")]
    return out


def point_value(evaluation: Dict[str, Any], group: str, key: str) -> float:
    node: Any = evaluation["test"].get(group, {})
    for part in key.split("."):
        node = node.get(part, {}) if isinstance(node, dict) else {}
    if isinstance(node, dict) and "value" in node:
        return float(node["value"])
    return float(node) if isinstance(node, (int, float)) else float("nan")


def train_minutes(runs_by_exp: Dict[str, List[Dict]], plan: Dict[str, Any], exp_name: str, seed: int) -> float:
    """Training time of a run, including the stage it was initialised from."""
    exp = next(e for e in plan["experiments"] if e["name"] == exp_name)
    run = next((r for r in runs_by_exp[exp_name] if r["seed"] == seed), None)
    if run is None:
        return float("nan")
    minutes = float(run["results"].get("train_minutes") or float("nan"))
    parent = exp.get("init_from")
    if parent and parent in runs_by_exp:
        minutes += train_minutes(runs_by_exp, plan, parent, seed)
    else:
        # The parent stage is not an experiment of this plan (the model study's
        # stage 1): follow the checkpoint the run was initialised from.
        minutes += _parent_minutes(run["results"])
    return minutes


def _parent_minutes(results: Dict[str, Any], depth: int = 0) -> float:
    """Training minutes of the run(s) a run was initialised from (0 when none)."""
    init = results.get("init_from")
    if not init or depth > 5:
        return 0.0
    path = Path(init)
    path = path if path.is_absolute() else ROOT / path
    parent_file = path.parent / "results.json"
    if not parent_file.is_file():          # a pretrained checkpoint, not one of our runs
        return 0.0
    parent = json.loads(parent_file.read_text(encoding="utf-8"))
    return float(parent.get("train_minutes") or float("nan")) + _parent_minutes(parent, depth + 1)


def nanstd(values: List[float]) -> float:
    arr = np.asarray([v for v in values if v == v])
    return float(arr.std(ddof=1)) if len(arr) > 1 else float("nan")


def nanmean(values: List[float]) -> float:
    arr = np.asarray([v for v in values if v == v])
    return float(arr.mean()) if len(arr) else float("nan")


# ---------------------------------------------------------------- bootstrap
def paired_bootstrap(runs: Dict[str, List[Dict]], keys: List[str], groups: List[str],
                     n_boot: int, block_len: int, seed: int) -> Dict[str, Dict[str, np.ndarray]]:
    """experiment -> flattened key -> (n_boot,) seed-averaged metric per resample."""
    first = next(r for rs in runs.values() for r in rs)
    data_root = Path(first["evaluation"]["data"]["root"])
    if not data_root.is_absolute() and not data_root.exists():
        data_root = ROOT / data_root
    test_fp = first["evaluation"]["data"]["fingerprints"].get("test")
    for rs in runs.values():
        for r in rs:
            fp = r["evaluation"]["data"]["fingerprints"].get("test")
            if fp != test_fp:
                raise SystemExit(f"ERROR: {r['dir'].name} was evaluated on a different test file "
                                 f"({fp} != {test_fp}); runs are not comparable.")

    test_ann = json.loads((data_root / "test" / "_annotations.coco.json").read_text(encoding="utf-8"))
    scorers: Dict[str, List] = defaultdict(list)
    image_order = None
    for exp, rs in runs.items():
        for r in rs:
            run = read_run(r["dir"])
            ann = restrict(test_ann, (run.manifest.get("test") or {}).get("image_ids"))
            m = match(ann, load_predictions(run, "test"))
            if image_order is None:
                image_order, reference = m.image_ids, m
            elif m.image_ids != image_order:
                raise SystemExit(f"ERROR: {r['dir'].name} scored a different set of test images.")
            thresholds = {g: {name: d["threshold"] for name, d in per.items()}
                          for g, per in r["evaluation"]["thresholds"].items()}
            for g in groups_of(m):
                thresholds.setdefault(g, dict(thresholds[ALL]))
            scorers[exp].append(build_run_scores(m, thresholds))

    draws = draw_resamples(resampling_units(reference, block_len), len(image_order), n_boot, seed)
    wanted = {f"{g}.{k}" for g in groups for k in keys}
    samples: Dict[str, Dict[str, List[float]]] = {e: defaultdict(list) for e in scorers}
    started = time.perf_counter()
    for i, w in enumerate(draws):
        for exp, per_seed in scorers.items():
            flats = [flatten(s.metrics(w, groups)) for s in per_seed]
            for key in wanted:
                samples[exp][key].append(nanmean([f.get(key, float("nan")) for f in flats]))
        if (i + 1) % max(1, n_boot // 10) == 0:
            elapsed = time.perf_counter() - started
            print(f"  bootstrap {i + 1}/{n_boot}  ({elapsed:.0f}s, ~{elapsed / (i + 1) * (n_boot - i - 1):.0f}s left)")
    return {e: {k: np.asarray(v) for k, v in d.items()} for e, d in samples.items()}


# ------------------------------------------------------------------ figures
def draw_figures(summary: Dict[str, Any], plan: Dict[str, Any], runs: Dict[str, List[Dict]],
                 groups: List[str], out_dir: Path, head_class: str) -> List[Path]:
    import warnings

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    try:
        from helmet_det.compare import THEME
    except Exception:  # pragma: no cover
        THEME = {"light": {"surface": "#fcfcfb", "text": "#0b0b0b", "text_secondary": "#52514e",
                           "grid": "#e4e3df", "series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]}}
    theme = THEME["light"]
    exps = [e for e in plan["experiments"] if runs.get(e["name"])]
    # Colour follows the recipe in plan order, never its rank.
    color = {e["name"]: theme["series"][i % len(theme["series"])] for i, e in enumerate(plan["experiments"])}
    written: List[Path] = []

    def style(ax, title="", grid_axis="x"):
        ax.set_facecolor(theme["surface"])
        ax.grid(axis=grid_axis, color=theme["grid"], linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(theme["grid"])
        ax.tick_params(colors=theme["text_secondary"], length=0, labelsize=9)
        if title:
            ax.set_title(title, color=theme["text"], fontsize=10.5, loc="left", pad=8, fontweight="600")

    # ---- figure 1: AP and head recall per source ---------------------------
    rows = [("AP", "AP", False), (f"operating.{head_class}.recall", f"{head_class} recall", True)]
    fig, axes = plt.subplots(len(rows), len(groups), figsize=(3.6 * len(groups), 1.4 + 0.62 * len(exps) * len(rows)),
                             squeeze=False)
    fig.set_facecolor(theme["surface"])
    for r, (key, short, proportion) in enumerate(rows):
        lo_all, hi_all = [], []
        for c, g in enumerate(groups):
            ax = axes[r][c]
            for y, e in enumerate(exps):
                stats = summary["experiments"][e["name"]]["metrics"][g][key]
                y_pos = len(exps) - 1 - y
                lo, hi = stats["ci_of_mean"]
                if lo == lo:
                    ax.plot([lo, hi], [y_pos, y_pos], color=color[e["name"]], linewidth=2, zorder=2,
                            solid_capstyle="round")
                    lo_all.append(lo); hi_all.append(hi)
                for v in stats["per_seed"]:
                    if v == v:
                        ax.scatter(v, y_pos, s=26, facecolor=theme["surface"], edgecolor=color[e["name"]],
                                   linewidth=1.2, zorder=3)
                        lo_all.append(v); hi_all.append(v)
                if stats["mean"] == stats["mean"]:
                    ax.scatter(stats["mean"], y_pos, s=70, color=color[e["name"]],
                               edgecolor=theme["surface"], linewidth=1.6, zorder=4)
            ax.set_yticks(range(len(exps)))
            ax.set_yticklabels([e.get("label", e["name"]) for e in reversed(exps)] if c == 0 else [], fontsize=9,
                               color=theme["text"])
            ax.set_ylim(-0.7, len(exps) - 0.3)
            style(ax, title=f"{short_source(g)} · {short}")
        if lo_all:
            span = max(hi_all) - min(lo_all)
            pad = span * 0.08 if span > 0 else 0.02
            lo_x, hi_x = min(lo_all) - pad, max(hi_all) + pad
            if proportion:                       # a recall lives in [0, 1]
                lo_x, hi_x = max(0.0, lo_x), min(1.0, hi_x)
                room = (hi_x - lo_x) * 0.03 or 0.01  # keep markers at the edge whole
                lo_x, hi_x = lo_x - room, hi_x + room
            for c in range(len(groups)):
                axes[r][c].set_xlim(lo_x, hi_x)
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=8, color=theme["text_secondary"], label="mean over seeds"),
        plt.Line2D([], [], marker="o", linestyle="", markersize=6, markerfacecolor=theme["surface"],
                   markeredgecolor=theme["text_secondary"], label="single seed"),
        plt.Line2D([], [], color=theme["text_secondary"], linewidth=2, label="95% bootstrap interval of the mean"),
    ]
    legend = fig.legend(handles=handles, loc="lower left", ncol=3, frameon=False, fontsize=9,
                        bbox_to_anchor=(0.01, 0.0))
    for t in legend.get_texts():
        t.set_color(theme["text_secondary"])
    fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=2.0)
    path = out_dir / "fig_test_results.png"
    fig.savefig(path, dpi=180, facecolor=theme["surface"])
    plt.close(fig)
    written.append(path)

    # ---- figure 2: validation selection metric per epoch -------------------
    fig, ax = plt.subplots(figsize=(8.8, 4.4))
    fig.set_facecolor(theme["surface"])
    style(ax, grid_axis="y")
    ends = []
    metric_key = None
    for e in exps:
        curves = []
        for r in runs[e["name"]]:
            hist = r["results"].get("history") or []
            metric_key = metric_key or (r["results"].get("selection") or {}).get("metric_key", "map")
            curves.append([(h["epoch"], (h.get("selection_metric") or {}).get("value", h.get("map")))
                           for h in hist])
        if not curves:
            continue
        epochs = sorted({ep for c in curves for ep, _ in c})
        arr = np.asarray([[dict(c).get(ep, np.nan) for ep in epochs] for c in curves], dtype=float)
        with warnings.catch_warnings():               # early stopping leaves NaN tails
            warnings.simplefilter("ignore", RuntimeWarning)
            mean, low, high = np.nanmean(arr, axis=0), np.nanmin(arr, axis=0), np.nanmax(arr, axis=0)
        ax.fill_between(epochs, low, high, color=color[e["name"]], alpha=0.14, linewidth=0, zorder=1)
        ax.plot(epochs, mean, color=color[e["name"]], linewidth=2, zorder=3, label=e.get("label", e["name"]))
        ends.append((epochs[-1], float(mean[-1]), e.get("label", e["name"]).split(" (")[0]))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    # Direct labels at the line ends, nudged apart when they would collide.
    if ends:
        lo, hi = ax.get_ylim()
        gap = (hi - lo) * 0.07
        placed: List[float] = []
        x_right = max(x for x, _, _ in ends)
        for x, y, name in sorted(ends, key=lambda t: t[1]):
            y_text = y if not placed else max(y, placed[-1] + gap)
            placed.append(y_text)
            ax.annotate(name, xy=(x_right + 0.15, y_text), fontsize=9, color=theme["text_secondary"],
                        va="center", ha="left", annotation_clip=False)
        ax.set_xlim(right=x_right + 0.9)
    ax.set_xlabel("epoch (LP-FT: epochs of its second stage)", color=theme["text_secondary"], fontsize=9)
    ax.set_ylabel(f"validation {metric_key}", color=theme["text_secondary"], fontsize=9)
    ax.set_title("Validation metric used to select the checkpoint (line: mean over seeds; band: min-max)",
                 color=theme["text"], fontsize=10.5, loc="left", pad=10, fontweight="600")
    legend = ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.13), ncol=3)
    for t in legend.get_texts():
        t.set_color(theme["text_secondary"])
    fig.tight_layout()
    path = out_dir / "fig_validation.png"
    fig.savefig(path, dpi=180, facecolor=theme["surface"])
    plt.close(fig)
    written.append(path)
    return written


# ----------------------------------------------------------------- markdown
def fmt(v: float, digits: int = 3) -> str:
    return "–" if v != v else f"{v:.{digits}f}"


def render(summary: Dict[str, Any], plan: Dict[str, Any], metrics: List[Tuple[str, str]], groups: List[str]) -> str:
    exps = [e for e in plan["experiments"] if summary["experiments"].get(e["name"], {}).get("seeds")]
    lines = [f"# Comparison — {plan.get('name', 'experiments')}", "",
             f"Generated {summary['created']}. Test split fingerprint `{summary['test_fingerprint']}`. "
             f"Values: mean ± sd over seeds. Brackets: 95% bootstrap interval of the seed mean "
             f"({summary['n_boot']} resamples, stratified by source, blocks of {summary['block_len']} "
             "consecutive frames for video). Operating metrics use per-class thresholds chosen on "
             "validation (see each run's evaluation.md).", ""]
    for g in groups:
        lines += [f"## {short_source(g)}", ""]
        shown = metrics[:3] + [m for m in metrics[3:] if not m[0].endswith("F1")]
        lines.append("| recipe | seeds | " + " | ".join(n for n, _ in shown) + " | train min |")
        lines.append("|---|---|" + "---|" * len(shown) + "---|")
        for e in exps:
            s = summary["experiments"][e["name"]]
            cells = []
            for name, key in shown:
                st = s["metrics"][g][key]
                ci = st["ci_of_mean"]
                cell = f"{fmt(st['mean'])} ± {fmt(st['sd'])}"
                if key in ("AP", "AP50") and ci[0] == ci[0]:
                    cell += f" [{fmt(ci[0])}, {fmt(ci[1])}]"
                cells.append(cell)
            tm = s["train_minutes"]
            lines.append(f"| {e.get('label', e['name'])} | {len(s['seeds'])} | " + " | ".join(cells)
                         + f" | {fmt(tm['mean'], 0)} ± {fmt(tm['sd'], 0)} |")
        lines.append("")

    lines += ["## Size and speed", "",
              "Trained = parameters updated in the reported run (for LP-FT, its second stage). "
              "Inference: model forward pass only "
              "(no post-processing), fp32, measured at the end of each run on the training GPU; "
              "mean over seeds.", "",
              "| recipe | parameters (M) | trained (M) | inference ms/image | FPS | train min |",
              "|---|---|---|---|---|---|"]
    for e in exps:
        s = summary["experiments"][e["name"]]
        z, tm = s.get("size") or {}, s["train_minutes"]
        lines.append(f"| {e.get('label', e['name'])} | {fmt(z.get('params_m', float('nan')), 1)} | "
                     f"{fmt(z.get('trainable_m', float('nan')), 1)} | {fmt(z.get('latency_ms', float('nan')), 1)} | "
                     f"{fmt(z.get('fps', float('nan')), 0)} | {fmt(tm['mean'], 0)} ± {fmt(tm['sd'], 0)} |")
    lines.append("")

    if summary["comparisons"]:
        lines += ["## Paired differences (candidate − reference)", "",
                  "Both sides averaged over their seeds and recomputed on the same resampled test sets. "
                  "`*` = the 95% interval excludes zero.", "",
                  "| candidate − reference | group | metric | Δ | 95% interval |", "|---|---|---|---|---|"]
        label = {e["name"]: e.get("label", e["name"]) for e in plan["experiments"]}
        for c in summary["comparisons"]:
            if c["delta"] != c["delta"]:
                continue
            star = " *" if c["ci"][0] == c["ci"][0] and (c["ci"][0] > 0 or c["ci"][1] < 0) else ""
            lines.append(f"| {label[c['candidate']]} − {label[c['reference']]} | {short_source(c['group'])} | "
                         f"{c['metric']} | {c['delta']:+.3f}{star} | [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] |")
        lines.append("")
    missing = [e["name"] for e in plan["experiments"] if len(summary["experiments"][e["name"]]["seeds"]) < len(plan["seeds"])]
    if missing:
        lines += [f"> Incomplete: {', '.join(missing)} ha{'s' if len(missing) == 1 else 've'} fewer finished "
                  f"seeds than the plan's {len(plan['seeds'])}.", ""]
    lines += ["![test results](fig_test_results.png)", "", "![validation](fig_validation.png)", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--block-len", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    plan = load_plan(args.plan)
    runs = collect(plan)
    runs = {k: v for k, v in runs.items() if v}
    if not runs:
        raise SystemExit(f"No evaluated runs under {plan_dir(plan)} yet.")
    print("finished runs: " + ", ".join(f"{k} x{len(v)}" for k, v in runs.items()))

    any_eval = next(iter(runs.values()))[0]["evaluation"]
    groups = list(any_eval["test"].keys())
    class_names = list(any_eval["test"][ALL]["operating"].keys())
    metrics = metric_list(class_names)
    keys = [k for _, k in metrics]

    print(f"paired bootstrap: {args.n_boot} resamples over {sum(len(v) for v in runs.values())} runs")
    samples = paired_bootstrap(runs, keys, groups, args.n_boot, args.block_len, args.seed) if args.n_boot else {}

    summary: Dict[str, Any] = {
        "plan": plan.get("name"), "created": datetime.now().isoformat(timespec="seconds"),
        "n_boot": args.n_boot, "block_len": args.block_len,
        "test_fingerprint": any_eval["data"]["fingerprints"].get("test"),
        "experiments": {}, "comparisons": [],
    }
    long_rows = []
    for exp in plan["experiments"]:
        name = exp["name"]
        rs = runs.get(name, [])
        entry = {"label": exp.get("label", name), "seeds": [r["seed"] for r in rs],
                 "best_epoch": [r["results"].get("best_epoch") for r in rs], "metrics": {}}
        tms = [train_minutes(runs, plan, name, r["seed"]) for r in rs] if rs else []
        entry["train_minutes"] = {"mean": nanmean(tms), "sd": nanstd(tms), "per_seed": tms}
        entry["size"] = {
            "params_m": nanmean([float((r["results"].get("parameters") or {}).get("total", float("nan"))) / 1e6
                                 for r in rs]),
            "trainable_m": nanmean([float((r["results"].get("parameters") or {}).get("trainable", float("nan"))) / 1e6
                                    for r in rs]),
            "latency_ms": nanmean([float((r["results"].get("latency") or {}).get("latency_ms_per_image", float("nan")))
                                   for r in rs]),
            "fps": nanmean([float((r["results"].get("latency") or {}).get("fps", float("nan"))) for r in rs]),
        }
        for g in groups:
            entry["metrics"][g] = {}
            for disp, key in metrics:
                vals = [point_value(r["evaluation"], g, key) for r in rs]
                boot = samples.get(name, {}).get(f"{g}.{key}")
                entry["metrics"][g][key] = {
                    "name": disp, "mean": nanmean(vals), "sd": nanstd(vals), "per_seed": vals,
                    "ci_of_mean": percentile_ci(boot) if boot is not None else [float("nan")] * 2,
                }
                for r, v in zip(rs, vals):
                    long_rows.append({"experiment": name, "seed": r["seed"], "group": g, "metric": disp, "value": v})
        summary["experiments"][name] = entry

    for cand, ref in plan.get("compare", []):
        if cand not in samples or ref not in samples:
            continue
        for g in groups:
            for disp, key in metrics:
                if disp.endswith("F1"):
                    continue
                d = samples[cand][f"{g}.{key}"] - samples[ref][f"{g}.{key}"]
                delta = summary["experiments"][cand]["metrics"][g][key]["mean"] - \
                    summary["experiments"][ref]["metrics"][g][key]["mean"]
                summary["comparisons"].append({
                    "candidate": cand, "reference": ref, "group": g, "metric": disp, "delta": delta,
                    "ci": percentile_ci(d),
                    "share_of_resamples_le_0": float(np.mean(d[d == d] <= 0)) if np.any(d == d) else float("nan"),
                })

    out_dir = plan_dir(plan) / "_report"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(out_dir / "comparison_long.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["experiment", "seed", "group", "metric", "value"])
        writer.writeheader()
        writer.writerows(long_rows)
    if not args.no_figures:
        draw_figures(summary, plan, runs, groups, out_dir,
                     head_class="head" if "head" in class_names else class_names[0])
    (out_dir / "comparison.md").write_text(render(summary, plan, metrics, groups), encoding="utf-8")
    print(f"\nReport: {out_dir / 'comparison.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
