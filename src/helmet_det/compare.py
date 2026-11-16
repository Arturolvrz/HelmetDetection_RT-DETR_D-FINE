"""Aggregate finished runs into one comparison table plus figures.

    python compare.py --runs runs --out reports

Reads every ``runs/*/results.json`` and writes ``comparison.csv``,
``comparison.md`` and four figures. The CSV/markdown table is the accessible
counterpart to the charts -- every number plotted is also readable as text.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .utils import load_json, setup_logging  # noqa: E402

LOGGER = logging.getLogger("helmet_det")

# Categorical slots 1-3 of the validated reference palette. Fixed order, never
# cycled: model i always keeps its hue regardless of how many runs are present.
THEME = {
    "light": {
        "surface": "#fcfcfb",
        "text": "#0b0b0b",
        "text_secondary": "#52514e",
        "grid": "#e4e3df",
        "series": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"],
    },
    "dark": {
        "surface": "#1a1a19",
        "text": "#ffffff",
        "text_secondary": "#c3c2b7",
        "grid": "#383835",
        "series": ["#3987e5", "#d95926", "#199e70", "#c98500"],
    },
}

# Colour follows the model, never its rank: a run that climbs the table keeps its hue.
CANONICAL_ORDER = ["DETR", "Deformable DETR", "RT-DETR", "Conditional DETR", "YOLOS", "D-FINE"]


def assign_colors(names: List[str], theme: Dict[str, Any]) -> Dict[str, str]:
    unique = list(dict.fromkeys(names))
    ordered = [n for n in CANONICAL_ORDER if n in unique]
    ordered += sorted(n for n in unique if n not in ordered)
    return {name: theme["series"][i % len(theme["series"])] for i, name in enumerate(ordered)}


METRIC_LABELS = {
    "map": "mAP@[.50:.95]",
    "map_50": "mAP@0.50",
    "map_75": "mAP@0.75",
    "map_small": "mAP small",
    "map_medium": "mAP medium",
    "map_large": "mAP large",
    "mar_100": "AR@100",
}


# --------------------------------------------------------------------- loading
def collect_runs(runs_dir: Path) -> List[Dict[str, Any]]:
    results = []
    for path in sorted(runs_dir.glob("*/results.json")):
        try:
            results.append(load_json(path))
        except Exception as exc:  # pragma: no cover
            LOGGER.warning("Skipping %s (%s)", path, exc)
    if not results:
        raise SystemExit(f"No results.json found under {runs_dir}/. Train a model first.")
    LOGGER.info("Found %d run(s): %s", len(results), [r.get("run_name") for r in results])
    return results


def build_table(results: List[Dict[str, Any]], split: str = "test") -> pd.DataFrame:
    rows = []
    for res in results:
        metrics = res.get(f"{split}_metrics") or res.get("val_metrics") or {}
        latency = res.get("latency", {})
        row: Dict[str, Any] = {
            "run": res.get("run_name"),
            "model": res.get("model_family", res.get("model_name")),
            "checkpoint": res.get("model_name"),
            "params_M": res.get("parameters", {}).get("total", 0) / 1e6,
            "epochs_run": len(res.get("history", [])),
            "best_epoch": res.get("best_epoch"),
            "train_min": res.get("train_minutes"),
            "fps": latency.get("fps"),
            "latency_ms": latency.get("latency_ms_per_image"),
        }
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                row[key] = value
        rows.append(row)

    frame = pd.DataFrame(rows)
    sort_key = "map" if "map" in frame.columns else frame.columns[-1]
    return frame.sort_values(sort_key, ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------- charts
def _style(ax, theme: Dict[str, Any], ylabel: str = "", title: str = "") -> None:
    ax.set_facecolor(theme["surface"])
    ax.figure.set_facecolor(theme["surface"])
    ax.grid(axis="y", color=theme["grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(theme["grid"])
    ax.tick_params(colors=theme["text_secondary"], length=0, labelsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=theme["text_secondary"], fontsize=9)
    if title:
        ax.set_title(title, color=theme["text"], fontsize=12, loc="left", pad=14, fontweight="600")


def _legend(ax, theme: Dict[str, Any]) -> None:
    legend = ax.legend(
        frameon=False,
        fontsize=9,
        labelcolor=theme["text_secondary"],
        loc="upper left",
        bbox_to_anchor=(0, -0.10),
        ncol=4,
    )
    for text in legend.get_texts():
        text.set_color(theme["text_secondary"])


def plot_metric_bars(
    frame: pd.DataFrame, theme: Dict[str, Any], out_path: Path, split: str
) -> None:
    metrics = [m for m in ["map", "map_50", "map_75", "mar_100"] if m in frame.columns]
    if not metrics:
        return
    models = frame["model"].tolist()
    colors = assign_colors(models, theme)
    x = np.arange(len(metrics))
    width = min(0.8 / max(len(models), 1), 0.26)

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for i, (_, row) in enumerate(frame.iterrows()):
        offset = (i - (len(models) - 1) / 2) * width
        values = [row[m] for m in metrics]
        bars = ax.bar(
            x + offset,
            values,
            width * 0.92,  # 2px-equivalent surface gap between adjacent bars
            label=row["model"],
            color=colors[row["model"]],
            edgecolor=theme["surface"],
            linewidth=1.5,
            zorder=3,
        )
        # Relief rule: aqua sits below 3:1 on the light surface, so every bar is labelled.
        for bar, value in zip(bars, values):
            if value == value:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.012,
                    f"{value:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=theme["text_secondary"],
                )

    ax.set_xticks(x)
    ax.set_xticklabels([METRIC_LABELS.get(m, m) for m in metrics])
    ax.set_ylim(0, min(1.0, float(np.nanmax(frame[metrics].values)) * 1.22 + 0.02))
    _style(ax, theme, "score", f"Detection accuracy on the {split} split")
    _legend(ax, theme)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=theme["surface"])
    plt.close(fig)
    LOGGER.info("Wrote %s", out_path)


def plot_per_class(frame: pd.DataFrame, theme: Dict[str, Any], out_path: Path, split: str) -> None:
    class_cols = [
        c
        for c in frame.columns
        if c.startswith("map_")
        and c not in METRIC_LABELS
        and not c.endswith(("small", "medium", "large", "50", "75"))
    ]
    if not class_cols:
        return
    colors = assign_colors(frame["model"].tolist(), theme)
    x = np.arange(len(class_cols))
    width = min(0.8 / max(len(frame), 1), 0.26)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for i, (_, row) in enumerate(frame.iterrows()):
        offset = (i - (len(frame) - 1) / 2) * width
        values = [row[c] for c in class_cols]
        bars = ax.bar(
            x + offset,
            values,
            width * 0.92,
            label=row["model"],
            color=colors[row["model"]],
            edgecolor=theme["surface"],
            linewidth=1.5,
            zorder=3,
        )
        for bar, value in zip(bars, values):
            if value == value:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.012,
                    f"{value:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=theme["text_secondary"],
                )

    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("map_", "") for c in class_cols])
    ax.set_ylim(0, min(1.0, float(np.nanmax(frame[class_cols].values)) * 1.22 + 0.02))
    _style(ax, theme, "AP@[.50:.95]", f"Per-class average precision ({split} split)")
    _legend(ax, theme)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=theme["surface"])
    plt.close(fig)
    LOGGER.info("Wrote %s", out_path)


def _end_labels(ax, entries: List[tuple], theme: Dict[str, Any], min_gap_frac: float = 0.075) -> None:
    """Direct-label the end of each line, nudging apart labels that would collide.

    Identity is never carried by colour alone, but two lines that finish at nearly
    the same value would otherwise print their labels on top of each other.
    """
    points = [(x, y, label) for x, y, label in entries if y == y]
    if not points:
        return
    low, high = ax.get_ylim()
    span = (high - low) or 1.0
    min_gap = span * min_gap_frac

    points.sort(key=lambda item: item[1])
    placed: List[float] = []
    for _, y, _ in points:
        placed.append(y if not placed else max(y, placed[-1] + min_gap))

    # Recentre so the nudges do not all push upwards.
    drift = ((placed[-1] - points[-1][1]) + (placed[0] - points[0][1])) / 2
    x_left, x_right = ax.get_xlim()
    x_offset = (x_right - x_left) * 0.022

    for (x, y, label), y_text in zip(points, placed):
        y_text -= drift
        ax.annotate(
            label,
            xy=(x + x_offset, y_text),
            fontsize=8,
            color=theme["text_secondary"],
            va="center",
            ha="left",
            annotation_clip=False,
        )
        if abs(y_text - y) > min_gap * 0.2:
            ax.plot(
                [x, x + x_offset * 0.85],
                [y, y_text],
                color=theme["grid"],
                linewidth=0.8,
                zorder=2,
            )


def plot_curves(
    results: List[Dict[str, Any]], theme: Dict[str, Any], out_path: Path, metric: str = "map"
) -> None:
    usable = [r for r in results if r.get("history")]
    if not usable:
        return

    labels = [r.get("model_family", r.get("run_name")) for r in usable]
    colors = assign_colors(labels, theme)

    fig, (ax_map, ax_loss) = plt.subplots(1, 2, figsize=(11.4, 4.6))
    handles = []
    map_entries: List[tuple] = []
    loss_entries: List[tuple] = []
    for res, label in zip(usable, labels):
        color = colors[label]
        history = res["history"]
        epochs = [h["epoch"] for h in history]
        scores = [h.get(metric, float("nan")) for h in history]

        (line,) = ax_map.plot(epochs, scores, color=color, linewidth=2, label=label, zorder=3)
        handles.append(line)
        ax_map.scatter(
            epochs, scores, color=color, s=18, zorder=4, edgecolor=theme["surface"], linewidth=1
        )
        finite = [(e, s) for e, s in zip(epochs, scores) if s == s]
        if finite:
            map_entries.append((*finite[-1], label))

        train_loss = [h.get("train_loss", float("nan")) for h in history]
        val_loss = [h.get("val_loss", float("nan")) for h in history]
        ax_loss.plot(epochs, train_loss, color=color, linewidth=2, zorder=3)
        ax_loss.plot(epochs, val_loss, color=color, linewidth=2, linestyle="--", zorder=3)
        finite = [(e, v) for e, v in zip(epochs, val_loss) if v == v]
        if finite:
            loss_entries.append((*finite[-1], label))

    ax_map.set_xlabel("epoch", color=theme["text_secondary"], fontsize=9)
    ax_loss.set_xlabel("epoch", color=theme["text_secondary"], fontsize=9)
    # Room on the right for the direct labels.
    ax_map.margins(x=0.30)
    ax_loss.margins(x=0.30)
    _style(ax_map, theme, METRIC_LABELS.get(metric, metric), "Validation accuracy per epoch")
    _style(ax_loss, theme, "loss", "Loss (solid = train, dashed = validation)")
    _end_labels(ax_map, map_entries, theme)
    _end_labels(ax_loss, loss_entries, theme)

    legend = fig.legend(
        handles=handles,
        labels=labels,
        frameon=False,
        fontsize=9,
        loc="lower center",
        ncol=min(len(labels), 4),
        bbox_to_anchor=(0.5, -0.01),
    )
    for text in legend.get_texts():
        text.set_color(theme["text_secondary"])

    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out_path, dpi=200, facecolor=theme["surface"])
    plt.close(fig)
    LOGGER.info("Wrote %s", out_path)


def plot_speed_accuracy(frame: pd.DataFrame, theme: Dict[str, Any], out_path: Path) -> None:
    if "fps" not in frame.columns or "map" not in frame.columns:
        return
    colors = assign_colors(frame["model"].tolist(), theme)
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    for _, row in frame.iterrows():
        color = colors[row["model"]]
        size = 60 + 340 * (row["params_M"] / max(frame["params_M"].max(), 1e-6))
        ax.scatter(
            row["fps"],
            row["map"],
            s=size,
            color=color,
            edgecolor=theme["surface"],
            linewidth=2,
            zorder=3,
            label=row["model"],
        )
        ax.annotate(
            f"{row['model']}\n{row['params_M']:.0f}M params",
            (row["fps"], row["map"]),
            textcoords="offset points",
            xytext=(12, -4),
            fontsize=8.5,
            color=theme["text_secondary"],
        )

    ax.set_xlabel("inference speed (images/s)", color=theme["text_secondary"], fontsize=9)
    ax.margins(x=0.30, y=0.22)
    _style(ax, theme, METRIC_LABELS["map"], "Accuracy vs. inference speed (marker area = parameter count)")
    _legend(ax, theme)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, facecolor=theme["surface"])
    plt.close(fig)
    LOGGER.info("Wrote %s", out_path)


# ----------------------------------------------------------------------- entry
def write_tables(frame: pd.DataFrame, out_dir: Path, split: str) -> None:
    csv_path = out_dir / "comparison.csv"
    frame.to_csv(csv_path, index=False, float_format="%.4f")

    display_cols = [
        c
        for c in [
            "model",
            "params_M",
            "map",
            "map_50",
            "map_75",
            "map_small",
            "map_medium",
            "map_large",
            "mar_100",
            "fps",
            "train_min",
            "best_epoch",
        ]
        if c in frame.columns
    ]
    class_cols = [
        c
        for c in frame.columns
        if c.startswith("map_")
        and c not in METRIC_LABELS
        and not c.endswith(("small", "medium", "large", "50", "75"))
    ]
    display_cols = display_cols[:3] + class_cols + display_cols[3:]
    seen: set[str] = set()
    display_cols = [c for c in display_cols if not (c in seen or seen.add(c))]

    markdown = frame[display_cols].to_markdown(index=False, floatfmt=".4f")
    (out_dir / "comparison.md").write_text(
        f"# Model comparison ({split} split)\n\n{markdown}\n", encoding="utf-8"
    )
    LOGGER.info("Wrote %s and %s", csv_path, out_dir / "comparison.md")
    print("\n" + markdown + "\n")


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare finished training runs.")
    parser.add_argument("--runs", default="runs", help="Directory containing run subfolders.")
    parser.add_argument("--out", default="reports", help="Where to write tables and figures.")
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--theme", default="light", choices=["light", "dark", "both"])
    args = parser.parse_args(argv)

    setup_logging()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = collect_runs(Path(args.runs))
    frame = build_table(results, split=args.split)
    write_tables(frame, out_dir, args.split)

    themes = ["light", "dark"] if args.theme == "both" else [args.theme]
    for name in themes:
        theme = THEME[name]
        suffix = "" if name == "light" else "_dark"
        plot_metric_bars(frame, theme, out_dir / f"01_accuracy{suffix}.png", args.split)
        plot_per_class(frame, theme, out_dir / f"02_per_class{suffix}.png", args.split)
        plot_curves(results, theme, out_dir / f"03_training_curves{suffix}.png")
        plot_speed_accuracy(frame, theme, out_dir / f"04_speed_vs_accuracy{suffix}.png")


if __name__ == "__main__":
    main()
