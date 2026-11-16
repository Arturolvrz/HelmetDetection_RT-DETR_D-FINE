"""Paper-grade evaluation of a finished run: numpy only, no GPU, no torch.

What this module adds on top of the per-epoch mAP in ``metrics.py``:

* **Exact COCO matching, reimplemented.** Detections are matched to ground truth
  the way ``pycocotools.COCOeval`` does it (greedy by score, best-IoU unmatched
  box, maxDets=100 per image and class, 101-point interpolated precision), so AP
  here agrees with pycocotools. Having the matches in hand is what makes the rest
  possible.
* **Operating-point metrics.** mAP ranks detections and ignores their absolute
  scores, so a detector can post a healthy mAP while never scoring above 0.3 --
  which, at the usual 0.5 display threshold, means it shows nothing at all.
  Precision / recall / F1 at a concrete threshold are what a deployment sees.
* **Thresholds chosen on validation, never on test.** Per class and per data
  source, the F1-maximising score threshold (or the highest threshold reaching a
  target recall) is picked on the validation split and then *applied* to test.
* **Confidence intervals.** A stratified bootstrap over test images. Frames cut
  from one video are near-duplicates of their neighbours, so for sources whose
  images carry a ``frame`` number the bootstrap resamples contiguous *blocks* of
  frames instead of single images -- otherwise the interval would be far too
  narrow for what is, in effect, a handful of independent situations.
* **Paired comparisons.** Two methods scored on the same resampled test sets,
  which is the right way to ask "is B better than A" on a single test split.
* **Fingerprints.** Predictions are only meaningful against the annotation file
  they were made for. Every file is identified by a SHA-256 of its content, and a
  mismatch is refused rather than silently scored.

Terminology: a *group* is ``"ALL"`` or one value of the ``source_dataset`` image
field written by ``merge_datasets.py``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

LOGGER = logging.getLogger("helmet_det")

IOU_THRESHOLDS = np.round(np.linspace(0.5, 0.95, 10), 2)
RECALL_POINTS = np.linspace(0.0, 1.0, 101)
MAX_DETS = 100
ALL = "ALL"
ANN_NAME = "_annotations.coco.json"


# ================================================================ small helpers
def fingerprint(path: str | Path) -> str:
    """Content hash of a file (first 16 hex chars of SHA-256)."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def split_fingerprints(data_root: str | Path, splits: Sequence[str] = ("train", "valid", "test")) -> Dict[str, str]:
    root = Path(data_root)
    out = {}
    for split in splits:
        path = root / split / ANN_NAME
        if path.is_file():
            out[split] = fingerprint(path)
    return out


def short_source(name: str) -> str:
    """Display name for a data source: 'helmet_dataset_industrial' -> 'industrial'."""
    return name[len("helmet_dataset_"):] if name.startswith("helmet_dataset_") else name


def _load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _iou_matrix(dt: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """IoU between xywh boxes, exactly as pycocotools computes it for bboxes."""
    if len(dt) == 0 or len(gt) == 0:
        return np.zeros((len(dt), len(gt)))
    dx0, dy0 = dt[:, 0:1], dt[:, 1:2]
    dx1, dy1 = dx0 + dt[:, 2:3], dy0 + dt[:, 3:4]
    gx0, gy0 = gt[:, 0], gt[:, 1]
    gx1, gy1 = gx0 + gt[:, 2], gy0 + gt[:, 3]
    iw = np.clip(np.minimum(dx1, gx1) - np.maximum(dx0, gx0), 0, None)
    ih = np.clip(np.minimum(dy1, gy1) - np.maximum(dy0, gy0), 0, None)
    inter = iw * ih
    union = (dt[:, 2:3] * dt[:, 3:4]) + (gt[:, 2] * gt[:, 3]) - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


# ================================================================== matching
@dataclass
class ClassRecords:
    """All detections of one class across one split, sorted by descending score."""

    scores: np.ndarray            # (N,)
    image_index: np.ndarray       # (N,) index into Matched.image_ids
    matched: np.ndarray           # (T, N) bool: TP at each IoU threshold
    n_gt: np.ndarray              # (I,) ground-truth boxes of this class per image
    tp50: np.ndarray = field(default=None)  # convenience alias of matched[0]
    ap_limit: int = 0             # detections past this index never affect AP (see _ap_from_weights)

    def __post_init__(self) -> None:
        hits = np.flatnonzero(self.matched.any(axis=0)) if self.matched.size else np.zeros(0, dtype=int)
        self.ap_limit = int(hits[-1] + 1) if len(hits) else 0


@dataclass
class Matched:
    """COCO-style matches for one (predictions, annotations) pair."""

    image_ids: List[int]
    image_index: Dict[int, int]
    classes: Dict[int, str]                    # coco category id -> name
    records: Dict[int, ClassRecords]           # per coco category id
    image_source: Dict[int, str]
    image_frame: Dict[int, Optional[int]]


def match(annotations: dict, predictions: Sequence[dict], max_dets: int = MAX_DETS) -> Matched:
    """Match predictions to ground truth exactly as COCOeval does (bbox, area 'all')."""
    if any(a.get("iscrowd", 0) for a in annotations["annotations"]):
        raise NotImplementedError("crowd annotations are not supported; use pycocotools directly")

    image_ids = sorted(i["id"] for i in annotations["images"])
    image_index = {iid: k for k, iid in enumerate(image_ids)}
    classes = {c["id"]: c["name"] for c in annotations["categories"]}
    image_source = {i["id"]: i.get("source_dataset", ALL) for i in annotations["images"]}
    image_frame = {i["id"]: i.get("frame") for i in annotations["images"]}

    gts: Dict[Tuple[int, int], List[List[float]]] = defaultdict(list)
    for a in annotations["annotations"]:
        gts[(a["image_id"], a["category_id"])].append(a["bbox"])
    dts: Dict[Tuple[int, int], List[Tuple[float, List[float]]]] = defaultdict(list)
    unknown = 0
    for p in predictions:
        if p["image_id"] not in image_index:
            unknown += 1
            continue
        dts[(p["image_id"], p["category_id"])].append((float(p["score"]), p["bbox"]))
    if unknown:
        raise ValueError(
            f"{unknown} predictions refer to image ids absent from the annotations -- "
            "the predictions were made against a different annotation file."
        )

    n_t = len(IOU_THRESHOLDS)
    records: Dict[int, ClassRecords] = {}
    for cat in classes:
        scores_all, img_all, matched_all = [], [], []
        n_gt = np.zeros(len(image_ids), dtype=np.int64)
        for iid in image_ids:
            g = np.asarray(gts.get((iid, cat), []), dtype=float).reshape(-1, 4)
            n_gt[image_index[iid]] = len(g)
            d = dts.get((iid, cat), [])
            if not d:
                continue
            # COCOeval: stable sort by score, then keep the top maxDets.
            order = np.argsort([-s for s, _ in d], kind="mergesort")[:max_dets]
            d_scores = np.asarray([d[k][0] for k in order])
            d_boxes = np.asarray([d[k][1] for k in order], dtype=float).reshape(-1, 4)
            m = np.zeros((n_t, len(d_boxes)), dtype=bool)
            if len(g):
                ious = _iou_matrix(d_boxes, g)
                candidates = ious >= IOU_THRESHOLDS[0] - 1e-12
                for t_idx, thr in enumerate(IOU_THRESHOLDS):
                    taken = np.zeros(len(g), dtype=bool)
                    limit = min(float(thr), 1 - 1e-10)
                    for di in range(len(d_boxes)):
                        if not candidates[di].any():
                            continue
                        best, best_iou = -1, limit
                        for gi in range(len(g)):
                            if taken[gi]:
                                continue
                            if ious[di, gi] < best_iou:
                                continue
                            best_iou, best = ious[di, gi], gi
                        if best >= 0:
                            taken[best] = True
                            m[t_idx, di] = True
            scores_all.append(d_scores)
            img_all.append(np.full(len(d_scores), image_index[iid]))
            matched_all.append(m)

        if scores_all:
            scores = np.concatenate(scores_all)
            img = np.concatenate(img_all)
            matched = np.concatenate(matched_all, axis=1)
            order = np.argsort(-scores, kind="mergesort")
            scores, img, matched = scores[order], img[order], matched[:, order]
        else:
            scores = np.zeros(0)
            img = np.zeros(0, dtype=np.int64)
            matched = np.zeros((n_t, 0), dtype=bool)
        records[cat] = ClassRecords(scores=scores, image_index=img, matched=matched, n_gt=n_gt, tp50=matched[0])

    return Matched(image_ids, image_index, classes, records, image_source, image_frame)


# ============================================================== AP from matches
def _ap_from_weights(rec: ClassRecords, weights: np.ndarray) -> Tuple[np.ndarray, float]:
    """AP at each IoU threshold, with per-image multiplicity `weights` (bootstrap).

    Equivalent to concatenating each image `weights[i]` times and running COCO's
    accumulate(): repeated detections share a score, so they sit next to each other
    in the sorted list and the interpolated precision is unchanged by collapsing
    them into one weighted step.
    """
    npig = float(np.dot(weights, rec.n_gt))
    if npig == 0:
        return np.full(len(IOU_THRESHOLDS), np.nan), float("nan")
    # Detections ranked after the last true positive (at any IoU) are false
    # positives in every resample and come after every recall step, so they cannot
    # change AP or AR: skipping them is exact, and saves work.
    limit = rec.ap_limit
    w = weights[rec.image_index[:limit]] if limit else np.zeros(0)
    keep = w > 0
    if not keep.any():
        return np.zeros(len(IOU_THRESHOLDS)), 0.0
    w = w[keep].astype(np.float64)
    matched = rec.matched[:, :limit][:, keep]
    tp = np.cumsum(matched * w, axis=1)
    seen = np.cumsum(w)                       # tp + fp, shared by every IoU threshold
    recall = tp / npig
    precision = tp / np.maximum(seen, np.finfo(float).eps)
    # Precision envelope: make it non-increasing from the right.
    precision = np.maximum.accumulate(precision[:, ::-1], axis=1)[:, ::-1]
    ap = np.zeros(len(IOU_THRESHOLDS))
    for t in range(len(IOU_THRESHOLDS)):
        idx = np.searchsorted(recall[t], RECALL_POINTS, side="left")
        valid = idx < recall.shape[1]
        q = np.zeros(len(RECALL_POINTS))
        q[valid] = precision[t, idx[valid]]
        ap[t] = q.mean()
    ar = float(recall[:, -1].mean())
    return ap, ar


def group_weights(m: Matched, group: str) -> np.ndarray:
    """1 for every image in the group, 0 elsewhere."""
    return np.asarray([1.0 if group == ALL or m.image_source[i] == group else 0.0 for i in m.image_ids])


def ap_metrics(m: Matched, weights: np.ndarray) -> Dict[str, float]:
    """AP, AP50, AP75, AR100 and per-class AP for images weighted by `weights`."""
    per_class_ap, per_class_ar, out = [], [], {}
    for cat, name in m.classes.items():
        ap_t, ar = _ap_from_weights(m.records[cat], weights)
        if np.isnan(ap_t).all():
            out[f"AP_{name}"] = float("nan")
            continue
        per_class_ap.append(ap_t)
        per_class_ar.append(ar)
        out[f"AP_{name}"] = float(ap_t.mean())
        out[f"AP50_{name}"] = float(ap_t[0])
    if per_class_ap:
        stack = np.vstack(per_class_ap)
        out["AP"] = float(stack.mean())
        out["AP50"] = float(stack[:, 0].mean())
        out["AP75"] = float(stack[:, 5].mean())
        out["AR100"] = float(np.mean(per_class_ar))
    else:
        out.update(AP=float("nan"), AP50=float("nan"), AP75=float("nan"), AR100=float("nan"))
    return out


# ========================================================== operating points
def _tie_ends(scores: np.ndarray) -> np.ndarray:
    """Indices of the last detection in each run of equal scores (sorted descending)."""
    if len(scores) == 0:
        return np.zeros(0, dtype=np.int64)
    return np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])


def choose_threshold(rec: ClassRecords, weights: np.ndarray, rule: str = "f1") -> Dict[str, float]:
    """Pick a score threshold on (typically validation) data.

    rule="f1"            maximise F1 at IoU 0.5; ties go to the higher threshold.
    rule="recall:0.95"   the highest threshold whose recall reaches 0.95.
    """
    npig = float(np.dot(weights, rec.n_gt))
    w = weights[rec.image_index] if len(rec.scores) else np.zeros(0)
    keep = w > 0
    scores, w, tp50 = rec.scores[keep], w[keep], rec.tp50[keep]
    if npig == 0 or len(scores) == 0:
        return {"threshold": float("nan"), "precision": float("nan"), "recall": float("nan"), "f1": float("nan")}
    tp = np.cumsum(tp50 * w)
    fp = np.cumsum((~tp50) * w)
    ends = _tie_ends(scores)
    tp, fp, thr = tp[ends], fp[ends], scores[ends]
    recall = tp / npig
    precision = tp / np.maximum(tp + fp, np.finfo(float).eps)
    f1 = np.where(precision + recall > 0, 2 * precision * recall / np.maximum(precision + recall, 1e-12), 0)

    if rule == "f1":
        k = int(np.argmax(f1))                       # first max = highest threshold
    elif rule.startswith("recall:"):
        target = float(rule.split(":", 1)[1])
        reached = np.flatnonzero(recall >= target)
        k = int(reached[0]) if len(reached) else len(recall) - 1
    else:
        raise ValueError(f"unknown threshold rule {rule!r} (use 'f1' or 'recall:<target>')")

    # A small P/R curve for plotting or for picking a different point by hand.
    picks = np.unique(np.linspace(0, len(thr) - 1, min(60, len(thr))).astype(int))
    return {
        "threshold": float(thr[k]),
        "precision": float(precision[k]),
        "recall": float(recall[k]),
        "f1": float(f1[k]),
        "curve": {
            "threshold": [round(float(v), 5) for v in thr[picks]],
            "precision": [round(float(v), 4) for v in precision[picks]],
            "recall": [round(float(v), 4) for v in recall[picks]],
        },
    }


def per_image_counts(rec: ClassRecords, threshold: float, n_images: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """TP / FP / FN per image at IoU 0.5 for detections scoring >= threshold.

    Greedy matching runs in score order, so the matches of detections above a
    threshold never depend on detections below it; thresholding after matching is
    therefore identical to matching only the kept detections.
    """
    tp = np.zeros(n_images)
    fp = np.zeros(n_images)
    if len(rec.scores) and threshold == threshold:
        above = rec.scores >= threshold
        np.add.at(tp, rec.image_index[above & rec.tp50], 1)
        np.add.at(fp, rec.image_index[above & ~rec.tp50], 1)
    fn = rec.n_gt - tp
    return tp, fp, fn


def operating_metrics(counts: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]], weights: np.ndarray) -> Dict[str, Dict[str, float]]:
    out = {}
    for name, (tp, fp, fn) in counts.items():
        TP, FP, FN = float(weights @ tp), float(weights @ fp), float(weights @ fn)
        precision = TP / (TP + FP) if TP + FP else float("nan")
        recall = TP / (TP + FN) if TP + FN else float("nan")
        f1 = (2 * precision * recall / (precision + recall)
              if precision == precision and recall == recall and precision + recall > 0 else float("nan"))
        out[name] = {"precision": precision, "recall": recall, "f1": f1, "tp": TP, "fp": FP, "fn": FN}
    return out


# ================================================================= bootstrap
def resampling_units(m: Matched, block_len: int) -> Dict[str, List[List[int]]]:
    """Per source: the units the bootstrap draws.

    Video sources (images carry a ``frame`` number) are cut into blocks of
    `block_len` consecutive frames; photo sources resample single images.
    """
    by_source: Dict[str, List[int]] = defaultdict(list)
    for iid in m.image_ids:
        by_source[m.image_source[iid]].append(m.image_index[iid])
    units = {}
    for source, idx in by_source.items():
        frames = [m.image_frame[m.image_ids[i]] for i in idx]
        if block_len > 1 and all(f is not None for f in frames):
            order = [i for _, i in sorted(zip(frames, idx))]
            units[source] = [order[k:k + block_len] for k in range(0, len(order), block_len)]
        else:
            units[source] = [[i] for i in idx]
    return units


def draw_resamples(units: Dict[str, List[List[int]]], n_images: int, n_boot: int, seed: int) -> List[np.ndarray]:
    """Stratified bootstrap: each source is resampled separately, sizes preserved."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        w = np.zeros(n_images)
        for source_units in units.values():
            picks = rng.integers(0, len(source_units), size=len(source_units))
            for p in picks:
                w[source_units[p]] += 1
        draws.append(w)
    return draws


def percentile_ci(samples: Iterable[float], level: float = 0.95) -> List[float]:
    arr = np.asarray([s for s in samples if s == s], dtype=float)
    if len(arr) == 0:
        return [float("nan"), float("nan")]
    lo, hi = np.percentile(arr, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return [float(lo), float(hi)]


# ============================================================== one full run
@dataclass
class RunScores:
    """Everything needed to score one run on test, repeatedly (bootstrap)."""

    matched: Matched
    thresholds: Dict[str, Dict[str, float]]              # group -> class name -> threshold
    counts: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]]]  # group -> class -> tp/fp/fn

    def metrics(self, weights: np.ndarray, groups: Sequence[str]) -> Dict[str, Dict[str, Any]]:
        out = {}
        for g in groups:
            gw = weights * group_weights(self.matched, g)
            res = ap_metrics(self.matched, gw)
            res["operating"] = operating_metrics(self.counts[g], gw)
            out[g] = res
        return out


def build_run_scores(matched_test: Matched, thresholds: Dict[str, Dict[str, float]]) -> RunScores:
    n = len(matched_test.image_ids)
    counts: Dict[str, Dict[str, Tuple]] = {}
    for g, per_class in thresholds.items():
        counts[g] = {}
        for cat, name in matched_test.classes.items():
            counts[g][name] = per_image_counts(matched_test.records[cat], per_class.get(name, float("nan")), n)
    return RunScores(matched_test, thresholds, counts)


def groups_of(m: Matched) -> List[str]:
    return [ALL] + sorted({m.image_source[i] for i in m.image_ids} - {ALL})


def flatten(metrics: Dict[str, Any], prefix: str = "") -> Dict[str, float]:
    flat = {}
    for k, v in metrics.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            flat.update(flatten(v, key + "."))
        elif isinstance(v, (int, float)):
            flat[key] = float(v)
    return flat


def unflatten_ci(point: Dict[str, Any], samples: List[Dict[str, float]], level: float) -> Dict[str, Any]:
    """Attach {value, ci} to every numeric leaf of `point` using bootstrap samples."""
    def walk(node: Dict[str, Any], path: str) -> Dict[str, Any]:
        out = {}
        for k, v in node.items():
            key = f"{path}{k}"
            if isinstance(v, dict):
                out[k] = walk(v, key + ".")
            elif k in ("tp", "fp", "fn", "threshold"):
                out[k] = v                                   # counts and fixed settings: no interval
            elif isinstance(v, (int, float)):
                out[k] = {"value": v, "ci": percentile_ci((s.get(key, float("nan")) for s in samples), level)}
            else:
                out[k] = v
        return out
    return walk(point, "")


def evaluate_predictions(
    valid_ann: dict,
    valid_preds: Sequence[dict],
    test_ann: dict,
    test_preds: Sequence[dict],
    rule: str = "f1",
    n_boot: int = 1000,
    block_len: int = 10,
    seed: int = 0,
    level: float = 0.95,
) -> Tuple[Dict[str, Any], RunScores]:
    """Choose thresholds on validation, score test with bootstrap intervals."""
    mv = match(valid_ann, valid_preds)
    mt = match(test_ann, test_preds)

    # ------------------------------------------------ thresholds on validation
    thresholds: Dict[str, Dict[str, float]] = {}
    threshold_detail: Dict[str, Dict[str, Any]] = {}
    valid_point: Dict[str, Any] = {}
    for g in groups_of(mv):
        w = group_weights(mv, g)
        valid_point[g] = ap_metrics(mv, w)
        thresholds[g], threshold_detail[g] = {}, {}
        for cat, name in mv.classes.items():
            choice = choose_threshold(mv.records[cat], w, rule)
            thresholds[g][name] = choice["threshold"]
            threshold_detail[g][name] = choice
    # A test group with no validation counterpart falls back to the pooled threshold.
    for g in groups_of(mt):
        thresholds.setdefault(g, dict(thresholds[ALL]))

    # ------------------------------------------------------- score the test set
    scores = build_run_scores(mt, thresholds)
    test_groups = groups_of(mt)
    point = scores.metrics(np.ones(len(mt.image_ids)), test_groups)
    for g in test_groups:
        for name, thr in thresholds[g].items():
            point[g]["operating"][name]["threshold"] = thr

    units = resampling_units(mt, block_len)
    draws = draw_resamples(units, len(mt.image_ids), n_boot, seed) if n_boot > 0 else []
    samples = [flatten(scores.metrics(w, test_groups)) for w in draws]
    test = unflatten_ci(point, samples, level)   # always {value, ci}; ci is NaN without resamples

    counts = {
        split: {g: {"images": int(group_weights(m, g).sum()),
                    "boxes": int(sum(int(group_weights(m, g) @ m.records[c].n_gt) for c in m.classes))}
                for g in groups_of(m)}
        for split, m in (("valid", mv), ("test", mt))
    }
    report = {
        "protocol": {
            "thresholds_chosen_on": "valid",
            "threshold_rule": rule,
            "operating_point_iou": 0.5,
            "max_dets": MAX_DETS,
            "ap_definition": "COCO: mean over IoU 0.50:0.95 and 101 recall points, maxDets=100",
            "bootstrap": {
                "resamples": n_boot, "level": level, "seed": seed, "stratified_by": "source",
                "unit": {s: ("block of %d consecutive frames" % block_len if len(u[0]) > 1 or
                             (block_len > 1 and mt.image_frame[mt.image_ids[u[0][0]]] is not None)
                             else "image") for s, u in units.items()},
                "units_per_source": {s: len(u) for s, u in units.items()},
            },
        },
        "counts": counts,
        "thresholds": threshold_detail,
        "valid": valid_point,
        "test": test,
    }
    return report, scores


# ================================================================ run folders
@dataclass
class RunFiles:
    run_dir: Path
    results: Dict[str, Any]
    manifest: Dict[str, Any]


def read_run(run_dir: str | Path) -> RunFiles:
    run_dir = Path(run_dir)
    results = _load_json(run_dir / "results.json") if (run_dir / "results.json").is_file() else {}
    manifest = (_load_json(run_dir / "predictions_manifest.json")
                if (run_dir / "predictions_manifest.json").is_file() else {})
    return RunFiles(run_dir, results, manifest)


def label_to_category(results: Dict[str, Any]) -> Dict[int, int]:
    """Model label id -> COCO category id, from the mapping train.py recorded."""
    mapping = (results.get("categories") or {}).get("coco_id_to_label") or {}
    return {int(label): int(coco) for coco, label in mapping.items()}


def load_predictions(run: RunFiles, split: str) -> List[dict]:
    preds = _load_json(run.run_dir / f"{split}_predictions_coco.json")
    to_cat = label_to_category(run.results)
    if to_cat and any(k != v for k, v in to_cat.items()):
        preds = [{**p, "category_id": to_cat.get(int(p["category_id"]), p["category_id"])} for p in preds]
    return preds


def stale_predictions(run: RunFiles, data_root: Path) -> Dict[str, str]:
    """Splits whose predictions are missing or were made for other annotations.

    Returns {split: reason}. Predictions without a recorded fingerprint (runs from
    before this check) are not reported here; they only produce a warning.
    """
    current = split_fingerprints(data_root)
    stale = {}
    for split in ("valid", "test"):
        if not (run.run_dir / f"{split}_predictions_coco.json").is_file():
            stale[split] = "missing"
            continue
        recorded = (run.manifest.get(split) or {}).get("annotations_fingerprint")
        if recorded is not None and recorded != current.get(split):
            stale[split] = f"made for annotations {recorded}, current file is {current.get(split)}"
    return stale


def check_predictions(run: RunFiles, data_root: Path) -> List[str]:
    stale = stale_predictions(run, data_root)
    if stale:
        detail = "; ".join(f"{s}: {r}" for s, r in stale.items())
        raise ValueError(f"predictions cannot be scored against {data_root} ({detail}). "
                         "Re-generate them with: python scripts/evaluate_run.py --regenerate <run>")
    return [f"{split}: predictions carry no fingerprint (run predates this check)"
            for split in ("valid", "test")
            if (run.manifest.get(split) or {}).get("annotations_fingerprint") is None]


def check_training_data(run: RunFiles, data_root: Path, allow_train_mismatch: bool = False) -> List[str]:
    """Refuse to score a model on a test split its training data may overlap.

    Returns warnings; raises on a mismatch.
    """
    current = split_fingerprints(data_root)
    warnings: List[str] = []
    trained_on = ((run.results.get("data") or {}).get("fingerprints") or {}).get("train")
    if trained_on is not None:
        if trained_on != current.get("train") and not allow_train_mismatch:
            raise ValueError(
                "this model was trained on a different train split than the one in "
                f"{data_root} ({trained_on} != {current.get('train')}). Its current test set may "
                "contain frames it trained on, which is exactly the leak the temporal split "
                "removed. Refusing; pass --allow-train-mismatch only for a deliberate "
                "cross-dataset evaluation."
            )
    else:
        # Weak check for runs older than the fingerprints: dataset statistics.
        stats = ((run.results.get("dataset") or {}).get("train") or {})
        try:
            ann = _load_json(Path(data_root) / "train" / ANN_NAME)
            n_img, n_box = len(ann["images"]), len(ann["annotations"])
        except OSError:
            n_img = n_box = None
        if stats and (stats.get("num_images"), stats.get("num_boxes")) != (n_img, n_box):
            if not allow_train_mismatch:
                raise ValueError(
                    f"this run trained on {stats.get('num_images')} images / {stats.get('num_boxes')} "
                    f"boxes, the current train split has {n_img} / {n_box}. It was trained on a "
                    "different split, so its test numbers on this dataset are not valid."
                )
        warnings.append("model's training data verified by image/box counts only (no fingerprint)")
    return warnings


def check_run_data(run: RunFiles, data_root: Path, allow_train_mismatch: bool = False) -> List[str]:
    return check_training_data(run, data_root, allow_train_mismatch) + check_predictions(run, data_root)


def restrict(annotations: dict, image_ids: Optional[Sequence[int]]) -> dict:
    """Keep only the images that were actually scored (see predictions_manifest)."""
    if not image_ids:
        return annotations
    keep = set(int(i) for i in image_ids)
    return {
        **annotations,
        "images": [i for i in annotations["images"] if i["id"] in keep],
        "annotations": [a for a in annotations["annotations"] if a["image_id"] in keep],
    }


def evaluate_run_dir(
    run_dir: str | Path,
    data_root: str | Path | None = None,
    rule: str = "f1",
    n_boot: int = 1000,
    block_len: int = 10,
    seed: int = 0,
    allow_train_mismatch: bool = False,
    write: bool = True,
) -> Dict[str, Any]:
    """Evaluate one run folder and write evaluation.json / evaluation.md / thresholds.json."""
    run = read_run(run_dir)
    if data_root is None:
        cfg_root = ((run.results.get("config") or {}).get("data") or {}).get("root", "helmet_dataset")
        data_root = Path(cfg_root)
    data_root = Path(data_root)

    warnings = check_run_data(run, data_root, allow_train_mismatch)
    for w in warnings:
        LOGGER.warning("evaluation: %s", w)

    valid_ann = restrict(_load_json(data_root / "valid" / ANN_NAME), (run.manifest.get("valid") or {}).get("image_ids"))
    test_ann = restrict(_load_json(data_root / "test" / ANN_NAME), (run.manifest.get("test") or {}).get("image_ids"))
    report, _ = evaluate_predictions(
        valid_ann, load_predictions(run, "valid"),
        test_ann, load_predictions(run, "test"),
        rule=rule, n_boot=n_boot, block_len=block_len, seed=seed,
    )
    report = {
        "run": run.run_dir.name,
        "model_name": run.results.get("model_name"),
        "best_epoch": run.results.get("best_epoch"),
        "train_minutes": run.results.get("train_minutes"),
        "seed": (run.results.get("config") or {}).get("seed"),
        "data": {"root": str(data_root), "fingerprints": split_fingerprints(data_root)},
        "warnings": warnings,
        **report,
    }
    if write:
        with open(run.run_dir / "evaluation.json", "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        (run.run_dir / "evaluation.md").write_text(render_markdown(report), encoding="utf-8")
        best_dir = run.run_dir / "best_model"
        if best_dir.is_dir():
            thresholds = {
                "rule": rule,
                "chosen_on": "valid",
                "default_group": ALL,
                "groups": {g: {n: d["threshold"] for n, d in per.items()}
                           for g, per in report["thresholds"].items()},
                "note": "Per-class score thresholds. predict.py uses the group of each image's "
                        "source_dataset when it has one, else default_group.",
            }
            with open(best_dir / "thresholds.json", "w", encoding="utf-8") as fh:
                json.dump(thresholds, fh, indent=2)
    return report


# ================================================================== reporting
def _fmt(cell: Any, digits: int = 3) -> str:
    if isinstance(cell, dict) and "value" in cell:
        v, (lo, hi) = cell["value"], cell["ci"]
        if v != v:
            return "–"
        if lo != lo:
            return f"{v:.{digits}f}"
        return f"{v:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"
    if isinstance(cell, (int, float)):
        return "–" if cell != cell else f"{cell:.{digits}f}"
    return str(cell)


def render_markdown(report: Dict[str, Any]) -> str:
    test, classes = report["test"], None
    lines = [f"# Evaluation — {report['run']}", ""]
    boot = report["protocol"]["bootstrap"]
    lines += [
        f"Thresholds chosen on **validation** ({report['protocol']['threshold_rule']}), applied to **test**. "
        f"Brackets: {int(boot['level'] * 100)}% bootstrap interval, {boot['resamples']} resamples, "
        f"stratified by source; units: " + ", ".join(f"{short_source(s)} = {u}" for s, u in boot["unit"].items())
        + ".", "",
    ]
    for w in report.get("warnings", []):
        lines.append(f"> ⚠ {w}")
    if report.get("warnings"):
        lines.append("")

    lines += ["## Detection quality (threshold-free)", "",
              "| group | images | boxes | AP | AP50 | AP75 |", "|---|---|---|---|---|---|"]
    for g, res in test.items():
        c = report["counts"]["test"][g]
        lines.append(f"| {short_source(g)} | {c['images']} | {c['boxes']} | {_fmt(res['AP'])} | "
                     f"{_fmt(res['AP50'])} | {_fmt(res['AP75'])} |")
        classes = [k for k in res["operating"]]

    lines += ["", "## At the operating threshold (IoU ≥ 0.5)", "",
              "| group | class | threshold | recall | precision | F1 | TP | FP | FN |",
              "|---|---|---|---|---|---|---|---|---|"]
    for g, res in test.items():
        for name in classes or []:
            op = res["operating"][name]
            lines.append(
                f"| {short_source(g)} | {name} | {op['threshold']:.3f} | {_fmt(op['recall'])} | "
                f"{_fmt(op['precision'])} | {_fmt(op['f1'])} | {op['tp']:.0f} | {op['fp']:.0f} | {op['fn']:.0f} |"
            )
    lines += ["", "Validation-chosen thresholds per group and class are also written to "
              "`best_model/thresholds.json`, which `predict.py` reads.", ""]
    return "\n".join(lines)
