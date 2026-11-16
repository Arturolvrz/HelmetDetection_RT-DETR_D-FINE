#!/usr/bin/env python3
"""Merge the Roboflow COCO helmet datasets into a single `helmet_dataset/`.

Both sources are Roboflow object-detection exports that share a label set:
a placeholder root category with zero boxes (named differently in each export)
plus `head` and `helmet`. This script keeps only `head` and `helmet`, remaps
them to contiguous ids 0 and 1, renumbers image/annotation ids so the two
exports do not collide, and copies the images into the merged tree.

    helmet_dataset/
      train/  valid/  test/
        _annotations.coco.json
        <images...>
      split_manifest.json       (only with --temporal-split)

Usage
-----
    python merge_datasets.py                                # keep Roboflow's splits
    python merge_datasets.py --temporal-split --clean       # re-split video by time
    python merge_datasets.py --temporal-split --dry-run     # preview, write nothing

WHY --temporal-split EXISTS
Roboflow splits at random. For independent photos that is fine. For frames cut
from one video it is not: frame 438 lands in test while frames 437 and 439 land
in train, and for a fixed camera those are near-identical pictures. The model
then "recognises" the test set instead of generalising to it. On this project's
first industrial export, 80 of 81 test frames had a training frame as a direct
neighbour, and the resulting AP (0.79, AP75 0.98) measured memory, not skill.

--temporal-split pools every frame of a video source across Roboflow's three
splits, sorts them by frame number, and cuts contiguous blocks:

    earliest ~70%  -> train      next ~20% -> valid      latest ~10% -> test

and drops `--gap` frames at each boundary so the last training frame is never
right next to the first validation frame. Sources whose images are not named
`frame_NNNNNN` (the Chinese photo set) keep Roboflow's split untouched.

Frames are assigned by frame NUMBER, so duplicates of one frame (e.g. Roboflow
augmentation copies) always travel together and can never straddle a split.

Re-running is safe: images already present with the right size are skipped and
the annotation files are rebuilt deterministically. Use --clean when the split
changes, otherwise images from the old assignment stay behind in the folders
(harmless to training, which reads the JSON, but confusing to look at).
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Categories kept in the merged dataset, in order. The index is the new id.
KEPT_CATEGORIES = ["head", "helmet"]

DEFAULT_SOURCES = ["helmet_dataset_chinese", "helmet_dataset_industrial"]
DEFAULT_SPLITS = ["train", "valid", "test"]
ANN_NAME = "_annotations.coco.json"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
FRAME_RE = re.compile(r"^frame_(\d+)", re.IGNORECASE)


def find_root() -> Path:
    """Project root = the nearest ancestor of this script that holds the datasets."""
    here = Path(__file__).resolve().parent
    for candidate in (here, *here.parents):
        if all((candidate / s).is_dir() for s in DEFAULT_SOURCES):
            return candidate
    return here.parent if here.name == "scripts" else here


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=find_root(),
                   help="Project root holding the source dataset folders (auto-detected by default).")
    p.add_argument("--sources", nargs="+", default=DEFAULT_SOURCES,
                   help="Source dataset folder names, in merge order.")
    p.add_argument("--out", default="helmet_dataset", help="Output dataset folder name.")
    p.add_argument("--splits", nargs="+", default=DEFAULT_SPLITS,
                   help="Splits to merge. With --temporal-split, earlier frames go to earlier splits.")
    p.add_argument("--mode", choices=["copy", "hardlink", "symlink"], default="copy",
                   help="How images land in the merged tree (default: copy).")
    p.add_argument("--dry-run", action="store_true", help="Report what would happen; write nothing.")
    p.add_argument("--force", action="store_true", help="Re-place images even if they already exist.")
    p.add_argument("--clean", action="store_true",
                   help="Delete the output folder first. Use it whenever the split changes.")

    t = p.add_argument_group("temporal split (video sources)")
    t.add_argument("--temporal-split", nargs="*", metavar="SOURCE", default=None,
                   help="Re-split video frames by time. Bare flag: every source whose images are "
                        "all named frame_NNNNNN. Or name the sources explicitly.")
    t.add_argument("--split-ratios", nargs="+", type=float, default=[0.70, 0.20, 0.10],
                   help="Fraction of frames per split, in --splits order (default: 0.70 0.20 0.10).")
    t.add_argument("--gap", type=int, default=10,
                   help="Frames dropped at each split boundary (default: 10).")
    return p.parse_args()


# ================================================================== loading
def load_split(ds_dir: Path, split: str) -> dict:
    ann = ds_dir / split / ANN_NAME
    if not ann.is_file():
        raise SystemExit(f"ERROR: missing annotation file {ann}")
    with ann.open(encoding="utf-8") as fh:
        return json.load(fh)


def frame_number(img: dict) -> Optional[int]:
    """Frame index from Roboflow's original name if kept, else from the file name."""
    for candidate in ((img.get("extra") or {}).get("name"), img.get("file_name")):
        if candidate:
            match = FRAME_RE.match(Path(str(candidate)).name)
            if match:
                return int(match.group(1))
    return None


def load_source(root: Path, source: str, splits: List[str]) -> Dict[str, dict]:
    """Load every split of one source; tag each image with the folder it lives in."""
    loaded = {}
    for split in splits:
        data = load_split(root / source, split)
        for img in data["images"]:
            img["_src_dir"] = root / source / split
            img["_orig_split"] = split
        loaded[split] = data
    return loaded


def looks_like_video(loaded: Dict[str, dict]) -> bool:
    images = [i for d in loaded.values() for i in d["images"]]
    return bool(images) and all(frame_number(i) is not None for i in images)


# ============================================================ temporal split
def nearest_distance(frames: List[int], reference_sorted: List[int]) -> Optional[int]:
    """Smallest |f - r| between any frame in `frames` and any in `reference_sorted`."""
    if not frames or not reference_sorted:
        return None
    best = None
    for f in frames:
        k = bisect.bisect_left(reference_sorted, f)
        for j in (k - 1, k):
            if 0 <= j < len(reference_sorted):
                d = abs(reference_sorted[j] - f)
                best = d if best is None else min(best, d)
    return best


def temporal_resplit(source: str, loaded: Dict[str, dict], splits: List[str],
                     ratios: List[float], gap: int) -> Tuple[Dict[str, dict], dict]:
    """Pool a video source's frames and cut them into contiguous time blocks."""
    # Categories must agree across Roboflow's splits before they can be pooled.
    names = {s: [c["name"] for c in d["categories"]] for s, d in loaded.items()}
    first = next(iter(names.values()))
    if any(n != first for n in names.values()):
        raise SystemExit(f"ERROR: {source} has different categories in different splits: {names}")
    categories = next(iter(loaded.values()))["categories"]

    images, anns_by_key = [], defaultdict(list)
    for split, data in loaded.items():
        for img in data["images"]:
            fn = frame_number(img)
            if fn is None:
                raise SystemExit(
                    f"ERROR: {source}/{split}/{img['file_name']} has no frame number. "
                    "--temporal-split only applies to sources named frame_NNNNNN."
                )
            img["_frame"] = fn
            images.append(img)
        for ann in data["annotations"]:
            anns_by_key[(split, ann["image_id"])].append(ann)

    # Assign by unique frame NUMBER so copies of a frame can never straddle splits.
    unique = sorted({i["_frame"] for i in images})
    duplicated = sum(1 for c in Counter(i["_frame"] for i in images).values() if c > 1)
    n = len(unique)

    cuts, acc = [], 0.0
    for r in ratios[:-1]:
        acc += r
        cuts.append(round(n * acc))
    bounds = [0, *cuts, n]
    blocks: Dict[str, List[int]] = {}
    for k, split in enumerate(splits):
        start = bounds[k] + (gap if k > 0 else 0)
        blocks[split] = unique[start:bounds[k + 1]]
        if not blocks[split]:
            raise SystemExit(
                f"ERROR: {source}: split {split!r} came out empty ({n} frames, gap {gap}). "
                "Lower --gap or adjust --split-ratios."
            )
    assigned = {f: s for s, fs in blocks.items() for f in fs}
    dropped = n - len(assigned)

    virtual: Dict[str, dict] = {s: {"categories": categories, "images": [], "annotations": []}
                                for s in splits}
    next_img = {s: 0 for s in splits}
    next_ann = {s: 0 for s in splits}
    for img in sorted(images, key=lambda i: (i["_frame"], i["file_name"])):
        split = assigned.get(img["_frame"])
        if split is None:
            continue                      # a boundary frame, dropped on purpose
        new_id = next_img[split]
        next_img[split] += 1
        for ann in anns_by_key[(img["_orig_split"], img["id"])]:
            virtual[split]["annotations"].append({**ann, "id": next_ann[split], "image_id": new_id})
            next_ann[split] += 1
        virtual[split]["images"].append({**img, "id": new_id})

    # Leak check, before and after: how close do evaluation frames sit to training?
    train_split = splits[0]
    before_train = sorted(i["_frame"] for i in images if i["_orig_split"] == train_split)
    after_train = sorted(blocks[train_split])
    distance = {}
    for split in splits[1:]:
        before = [i["_frame"] for i in images if i["_orig_split"] == split]
        distance[split] = (nearest_distance(before, before_train),
                           nearest_distance(blocks[split], after_train))

    report = {
        "source": source,
        "frames_unique": n,
        "images_total": len(images),
        "duplicated_frames": duplicated,
        "dropped_boundary_frames": dropped,
        "gap": gap,
        "ratios": ratios,
        "blocks": {s: {"frames": len(fs), "first": fs[0], "last": fs[-1]} for s, fs in blocks.items()},
        "nearest_train_frame": {s: {"before": b, "after": a} for s, (b, a) in distance.items()},
        "assignment": {str(f): s for f, s in sorted(assigned.items())},
    }
    return virtual, report


# ================================================================== merging
def place(src: Path, dst: Path, mode: str, force: bool) -> str:
    """Put one image at dst. Returns 'placed' or 'skipped'."""
    if dst.exists() and not force:
        try:
            if dst.stat().st_size == src.stat().st_size:
                return "skipped"
        except OSError:
            pass
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "hardlink":
        os.link(src, dst)
    else:
        os.symlink(os.path.relpath(src, dst.parent), dst)
    return "placed"


def merge_split(split: str, per_source: List[Tuple[str, dict]], out_dir: Path,
                split_method: Dict[str, str], args) -> dict:
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    images: list[dict] = []
    annotations: list[dict] = []
    seen_names: dict[str, str] = {}      # file_name -> source that contributed it
    stats: dict[str, dict] = {}
    warnings: list[str] = []
    placed = skipped = missing = 0

    next_image_id = 0
    # Annotation ids start at 1, the COCO convention. pycocotools records a match
    # by storing the matched annotation's id and later reads that id as a boolean,
    # so a box with id 0 is always scored as missed -- a silent error in anyone's
    # COCOeval of this dataset (0.0015 AP on this project's test split).
    next_ann_id = 1

    for source, data in per_source:
        # Map this export's category ids onto the merged ids, by NAME.
        id_by_name = {c["name"].strip().lower(): c["id"] for c in data["categories"]}
        old_to_new = {}
        for new_id, name in enumerate(KEPT_CATEGORIES):
            if name not in id_by_name:
                raise SystemExit(
                    f"ERROR: {source}/{split} has no category named {name!r}; "
                    f"found {[c['name'] for c in data['categories']]}"
                )
            old_to_new[id_by_name[name]] = new_id

        image_id_map = {}
        for img in data["images"]:
            name = img["file_name"]
            if name in seen_names:
                raise SystemExit(
                    f"ERROR: filename collision in {split}: {name!r} appears in both "
                    f"{seen_names[name]} and {source}. Rename before merging."
                )
            seen_names[name] = source

            new_id = next_image_id
            next_image_id += 1
            image_id_map[img["id"]] = new_id

            record = {
                "id": new_id,
                "license": img.get("license", 1),
                "file_name": name,
                "height": img["height"],
                "width": img["width"],
                "date_captured": img.get("date_captured", ""),
                "source_dataset": source,
            }
            if "_frame" in img:              # provenance for temporally split sources
                record["frame"] = img["_frame"]
                record["roboflow_split"] = img["_orig_split"]
            images.append(record)

            src_path = img["_src_dir"] / name
            if not src_path.is_file():
                missing += 1
                if len(warnings) < 10:
                    warnings.append(f"missing image file: {src_path}")
                continue
            if args.dry_run:
                placed += 1
                continue
            if place(src_path, out_dir / name, args.mode, args.force) == "placed":
                placed += 1
            else:
                skipped += 1

        kept_anns = 0
        dropped_anns = 0
        for ann in data["annotations"]:
            new_cat = old_to_new.get(ann["category_id"])
            if new_cat is None:          # the unused placeholder root category
                dropped_anns += 1
                continue
            img_id = image_id_map.get(ann["image_id"])
            if img_id is None:
                dropped_anns += 1
                continue

            x, y, w, h = (float(v) for v in ann["bbox"])
            if w <= 0 or h <= 0:
                dropped_anns += 1
                if len(warnings) < 10:
                    warnings.append(f"{source}/{split}: dropped degenerate box {ann['bbox']}")
                continue

            annotations.append({
                "id": next_ann_id,
                "image_id": img_id,
                "category_id": new_cat,
                "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                "area": round(ann.get("area", w * h), 3),
                "segmentation": ann.get("segmentation", []),
                "iscrowd": ann.get("iscrowd", 0),
            })
            next_ann_id += 1
            kept_anns += 1

        stats[source] = {
            "images": len(data["images"]),
            "annotations_kept": kept_anns,
            "annotations_dropped": dropped_anns,
        }

    methods = ", ".join(f"{s}: {m}" for s, m in split_method.items())
    merged = {
        "info": {
            "year": "2026",
            "version": "1",
            "description": f"Merged helmet dataset ({' + '.join(stats)}), split={split} ({methods})",
            "contributor": "Northeastern University - China; Esalab (Cascos Nave Industrial)",
            "url": "",
            "date_created": "",
        },
        "licenses": [
            {"id": 1, "url": "https://creativecommons.org/publicdomain/zero/1.0/", "name": "Public Domain"},
            {"id": 2, "url": "https://creativecommons.org/licenses/by/4.0/", "name": "CC BY 4.0"},
        ],
        "categories": [
            {"id": i, "name": n, "supercategory": "none"} for i, n in enumerate(KEPT_CATEGORIES)
        ],
        "images": images,
        "annotations": annotations,
    }

    stale = 0
    if out_dir.is_dir():
        wanted = {i["file_name"] for i in images}
        stale = sum(1 for f in out_dir.iterdir()
                    if f.suffix.lower() in IMAGE_SUFFIXES and f.name not in wanted)

    if not args.dry_run:
        with (out_dir / ANN_NAME).open("w", encoding="utf-8") as fh:
            json.dump(merged, fh, indent=1)

    return {
        "split": split, "images": len(images), "annotations": len(annotations),
        "placed": placed, "skipped": skipped, "missing": missing, "stale": stale,
        "per_source": stats, "warnings": warnings, "merged": merged,
    }


def validate(result: dict) -> list[str]:
    """Sanity checks that would otherwise only surface as a training-time crash."""
    problems = []
    m = result["merged"]
    dims = {i["id"]: (i["width"], i["height"]) for i in m["images"]}
    valid_cats = {c["id"] for c in m["categories"]}
    oob = 0
    for a in m["annotations"]:
        if a["category_id"] not in valid_cats:
            problems.append(f"{result['split']}: annotation {a['id']} has unknown category {a['category_id']}")
        w, h = dims[a["image_id"]]
        x0, y0, bw, bh = a["bbox"]
        if x0 < -1 or y0 < -1 or x0 + bw > w + 1 or y0 + bh > h + 1:
            oob += 1
    if oob:
        problems.append(f"{result['split']}: {oob} boxes fall outside their image bounds")
    if len({i["id"] for i in m["images"]}) != len(m["images"]):
        problems.append(f"{result['split']}: duplicate image ids")
    if len({a["id"] for a in m["annotations"]}) != len(m["annotations"]):
        problems.append(f"{result['split']}: duplicate annotation ids")
    if result["missing"]:
        problems.append(f"{result['split']}: {result['missing']} images listed in the annotations were not found on disk")
    return problems


# ===================================================================== main
def main() -> int:
    args = parse_args()
    root: Path = args.root
    out_root = root / args.out

    for source in args.sources:
        if not (root / source).is_dir():
            raise SystemExit(f"ERROR: source dataset not found: {root / source}")

    if args.temporal_split is not None:
        if len(args.split_ratios) != len(args.splits):
            raise SystemExit(f"ERROR: --split-ratios needs {len(args.splits)} values, one per split.")
        if abs(sum(args.split_ratios) - 1.0) > 1e-6 or min(args.split_ratios) <= 0:
            raise SystemExit(f"ERROR: --split-ratios must be positive and sum to 1, got {args.split_ratios}")
        if args.gap < 0:
            raise SystemExit("ERROR: --gap cannot be negative.")

    print(f"root   : {root}")
    print(f"sources: {', '.join(args.sources)}")
    print(f"output : {out_root}  (mode={args.mode}{', DRY RUN' if args.dry_run else ''})")
    print(f"classes: {', '.join(f'{i}={n}' for i, n in enumerate(KEPT_CATEGORIES))}")

    # ---------------------------------------------------- decide split per source
    loaded = {s: load_source(root, s, args.splits) for s in args.sources}
    temporal: List[str] = []
    if args.temporal_split is not None:
        if args.temporal_split:                                  # named explicitly
            unknown = [s for s in args.temporal_split if s not in args.sources]
            if unknown:
                raise SystemExit(f"ERROR: --temporal-split names unknown sources: {unknown}")
            temporal = list(args.temporal_split)
        else:                                                    # bare flag: auto-detect
            temporal = [s for s in args.sources if looks_like_video(loaded[s])]
            if not temporal:
                raise SystemExit("ERROR: --temporal-split found no source whose images are all "
                                 "named frame_NNNNNN. Name the source explicitly if needed.")

    per_split: Dict[str, List[Tuple[str, dict]]] = {s: [] for s in args.splits}
    split_method: Dict[str, str] = {}
    reports = []
    for source in args.sources:
        if source in temporal:
            virtual, report = temporal_resplit(source, loaded[source], args.splits,
                                               args.split_ratios, args.gap)
            reports.append(report)
            split_method[source] = f"temporal (gap={args.gap})"
            for split in args.splits:
                per_split[split].append((source, virtual[split]))
        else:
            split_method[source] = "roboflow"
            for split in args.splits:
                per_split[split].append((source, loaded[source][split]))

    print(f"split  : {', '.join(f'{s} -> {m}' for s, m in split_method.items())}\n")

    for rep in reports:
        print(f"temporal split of {rep['source']}: {rep['frames_unique']} frames "
              f"({rep['images_total']} images), {rep['dropped_boundary_frames']} boundary frames dropped")
        for split, b in rep["blocks"].items():
            print(f"  {split:<6} frames {b['first']:>6} .. {b['last']:<6} ({b['frames']} frames)")
        print("  closest a validation/test frame sits to any training frame:")
        for split, d in rep["nearest_train_frame"].items():
            print(f"    {split:<6} roboflow random split: {d['before']} frame(s) away   "
                  f"->   temporal split: {d['after']} frames away")
        if rep["duplicated_frames"]:
            print(f"  WARNING: {rep['duplicated_frames']} frame numbers appear more than once -- this "
                  "looks like an export WITH augmentation.\n"
                  "           The copies are kept together, so nothing leaks, but validation and test\n"
                  "           should not contain augmented images. Re-export with augmentation off.")
        print()

    # ------------------------------------------------------------------- write
    if args.clean and not args.dry_run and out_root.exists():
        resolved = out_root.resolve()
        if resolved == root.resolve() or any(resolved == (root / s).resolve() for s in args.sources):
            raise SystemExit(f"ERROR: refusing to --clean {out_root}: it is the root or a source.")
        shutil.rmtree(out_root)
        print(f"cleaned {out_root}\n")

    results = [merge_split(s, per_split[s], out_root / s, split_method, args) for s in args.splits]

    if reports and not args.dry_run:
        manifest = {"split_method": split_method, "splits": args.splits, "temporal": reports}
        with (out_root / "split_manifest.json").open("w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=1)

    header = f"{'split':<7} {'images':>7} {'boxes':>7} {'placed':>7} {'skipped':>8} {'missing':>8}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['split']:<7} {r['images']:>7} {r['annotations']:>7} "
              f"{r['placed']:>7} {r['skipped']:>8} {r['missing']:>8}")
    print("-" * len(header))
    print(f"{'total':<7} {sum(r['images'] for r in results):>7} "
          f"{sum(r['annotations'] for r in results):>7}\n")

    print("per source:")
    for r in results:
        for source, st in r["per_source"].items():
            print(f"  {r['split']:<6} {source:<28} {st['images']:>5} imgs  "
                  f"{st['annotations_kept']:>6} boxes kept  {st['annotations_dropped']:>3} dropped")

    print("\nclass balance:")
    for r in results:
        counts = {c["name"]: 0 for c in r["merged"]["categories"]}
        by_id = {c["id"]: c["name"] for c in r["merged"]["categories"]}
        for a in r["merged"]["annotations"]:
            counts[by_id[a["category_id"]]] += 1
        total = sum(counts.values()) or 1
        print(f"  {r['split']:<6} " + "  ".join(f"{k}={v} ({v/total:.1%})" for k, v in counts.items()))

    problems = [p for r in results for p in validate(r)]
    for r in results:
        for w in r["warnings"]:
            print(f"  warning: {w}")

    stale = sum(r["stale"] for r in results)
    if stale and not args.clean:
        print(f"\nNOTE: {stale} image file(s) in {out_root} are left over from a previous merge and are")
        print("      not in the new annotation files. Training ignores them; re-run with --clean to")
        print("      remove them.")

    if problems:
        print("\nVALIDATION PROBLEMS:")
        for p in problems:
            print(f"  - {p}")
        return 1

    print("\nValidation passed: ids unique, categories consistent, boxes inside image bounds.")
    if args.dry_run:
        print("Dry run - nothing was written.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
