# Helmet Detection with Transformer Detectors for Warehouse Safety

Code and data for the paper **"Sistema integrado de seguridad para almacenes logísticos basado en anticolisión UWB y detección visual del casco mediante transformers"** (Integrated safety system for logistics warehouses using UWB anti-collision and transformer-based helmet detection).

The paper evaluates three transformer-based detectors — RT-DETR-R18, RT-DETR-R50, and D-FINE-M — trained on a combined dataset of construction and warehouse images to detect helmet-wearing compliance from overhead cameras. It is paired with a UWB anti-collision subsystem; that subsystem's Python application is in a separate repository (`anticollision_uwb2026`).

---

## Results at a Glance

| Model | mAP50 | mAP75 | mAP50:95 | Latency |
|---|---|---|---|---|
| **RT-DETR-R50** | **0.948 ± 0.011** | 0.927 ± 0.021 | 0.797 ± 0.018 | 30.6 ms/img |
| RT-DETR-R18 | 0.896 ± 0.045 | 0.859 ± 0.064 | 0.754 ± 0.049 | 14.2 ms/img |
| D-FINE-M | 0.554 ± 0.073 | 0.524 ± 0.070 | 0.419 ± 0.055 | n/d |

Metrics are macro averages (mean of `head` and `helmet` AP) with 95% bootstrap CIs over 3 training seeds. Evaluated on a held-out camera viewpoint not seen during training.

The full comparison (bootstrap statistics, per-class AP, paired tests) is in `runs/models/_report/comparison.md` and `comparison.json`.

---

## Dataset

The experiments combine two sources:

- **Hard Hat Workers (HHW)** — 7,035 CC0 construction images from Roboflow Universe.
- **Warehouse frames (ours)** — 795 overhead frames from a real operating warehouse (640×640, three camera viewpoints), annotated in COCO format and published under CC BY 4.0 on Mendeley Data.

The combined dataset has 7,830 images and 27,521 bounding-box annotations across two classes: `head` (id=0, bare head) and `helmet` (id=1, helmet worn).

**Temporal split.** Warehouse frames are split chronologically (70/20/10 train/val/test) with a gap of 10 consecutive frames removed at each boundary to prevent near-duplicate leakage. HHW images are split randomly. See `docs/EXPERIMENT_PROTOCOL.md` for the full protocol.

The warehouse dataset can be downloaded from Mendeley Data (see `CITATION.cff`). `merge_datasets.py` combines it with HHW into the COCO JSON files the training pipeline expects.

---

## Repository Structure

```
helmet-detection-transformers/
├── train.py                    # entry point -> src/helmet_det/train.py
├── predict.py                  # entry point -> src/helmet_det/predict.py
├── compare.py                  # entry point -> src/helmet_det/compare.py
├── merge_datasets.py           # combine HHW + warehouse frames into COCO JSONs
├── requirements.txt
├── CITATION.cff
│
├── src/helmet_det/             # core library
│   ├── train.py                # LP-FT training loop
│   ├── evaluation.py           # COCO metrics, bootstrap CIs, operating point
│   ├── metrics.py              # torchmetrics wrappers
│   ├── data.py                 # dataset + augmentation
│   ├── modeling.py             # model loading from Hugging Face Hub
│   ├── engine.py               # train/eval step logic
│   ├── compare.py              # cross-run comparison + report
│   ├── predict.py              # inference on new images
│   ├── config.py               # config dataclass
│   ├── training_args.py        # training argument parser
│   ├── transforms.py           # image transforms
│   └── utils.py                # helpers
│
├── configs/
│   ├── base.yaml               # shared defaults
│   ├── model_study_lp.yaml     # stage-1 config (model comparison)
│   ├── model_study_lpft.yaml   # stage-2 config (model comparison)
│   ├── paper_lp.yaml           # LP recipe (recipe study)
│   ├── paper_ft.yaml           # FT recipe (recipe study)
│   ├── paper_lpft.yaml         # LP-FT recipe (recipe study)
│   ├── paper_ft_lr2e5.yaml     # FT-lr2e5 recipe (recipe study control)
│   └── experiments/
│       ├── models.yaml         # model comparison plan (RT-DETR-R18/R50, D-FINE-M)
│       └── paper.yaml          # recipe study plan (LP / FT / LP-FT / FT-lr2e5)
│
├── scripts/
│   ├── run_model_study.py      # run the full model comparison (LP + grid + 3 seeds)
│   ├── run_experiments.py      # run a recipe study plan
│   ├── compare_experiments.py  # aggregate runs and generate the report
│   ├── eval_by_source.py       # per-source evaluation (HHW vs warehouse)
│   ├── evaluate_run.py         # evaluate a single run
│   └── check_models.py         # preflight: verify GPU memory and checkpoint loading
│
├── docs/
│   └── EXPERIMENT_PROTOCOL.md  # full reproducibility protocol with SHA-256 fingerprints
│
└── runs/
    ├── models/                 # model comparison runs
    │   ├── _report/            # aggregated comparison (comparison.md, comparison.json, figures)
    │   ├── _status.json        # run completion status
    │   └── {rtdetr_r18,rtdetr_r50,dfine_m}/
    │       └── grid.json       # grid-search summary (best LR per model)
    └── paper/                  # recipe study runs (RT-DETR-R18 only)
        ├── _report/            # aggregated comparison
        └── _status.json
```

---

## Setup

### 1. Install PyTorch first

PyTorch must be installed manually before this package, as the right build depends on your CUDA version:

```bash
# NVIDIA GPU (replace cu124 with your driver version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# CPU only
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Verify
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

See https://pytorch.org/get-started/locally/ for the right build.

### 2. Install this package

```bash
pip install -r requirements.txt
```

### 3. Prepare the dataset

Download the warehouse dataset from Mendeley Data and place HHW under `helmet_dataset/`. Then:

```bash
python merge_datasets.py
```

This produces `data/train.json`, `data/val.json`, and `data/test.json` in COCO format. See `docs/EXPERIMENT_PROTOCOL.md` for exact SHA-256 fingerprints of the annotation files.

---

## Running the Experiments

### Model comparison (RT-DETR-R18, RT-DETR-R50, D-FINE-M)

The model comparison is controlled by `configs/experiments/models.yaml`. It runs LP-FT with a learning-rate grid search on seed 0, then trains the selected LR on seeds 1 and 2.

```bash
# 5-minute preflight check (GPU memory, checkpoint loading)
python scripts/check_models.py --plan configs/experiments/models.yaml

# Full run (dry run first to review)
python scripts/run_model_study.py --plan configs/experiments/models.yaml --dry-run
python scripts/run_model_study.py --plan configs/experiments/models.yaml

# Regenerate the report at any point (even on partial results)
python scripts/compare_experiments.py --plan configs/experiments/models.yaml
```

Results land under `runs/models/`.

### Recipe study (LP vs FT vs LP-FT on RT-DETR-R18)

```bash
python scripts/run_experiments.py --plan configs/experiments/paper.yaml --dry-run
python scripts/run_experiments.py --plan configs/experiments/paper.yaml
python scripts/compare_experiments.py --plan configs/experiments/paper.yaml
```

Results land under `runs/paper/`.

### Single-model training

```bash
python train.py \
  --config configs/paper_lpft.yaml \
  --checkpoint PekingU/rtdetr_r18vd_coco_o365 \
  --seed 0 \
  --output_dir runs/my_run
```

### Inference

```bash
python predict.py \
  --checkpoint runs/models/rtdetr_r50/lpft_lr1e-04_s0/best_model \
  --input path/to/image.jpg \
  --output path/to/output.jpg
```

---

## Training Details

All models are pretrained on Objects365 then COCO (via Hugging Face Hub). The LP-FT strategy trains in two stages:

- **Stage 1 (LP)** — only classification and regression heads updated, backbone and transformer encoder frozen.
- **Stage 2 (LP-FT)** — transformer encoder + heads updated, backbone still frozen.

Hardware: single NVIDIA RTX 5060 laptop GPU (8 GB). Mixed precision bf16. AdamW with cosine schedule. Batch size 8, input 640×640.

Checkpoint sources:

| Model | Hugging Face checkpoint |
|---|---|
| RT-DETR-R18 | `PekingU/rtdetr_r18vd_coco_o365` |
| RT-DETR-R50 | `PekingU/rtdetr_r50vd_coco_o365` |
| D-FINE-M | `ustc-community/dfine-medium-obj2coco` |

---

## Evaluation Protocol

Operating-point thresholds are selected on the validation set by maximising F1 at IoU ≥ 0.5 per class. Test-set metrics use those thresholds and are reported once, after all hyperparameter decisions.

Bootstrap confidence intervals use 1000 resamples: stratified by frame source (HHW vs warehouse) for HHW images, block bootstrap (block size 10) for warehouse video frames, following Künsch (1989).

Paired comparisons bootstrap the difference (candidate − reference) on the same resampled test sets. All annotation JSON files are fingerprinted with SHA-256 before each experiment to prevent cross-contamination; fingerprints are logged in every `results.json`.

---

## Citation

If you use this code or the warehouse dataset, please cite:

```bibtex
@dataset{esalab_warehouse_helmets_2026,
  title   = {Warehouse Overhead Helmet Dataset},
  author  = {Reyero-Díez, Santiago and others},
  year    = {2026},
  license = {CC-BY-4.0},
  note    = {Mendeley Data}
}
```

See `CITATION.cff` for the full CFF record.

---

## License

Source code: MIT License.
Warehouse dataset annotations: CC BY 4.0 (see `CITATION.cff`).
Hard Hat Workers images: CC0.
