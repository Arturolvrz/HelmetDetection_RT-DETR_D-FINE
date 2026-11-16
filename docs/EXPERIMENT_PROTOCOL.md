# Experiment protocol

How the results in this project are produced, why each choice was made, and what
they do and do not show. Written so the Methods section of a paper can be drawn
from it directly.

## Quick start

```bash
# 1. Build the dataset (once, and again whenever a source export changes)
python merge_datasets.py --temporal-split --clean

# 2. Train and evaluate every recipe with every seed, then compare them
python scripts/run_experiments.py --plan configs/experiments/paper.yaml

# 3. (Re)build the comparison at any time, e.g. with more bootstrap resamples
python scripts/compare_experiments.py --plan configs/experiments/paper.yaml --n-boot 2000

# 4. The model study (part 2): preflight, then grid search + 3 seeds per model
python scripts/check_models.py --plan configs/experiments/models.yaml
python scripts/run_model_study.py --plan configs/experiments/models.yaml
```

The paper has two parts. **Part 1, the recipe study** (`configs/experiments/paper.yaml`,
results in `runs/paper/`), chose the training recipe on RT-DETR R18. **Part 2, the
model study** (`configs/experiments/models.yaml`, results in `runs/models/`),
compares three models with that recipe; see *Models compared*.

Results land in `runs/paper/<recipe>_s<seed>/` (one folder per run) and
`runs/paper/_report/` (tables and figures). The plan is resumable: rerunning it
skips what is finished. At about 3.3 min per training epoch on the development
laptop (RTX 5060), expect roughly 1–1.5 h per seed, 3–4.5 h for the full plan.

To rehearse the whole pipeline on a CPU in minutes, with random weights:

```bash
python scripts/make_tiny_checkpoint.py --arch rtdetr --out .tiny_rtdetr
python scripts/run_experiments.py --plan configs/experiments/paper.yaml --seeds 0 \
    --set model.name=.tiny_rtdetr "model.image_size={height: 256, width: 256}" \
          runtime.device=cpu train.epochs=1 data.max_train_samples=64 \
          data.max_eval_samples=32 data.max_test_samples=32 eval.bootstrap=50
```

(Use a scratch `output_dir` in a copy of the plan if you do not want the rehearsal
runs in `runs/paper/`.)

## Why the protocol looks like this

Four findings from the exploratory runs shaped it. Each was measured, not assumed.

1. **Random splits leak video frames.** The industrial source is 815 consecutive
   frames, recorded from three camera angles one after the other. Roboflow's
   random split put 80 of the 81 test frames next to a training frame, and the
   industrial test AP of 0.79 (AP75 0.98) measured recall of seen frames. Split
   by time instead -- which, because the angles were recorded in sequence, also
   holds out the third angle -- the same recipe scores 0.45 (AP50 0.92). The
   split is now temporal, with a 10-frame gap at each boundary.
2. **mAP hides unusable confidence.** No prediction of any exploratory run scored
   above 0.27, so at the conventional 0.5 display threshold the detector showed
   nothing at all, while its mAP looked healthy. mAP ranks detections and ignores
   their absolute scores. Precision and recall at a concrete threshold are
   therefore reported, with the threshold chosen on validation.
3. **Fine-tuning peaked at epoch 1–2 and then declined** at two learning rates
   (2e-4 and 1e-4), with or without a completed cosine schedule, while the
   training loss kept falling. This motivates the LP and LP-FT recipes below.
4. **pycocotools miscounts annotation id 0.** COCOeval stores a match as the
   matched annotation's id and later reads it as a boolean, so a box with id 0 is
   always scored as missed. `merge_datasets.py` now numbers annotations from 1
   (the COCO convention); the project's own evaluator agrees with pycocotools to
   1e-16 once ids start at 1.

## Data

| source | images (train / valid / test) | kind |
|---|---|---|
| `helmet_dataset_chinese` — Hard Hat Workers (Northeastern University, public domain) | 4916 / 1413 / 706 | independent photos, Roboflow's split kept |
| `helmet_dataset_industrial` — our own recording in the industrial building, three camera angles (CC BY 4.0) | 570 / 153 / 72 | consecutive video frames, temporal split |

Classes: `head` (no helmet) and `helmet`. Industrial frames are exported by
Roboflow at 640×640 (stretch, no augmentation). `merge_datasets.py
--temporal-split` pools the industrial frames of all three Roboflow splits,
sorts them by frame number and cuts contiguous blocks — earliest 70 % train,
next 20 % validation, latest 10 % test — dropping 10 frames at each boundary.
The assignment of every frame is recorded in `helmet_dataset/split_manifest.json`.

The three angles were recorded in sequence, so the temporal split is also a split
by viewpoint (boundaries read off the frames; confirm the exact ones against the
recording):

| angle | what is in view | frames | split |
|---|---|---|---|
| A | shelving with boxes, basket robot | 1 – ~365 | train |
| B | white wall, covered robots, floor square | ~368 – ~575 | train |
| C | large sliding door, "ARTTEC" sign | ~575 – 815 | valid (581–733) and test (744–815) |

The model therefore **never sees angle C during training**. Validation and test
are both angle C: the best checkpoint and the thresholds are chosen on its first
153 frames, and results are reported on its last 72. Describe it as *a new camera
angle, with thresholds calibrated on a few minutes of footage from that angle* --
realistic for a deployment, but not the same as no knowledge of the angle.

The Chinese photos come from many different internet sources, so they are
independent and Roboflow's random split is kept for them. They supply variety;
the industrial angles measure the actual use case.

*Class balance.* About 25 % of the Chinese boxes are `head` (34 % in the industrial
training frames). This was checked and left alone: on the Chinese test images,
where the imbalance is, `head` and `helmet` score the same (AP50 0.920 vs 0.937),
and per-class thresholds absorb the different score levels. Deleting helmet boxes
would turn real helmets into "background"; deleting helmet-only images would
remove 4,005 of the 4,916 Chinese training images.

Every annotation file is identified by a SHA-256 fingerprint. Runs record the
fingerprints they were trained and scored on, and evaluation refuses to mix them
(see *Integrity checks*).

## Recipes compared

All three use RT-DETR with a ResNet-18 backbone pretrained on COCO + Objects365
(`PekingU/rtdetr_r18vd_coco_o365`), input 640×640, AdamW, weight decay 1e-4,
cosine schedule with 5 % warmup, gradient clipping 0.1, batch 8, the project's
standard augmentation (horizontal flip, brightness/contrast, hue/saturation).
The CNN backbone is frozen in all three.

| recipe | trained parameters | lr | epochs (patience) | initialised from |
|---|---|---|---|---|
| **FT** `paper_ft.yaml` | transformer encoder + decoder + heads | 1e-4 | 12 (4) | pretrained checkpoint |
| **LP** `paper_lp.yaml` | detection heads only | 5e-4 | 12 (4) | pretrained checkpoint |
| **LP-FT** `paper_lpft.yaml` | transformer encoder + decoder + heads | 2e-5 | 6 (3) | LP checkpoint of the same seed |
| **FT 2e-5** `paper_ft_lr2e5.yaml` (control) | transformer encoder + decoder + heads | 2e-5 | 12 (4) | pretrained checkpoint |

*The control.* LP-FT differs from FT in two ways at once: the LP stage and a 5×
lower learning rate. FT at LP-FT's learning rate separates them. Its decision rule
was fixed before its results: it would replace LP-FT only with a healthy
validation curve, seed-to-seed stability close to LP-FT's on the industrial
source, and no clear loss against LP-FT.

*Outcome (3 seeds each, test).* LP fails (AP 0.07). The lower learning rate
removes FT's collapse after epoch 1 and accounts for the gain on the Chinese
photos (FT 2e-5 and LP-FT tie there, both +0.018 AP over FT 1e-4). On the unseen
industrial angle LP-FT is better than FT 2e-5 (AP +0.036, AP50 +0.070, head
precision +0.135, paired intervals excluding zero) and far more stable (industrial
AP 0.472 ± 0.006 vs 0.436 ± 0.027); one FT 2e-5 seed again peaked at epoch 2.
This matches Kumar et al.: LP-FT ties fine-tuning in distribution and wins out of
distribution. **LP-FT is therefore the recipe of the model study.** Caveat: the
out-of-distribution evidence is one angle, 72 test frames.

*Why LP and LP-FT.* Finding 3 is the signature of fine-tuning wearing away
pretrained features: the pretraining data (Objects365) already contains a
helmet class, and the new, randomly initialised classification heads send large
gradients into the transformer early on. Linear probing (LP) measures what the
pretrained transformer delivers unchanged; LP-FT (Kumar et al., 2022) first fits
the heads, then fine-tunes gently, which was shown to preserve pretrained
features and improve out-of-distribution accuracy.

*What was tuned.* FT's learning rate comes from the exploratory runs (1e-4
against 2e-4), which were chosen on validation but on the earlier, leaking split.
LP's and LP-FT's learning rates were set a priori (5× and 1/5× FT's). Report
this; to tune them, run `scripts/sweep.py` over `train.lr` on validation under
this protocol.

## Models compared (model study)

`configs/experiments/models.yaml`, run by `scripts/run_model_study.py`.

| model | checkpoint | parameters | pretraining | role |
|---|---|---|---|---|
| RT-DETR R18 | `PekingU/rtdetr_r18vd_coco_o365` | 20 M | Objects365 → COCO | baseline (part 1) |
| RT-DETR R50 | `PekingU/rtdetr_r50vd_coco_o365` | 42 M | Objects365 → COCO | same design, ~2× the size |
| D-FINE-M | `ustc-community/dfine-medium-obj2coco` | 19 M | Objects365 → COCO | newer design, same size as R18 |

*Why these three.* Each pair changes one thing: R18 vs R50 isolates capacity; R18
vs D-FINE-M isolates the design at equal size. D-FINE (Peng et al., 2025) is built
on RT-DETR and replaces box regression by a refined distribution over box edges;
RT-DETRv4 (Liao et al., 2025) is in turn built on D-FINE, so the three lie on one
line of development. All three are pretrained on Objects365 and then COCO:
Objects365 has a helmet class, so a model without it would start behind for a
reason unrelated to its design. D-FINE's more precise localisation addresses the
known weakness on the industrial frames (AP50 ≈ 0.95 but AP75 ≈ 0.48), which gives
the comparison a specific hypothesis: *does D-FINE close the AP50–AP75 gap?*

*Left out, and why.* RT-DETRv2's public weights are COCO-only (no Objects365);
RT-DETRv3 (PaddlePaddle) and RT-DETRv4 have no Hugging Face implementation, so they
could not follow the same recipe, freezing and evaluation; DETR and Deformable DETR
need far more epochs than this budget. With 72 industrial test frames, more than
three models could not be told apart.

*What each outcome would mean* (fixed before the results): R50 clearly better →
capacity is the limit; D-FINE-M better, especially on AP75 / AP50-95 → the design
helps more than size; all tie → the data (one unseen angle, few frames) is the
limit, the small, fast model is the practical choice and more footage is the next
step.

**Recipe.** LP-FT for every model, unchanged from part 1 except stage 2 runs up to
12 epochs (patience 3) instead of 6 (patience 3): R18 seed 0 was still improving
slightly at epoch 6, and other models or lower rates may need longer. Stage 1 is
identical (`model_study_lp.yaml` = `paper_lp.yaml`). Freezing is the same in
spirit for both architectures: stage 1 trains the class and box heads of every
decoder layer, the encoder's proposal heads and the query/denoising embeddings
(for D-FINE also its first box head and localisation-quality estimator); stage 2
freezes the CNN backbone only (HGNetV2 for D-FINE). D-FINE's fixed bin-scale
constants (`reg_scale`, `up`) stay frozen, as in the original.

**Grid search** (identical for every model, fixed before any result):

- one variable, the stage-2 learning rate: 1e-5, 2e-5, 5e-5 (log-spaced around
  the value that worked for R18; 1e-4 made FT collapse);
- on seed 0, selected by validation `map_macro` at the selected epoch;
- if the best rate is at an edge of the grid, one extra point beyond it (5e-6 or
  1e-4) and the selection is redone — at most one extra run per model, so a model
  whose best rate lies outside the range is not cut off;
- **the test split is not used during the search**: grid runs skip it, and only
  the selected configuration is scored on test;
- the selected configuration is trained on seeds 1 and 2 as well (seed 0 is the
  grid run itself), so each model is reported over 3 seeds;
- stage 1 is not tuned (fixed, shared by all grid points of a seed); R18's stage-1
  runs are copied from part 1 when their configuration and data fingerprints match
  exactly, instead of being retrained.

Cost per model: 3 stage-1 runs, 3–4 grid runs, 2 final runs.
`scripts/check_models.py` measures memory and time per epoch on the training GPU
before the study, and says if a model needs a smaller batch (then the same
effective batch is kept with gradient accumulation, for all of that model's runs).

*Why only the learning rate.* It is the hyperparameter that decided part 1, it is
the one most likely to differ between models of different size and design, and
three values plus an edge rule cost 3–4 runs per model. Searching more dimensions
on one seed would mostly fit validation noise: the seed-to-seed spread of
validation `map_macro` (≈ 0.02) is of the same order as plausible differences
between neighbouring settings.

### D-FINE diagnosis (after the model study)

In the study D-FINE-M reached test AP 0.33 against R18's 0.59, although it is
far stronger on COCO; its heads-only stage collapsed after epoch 1 on seed 0 and
its seeds disagreed widely. Before any D-FINE number is reported,
`scripts/diagnose_dfine.py` tests the possible causes, on validation only, seed 0:

1. *Loading* — only the classification heads may change when re-heading to two
   classes, and no checkpoint weight may be missing.
2. *Zero-shot* — the original 80-class models, through this project's processing,
   must find the people in our validation images about as well as each other;
   plus how much bf16 changes each model's outputs.
3. *D1* — the study's D-FINE LP-FT (stage-2 lr 2e-5) with both stages in fp32.
4. *D2* — the study's D-FINE stage 2 without the heads-only stage (bf16).

Rules fixed before the runs: best validation `map_macro` ≥ 0.50 = recovered,
0.45–0.50 = partial, < 0.45 = no change (study D-FINE 0.424, R18 0.541 at the same
rate). Recovered by D1 only → rerun D-FINE's arm in fp32; by D2 only → report
D-FINE with LP-FT and with plain FT; by neither, with clean checks 1–2 → report the
poor transfer as a finding, with these controls. Results: `runs/diag_dfine/`.

## Training and model selection

- **Seeds** 0, 1 and 2 for every recipe (`seed` sets Python, NumPy, PyTorch and
  the Trainer's data order). GPU kernels are not bit-deterministic, so reruns of
  one seed agree closely but not exactly.
- **Checkpoint selection** on validation by `map_macro`: the unweighted mean of
  the per-source COCO mAPs. The pooled mAP is about 96 % Chinese boxes, which
  would let the auxiliary source choose the checkpoint for the target one.
- **Early stopping** on the same metric with the patience in the table.
- **Logged every epoch** (`history.json`): pooled and per-source mAP, `map_macro`,
  validation loss, learning rate, and the model's confidence on real objects
  (`conf_obj_median`, `conf_obj_p10`, `conf_max`, `recall_conf` = share of objects
  found at IoU ≥ 0.5 with a score ≥ 0.5).

## Evaluation

Implemented in `src/helmet_det/evaluation.py` (NumPy only) and run automatically
at the end of every training run; `scripts/evaluate_run.py` repeats it.

**Threshold-free detection quality.** COCO AP (IoU 0.50:0.95, 101 recall
points, 100 detections per image and class), AP50, AP75, per class and per
source. The matching reimplements COCOeval exactly (checked against
pycocotools on this project's predictions: largest difference 1e-16).

**Operating point.** For each class and each source, the score threshold that
maximises F1 at IoU ≥ 0.5 on the **validation** split is chosen and then applied
unchanged to **test**. Precision, recall and F1 are reported at that threshold.
The pooled row uses thresholds chosen on pooled validation. (`eval.threshold_rule:
recall:0.95` instead picks the highest threshold reaching 95 % recall — a
safety-first operating point for the `head` class.) The chosen thresholds are
saved in `best_model/thresholds.json`, and `predict.py` uses them.

**Uncertainty.**
- *Test sampling* — 95 % percentile bootstrap, 1,000 resamples, stratified by
  source. Photos are resampled individually. Video frames are resampled in
  blocks of 10 consecutive frames, because neighbouring frames are nearly
  identical and resampling them one by one would produce intervals far too
  narrow.
- *Training randomness* — standard deviation over the three seeds.

**Comparing recipes.** For each pair in the plan, both recipes are averaged over
their seeds and the difference is recomputed on each of the same 1,000
resampled test sets (paired bootstrap). A difference is called significant when
its 95 % interval excludes zero.

## Integrity checks

These are enforced in code; each one guards against an error that already
happened in this project or would be easy to make.

| check | what happens on failure |
|---|---|
| predictions were made for the current annotation file (fingerprint) | refused; `evaluate_run.py --regenerate` rebuilds them |
| the model was trained on the current train split (fingerprint, or image/box counts for older runs) | refused: its test set may overlap its training data |
| only the images actually scored are evaluated (`predictions_manifest.json`) | subset runs are scored on their subset, not penalised for the rest |
| all runs in a comparison used the same test file and images | refused |
| an LP-FT run starts from the current LP run of its seed (`run_id`) | the stale LP-FT run is moved aside and retrained |
| the selection metric exists | logged as an error on the first epoch |
| model study: a reused stage-1 run has the same settings and data as the plan's | not reused; stage 1 is trained instead |
| model study: test is scored only for the configuration selected on validation | by construction (grid runs use `--skip-test`) |

## Outputs

Per run (`runs/paper/<recipe>_s<seed>/`): `results.json`, `history.json`,
`evaluation.json` / `evaluation.md`, `valid_` and `test_predictions_coco.json`,
`predictions_manifest.json`, `best_model/` (with `thresholds.json`), `train.log`,
`config_resolved.yaml`.

Per plan (`runs/paper/_report/`): `comparison.md` (tables), `comparison.json`
(everything, including per-seed values and intervals), `comparison_long.csv`
(one row per recipe × seed × source × metric), `fig_test_results.png` (AP and
head recall per source with intervals), `fig_validation.png` (the selection
metric per epoch).

Model study (`runs/models/`): one folder per model, holding `lp_s<seed>/`
(stage 1), `lpft_lr<rate>_s<seed>/` (stage 2; one per grid point on seed 0, plus
seeds 1–2 of the selected rate) and `grid.json` (every grid point and the
selection). `runs/models/_report/` adds `grid.md`, `grid.csv` and `fig_grid.png`
(validation score against learning rate per model) to the files above, and the
comparison tables gain a *Size and speed* table (parameters, inference ms/image,
FPS, training minutes including stage 1). `runs/models/_preflight.json` keeps the
preflight measurements.

## Known limitations — state these in the paper

- **One held-out angle.** Generalisation to a new viewpoint rests on a single
  angle (C), which may be easier or harder than typical. Its test split is 72
  frames (8 bootstrap blocks) from one session, so its intervals are wide on
  purpose. There are no test numbers for angles A and B.
- **Validation shares the test angle** (see *Data*): selection and thresholds
  used angle-C frames that precede the test frames.
- **Box localisation on the industrial frames is looser** than on the Chinese
  photos (at the matched boxes, 34 % vs 14 % found with IoU between 0.5 and
  0.75), with no systematic size or shape bias. An unseen viewpoint, few distinct
  training situations and annotation consistency are the likely causes; AP75 on
  that source is correspondingly low. `head` is weaker than `helmet` there (AP50
  0.886 vs 0.952): a bare head from a new angle is less distinctive than a
  coloured helmet, and training had 248 industrial heads.
- **Hyperparameters were not tuned equally in part 1** (see *What was tuned*).
  In part 2 every model gets the same search, but on one seed and one variable:
  the selected rate may be partly luck, and stage 1 is not tuned at all.
- **One recipe for all models.** LP-FT and its fixed settings were chosen on R18;
  they may suit R18 better than the other two. State it.
- **Adding footage:** the temporal split assumes one video per source folder with
  unique frame numbers. Put each new recording session in its own source folder
  (e.g. `helmet_dataset_industrial_s2`), so that whole sessions can be held out
  for test.

## Next step if the results are not strong enough

**Leave-one-angle-out.** Train on two angles (plus the Chinese photos), test on
the third, and repeat three times so each angle is the unseen one once. This
answers "does it work when a camera is mounted somewhere new?" averaged over
three viewpoints instead of one. To keep it affordable: compare the recipes on the
current fold (angle C held out), then run only the best recipe on all three folds
(roughly 4–5 extra hours). It needs the angle boundaries as a setting in
`merge_datasets.py` and per-angle groups in the evaluation.

**If bare-head recall is the concern:** use `eval.threshold_rule: recall:0.95`
(no retraining), add industrial footage with bare heads, and only then consider
oversampling head-containing images during training -- repeating images, never
deleting boxes.

## A Methods paragraph to adapt

> We fine-tuned RT-DETR-R18 (Zhao et al., 2024), pretrained on COCO and
> Objects365, to detect heads with and without helmets. Training data pooled the
> public Hard Hat Workers dataset with frames recorded from three camera angles
> in an industrial building. The industrial frames were split by time into
> contiguous training, validation and test blocks, separated by 10-frame gaps, to
> prevent near-duplicate frames from crossing splits; since the angles were
> recorded in sequence, the first two angles form the training set and the third,
> unseen during training, the validation and test sets. We compared three recipes with a
> frozen CNN backbone: fine-tuning the transformer (FT), training the detection
> heads only (LP), and LP followed by fine-tuning at a lower learning rate
> (LP-FT; Kumar et al., 2022). Each recipe was trained with three seeds.
> Checkpoints were selected on validation by the unweighted mean of the per-source
> COCO mAPs. Per-class score thresholds were chosen on validation to maximise F1
> and applied unchanged to test. We report COCO AP and precision/recall at those
> thresholds per data source, as mean ± sd over seeds, with 95% bootstrap
> intervals (1,000 resamples stratified by source, resampling video frames in
> blocks of 10) and paired bootstrap tests between recipes.
>
> With the selected recipe (LP-FT) we then compared RT-DETR-R18, RT-DETR-R50 and
> D-FINE-M (Peng et al., 2025), all pretrained on Objects365 and COCO. For each
> model the stage-2 learning rate was chosen from {1e-5, 2e-5, 5e-5} on validation
> with seed 0 (with one further point beyond the grid edge had the best value lain
> at an edge); the test split was evaluated only for the selected configuration,
> which was then trained with two further seeds.

## References

- Kumar, A., Raghunathan, A., Jones, R., Ma, T., Liang, P. *Fine-Tuning can
  Distort Pretrained Features and Underperform Out-of-Distribution.* ICLR 2022.
- Zhao, Y., et al. *DETRs Beat YOLOs on Real-time Object Detection.* CVPR 2024.
- Peng, Y., Li, H., Wu, P., Zhang, Y., Sun, X., Wu, F. *D-FINE: Redefine Regression
  Task in DETRs as Fine-grained Distribution Refinement.* ICLR 2025.
- Liao, Z., et al. *RT-DETRv4: Painlessly Furthering Real-Time Object Detection with
  Vision Foundation Models.* arXiv:2510.25257, 2025.
- Efron, B., Tibshirani, R. *An Introduction to the Bootstrap.* Chapman & Hall,
  1993. (Block bootstrap for dependent data: Künsch, H. R., *Annals of
  Statistics* 17(3), 1989.)
