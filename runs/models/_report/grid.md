# Grid search — stage-2 learning rate

Seed 0, validation split only (the test split is not used here). Selection: highest validation `map_macro` at the selected epoch. Base grid 1e-05 / 2e-05 / 5e-05; one extra point beyond an edge when the best base rate is at that edge. **Bold** = selected.

| model | lr | val map_macro | val mAP50-95 | val mAP50 | chinese | industrial | best epoch | train min |
|---|---|---|---|---|---|---|---|---|
| RT-DETR R18 (20M) | 1e-05 | 0.547 | 0.605 | 0.929 | 0.612 | 0.481 | 8/11 | 41 |
| RT-DETR R18 (20M) | 2e-05 | 0.541 | 0.608 | 0.931 | 0.616 | 0.466 | 4/7 | 26 |
| RT-DETR R18 (20M) | 5e-05 | 0.547 | 0.597 | 0.913 | 0.604 | 0.490 | 4/7 | 27 |
| RT-DETR R18 (20M) | **0.0001** (extra edge point) | **0.553** | 0.595 | 0.904 | 0.602 | 0.504 | 4/7 | 27 |
| RT-DETR R50 (42M) | 1e-05 | 0.545 | 0.617 | 0.948 | 0.627 | 0.462 | 9/12 | 84 |
| RT-DETR R50 (42M) | 2e-05 | 0.546 | 0.621 | 0.951 | 0.631 | 0.462 | 12/12 | 87 |
| RT-DETR R50 (42M) | 5e-05 | 0.550 | 0.619 | 0.951 | 0.628 | 0.473 | 3/6 | 45 |
| RT-DETR R50 (42M) | **0.0001** (extra edge point) | **0.554** | 0.621 | 0.953 | 0.631 | 0.476 | 6/9 | 65 |
| D-FINE-M (19M) | 1e-05 | 0.404 | 0.379 | 0.629 | 0.382 | 0.426 | 7/10 | 63 |
| D-FINE-M (19M) | **2e-05** | **0.424** | 0.408 | 0.649 | 0.409 | 0.438 | 7/10 | 61 |
| D-FINE-M (19M) | 5e-05 | 0.419 | 0.425 | 0.673 | 0.428 | 0.411 | 3/6 | 37 |

![grid](fig_grid.png)
