# Comparison — models

Generated 2026-10-14T07:26:13. Test split fingerprint `5e0675f13d96ef9d`. Values: mean ± sd over seeds. Brackets: 95% bootstrap interval of the seed mean (1000 resamples, stratified by source, blocks of 10 consecutive frames for video). Operating metrics use per-class thresholds chosen on validation (see each run's evaluation.md).

## ALL

| recipe | seeds | AP | AP50 | AP75 | head recall | head precision | helmet recall | helmet precision | train min |
|---|---|---|---|---|---|---|---|---|---|
| RT-DETR R18 (20M) | 3 | 0.592 ± 0.040 [0.577, 0.613] | 0.896 ± 0.046 [0.876, 0.916] | 0.700 ± 0.056 | 0.891 ± 0.016 | 0.831 ± 0.087 | 0.912 ± 0.023 | 0.839 ± 0.057 | 52 ± 7 |
| RT-DETR R50 (42M) | 3 | 0.616 ± 0.014 [0.602, 0.633] | 0.948 ± 0.011 [0.935, 0.961] | 0.723 ± 0.021 | 0.936 ± 0.019 | 0.915 ± 0.001 | 0.959 ± 0.003 | 0.920 ± 0.023 | 118 ± 12 |
| D-FINE-M (19M) | 3 | 0.325 ± 0.070 [0.314, 0.340] | 0.554 ± 0.073 [0.535, 0.576] | 0.355 ± 0.101 | 0.562 ± 0.296 | 0.459 ± 0.081 | 0.813 ± 0.130 | 0.657 ± 0.187 | 85 ± 19 |

## chinese

| recipe | seeds | AP | AP50 | AP75 | head recall | head precision | helmet recall | helmet precision | train min |
|---|---|---|---|---|---|---|---|---|---|
| RT-DETR R18 (20M) | 3 | 0.601 ± 0.039 [0.586, 0.622] | 0.900 ± 0.042 [0.881, 0.920] | 0.714 ± 0.056 | 0.884 ± 0.028 | 0.869 ± 0.051 | 0.895 ± 0.018 | 0.848 ± 0.066 | 52 ± 7 |
| RT-DETR R50 (42M) | 3 | 0.627 ± 0.015 [0.615, 0.643] | 0.950 ± 0.011 [0.938, 0.963] | 0.743 ± 0.025 | 0.938 ± 0.018 | 0.915 ± 0.004 | 0.958 ± 0.003 | 0.919 ± 0.022 | 118 ± 12 |
| D-FINE-M (19M) | 3 | 0.326 ± 0.071 [0.313, 0.340] | 0.549 ± 0.070 [0.530, 0.572] | 0.359 ± 0.103 | 0.552 ± 0.309 | 0.448 ± 0.088 | 0.796 ± 0.112 | 0.663 ± 0.188 | 85 ± 19 |

## industrial

| recipe | seeds | AP | AP50 | AP75 | head recall | head precision | helmet recall | helmet precision | train min |
|---|---|---|---|---|---|---|---|---|---|
| RT-DETR R18 (20M) | 3 | 0.463 ± 0.030 [0.380, 0.580] | 0.921 ± 0.059 [0.847, 0.981] | 0.462 ± 0.028 | 0.921 ± 0.049 | 0.859 ± 0.124 | 0.970 ± 0.040 | 0.933 ± 0.072 | 52 ± 7 |
| RT-DETR R50 (42M) | 3 | 0.456 ± 0.005 [0.376, 0.578] | 0.940 ± 0.016 [0.862, 0.996] | 0.411 ± 0.004 | 0.938 ± 0.020 | 0.933 ± 0.026 | 0.995 ± 0.009 | 0.966 ± 0.033 | 118 ± 12 |
| D-FINE-M (19M) | 3 | 0.375 ± 0.063 [0.335, 0.447] | 0.775 ± 0.128 [0.724, 0.838] | 0.339 ± 0.087 | 0.729 ± 0.139 | 0.720 ± 0.124 | 0.848 ± 0.132 | 0.783 ± 0.197 | 85 ± 19 |

## Size and speed

Trained = parameters updated in the reported run (for LP-FT, its second stage). Inference: model forward pass only (no post-processing), fp32, measured at the end of each run on the training GPU; mean over seeds.

| recipe | parameters (M) | trained (M) | inference ms/image | FPS | train min |
|---|---|---|---|---|---|
| RT-DETR R18 (20M) | 20.1 | 8.9 | 14.2 | 70 | 52 ± 7 |
| RT-DETR R50 (42M) | 42.7 | 19.3 | 30.6 | 33 | 118 ± 12 |
| D-FINE-M (19M) | 19.4 | 13.4 | 17.7 | 56 | 85 ± 19 |

## Paired differences (candidate − reference)

Both sides averaged over their seeds and recomputed on the same resampled test sets. `*` = the 95% interval excludes zero.

| candidate − reference | group | metric | Δ | 95% interval |
|---|---|---|---|---|
| RT-DETR R50 (42M) − RT-DETR R18 (20M) | ALL | AP | +0.024 * | [+0.015, +0.033] |
| RT-DETR R50 (42M) − RT-DETR R18 (20M) | ALL | AP50 | +0.052 * | [+0.041, +0.063] |
| RT-DETR R50 (42M) − RT-DETR R18 (20M) | ALL | AP75 | +0.023 * | [+0.008, +0.041] |
| RT-DETR R50 (42M) − RT-DETR R18 (20M) | ALL | head recall | +0.045 * | [+0.028, +0.064] |
| RT-DETR R50 (42M) − RT-DETR R18 (20M) | ALL | head precision | +0.084 * | [+0.061, +0.105] |
| RT-DETR R50 (42M) − RT-DETR R18 (20M) | ALL | helmet recall | +0.047 * | [+0.036, +0.058] |
| RT-DETR R50 (42M) − RT-DETR R18 (20M) | ALL | helmet precision | +0.081 * | [+0.061, +0.102] |
| RT-DETR R50 (42M) − RT-DETR R18 (20M) | chinese | AP | +0.025 * | [+0.017, +0.035] |
| RT-DETR R50 (42M) − RT-DETR R18 (20M) | chinese | AP50 | +0.049 * | [+0.039, +0.060] |
| RT-DETR R50 (42M) − RT-DETR R18 (20M) | chinese | AP75 | +0.030 * | [+0.014, +0.047] |
| RT-DETR R50 (42M) − RT-DETR R18 (20M) | chinese | head recall | +0.054 * | [+0.034, +0.076] |
| RT-DETR R50 (42M) − RT-DETR R18 (20M) | chinese | head precision | +0.046 * | [+0.026, +0.066] |
| RT-DETR R50 (42M) − RT-DETR R18 (20M) | chinese | helmet recall | +0.064 * | [+0.052, +0.075] |
| RT-DETR R50 (42M) − RT-DETR R18 (20M) | chinese | helmet precision | +0.071 * | [+0.051, +0.092] |
| RT-DETR R50 (42M) − RT-DETR R18 (20M) | industrial | AP | -0.007 | [-0.016, +0.008] |
| RT-DETR R50 (42M) − RT-DETR R18 (20M) | industrial | AP50 | +0.019 * | [+0.003, +0.034] |
| RT-DETR R50 (42M) − RT-DETR R18 (20M) | industrial | AP75 | -0.051 * | [-0.074, -0.023] |
| RT-DETR R50 (42M) − RT-DETR R18 (20M) | industrial | head recall | +0.017 | [-0.018, +0.042] |
| RT-DETR R50 (42M) − RT-DETR R18 (20M) | industrial | head precision | +0.074 * | [+0.032, +0.104] |
| RT-DETR R50 (42M) − RT-DETR R18 (20M) | industrial | helmet recall | +0.025 | [+0.000, +0.073] |
| RT-DETR R50 (42M) − RT-DETR R18 (20M) | industrial | helmet precision | +0.033 | [-0.005, +0.099] |
| D-FINE-M (19M) − RT-DETR R18 (20M) | ALL | AP | -0.267 * | [-0.281, -0.254] |
| D-FINE-M (19M) − RT-DETR R18 (20M) | ALL | AP50 | -0.343 * | [-0.360, -0.325] |
| D-FINE-M (19M) − RT-DETR R18 (20M) | ALL | AP75 | -0.344 * | [-0.367, -0.322] |
| D-FINE-M (19M) − RT-DETR R18 (20M) | ALL | head recall | -0.329 * | [-0.360, -0.294] |
| D-FINE-M (19M) − RT-DETR R18 (20M) | ALL | head precision | -0.372 * | [-0.416, -0.336] |
| D-FINE-M (19M) − RT-DETR R18 (20M) | ALL | helmet recall | -0.099 * | [-0.112, -0.084] |
| D-FINE-M (19M) − RT-DETR R18 (20M) | ALL | helmet precision | -0.182 * | [-0.208, -0.154] |
| D-FINE-M (19M) − RT-DETR R18 (20M) | chinese | AP | -0.276 * | [-0.290, -0.262] |
| D-FINE-M (19M) − RT-DETR R18 (20M) | chinese | AP50 | -0.352 * | [-0.369, -0.334] |
| D-FINE-M (19M) − RT-DETR R18 (20M) | chinese | AP75 | -0.355 * | [-0.379, -0.333] |
| D-FINE-M (19M) − RT-DETR R18 (20M) | chinese | head recall | -0.332 * | [-0.364, -0.297] |
| D-FINE-M (19M) − RT-DETR R18 (20M) | chinese | head precision | -0.421 * | [-0.465, -0.384] |
| D-FINE-M (19M) − RT-DETR R18 (20M) | chinese | helmet recall | -0.099 * | [-0.113, -0.084] |
| D-FINE-M (19M) − RT-DETR R18 (20M) | chinese | helmet precision | -0.185 * | [-0.212, -0.157] |
| D-FINE-M (19M) − RT-DETR R18 (20M) | industrial | AP | -0.088 * | [-0.155, -0.028] |
| D-FINE-M (19M) − RT-DETR R18 (20M) | industrial | AP50 | -0.145 * | [-0.196, -0.088] |
| D-FINE-M (19M) − RT-DETR R18 (20M) | industrial | AP75 | -0.123 * | [-0.231, -0.042] |
| D-FINE-M (19M) − RT-DETR R18 (20M) | industrial | head recall | -0.192 * | [-0.288, -0.116] |
| D-FINE-M (19M) − RT-DETR R18 (20M) | industrial | head precision | -0.139 * | [-0.225, -0.058] |
| D-FINE-M (19M) − RT-DETR R18 (20M) | industrial | helmet recall | -0.121 * | [-0.179, -0.064] |
| D-FINE-M (19M) − RT-DETR R18 (20M) | industrial | helmet precision | -0.150 * | [-0.206, -0.086] |
| D-FINE-M (19M) − RT-DETR R50 (42M) | ALL | AP | -0.291 * | [-0.304, -0.279] |
| D-FINE-M (19M) − RT-DETR R50 (42M) | ALL | AP50 | -0.394 * | [-0.411, -0.377] |
| D-FINE-M (19M) − RT-DETR R50 (42M) | ALL | AP75 | -0.367 * | [-0.391, -0.345] |
| D-FINE-M (19M) − RT-DETR R50 (42M) | ALL | head recall | -0.374 * | [-0.403, -0.345] |
| D-FINE-M (19M) − RT-DETR R50 (42M) | ALL | head precision | -0.456 * | [-0.492, -0.425] |
| D-FINE-M (19M) − RT-DETR R50 (42M) | ALL | helmet recall | -0.146 * | [-0.158, -0.133] |
| D-FINE-M (19M) − RT-DETR R50 (42M) | ALL | helmet precision | -0.263 * | [-0.280, -0.247] |
| D-FINE-M (19M) − RT-DETR R50 (42M) | chinese | AP | -0.301 * | [-0.315, -0.289] |
| D-FINE-M (19M) − RT-DETR R50 (42M) | chinese | AP50 | -0.401 * | [-0.418, -0.384] |
| D-FINE-M (19M) − RT-DETR R50 (42M) | chinese | AP75 | -0.385 * | [-0.409, -0.365] |
| D-FINE-M (19M) − RT-DETR R50 (42M) | chinese | head recall | -0.386 * | [-0.417, -0.355] |
| D-FINE-M (19M) − RT-DETR R50 (42M) | chinese | head precision | -0.467 * | [-0.505, -0.435] |
| D-FINE-M (19M) − RT-DETR R50 (42M) | chinese | helmet recall | -0.162 * | [-0.175, -0.148] |
| D-FINE-M (19M) − RT-DETR R50 (42M) | chinese | helmet precision | -0.256 * | [-0.274, -0.240] |
| D-FINE-M (19M) − RT-DETR R50 (42M) | industrial | AP | -0.081 * | [-0.150, -0.030] |
| D-FINE-M (19M) − RT-DETR R50 (42M) | industrial | AP50 | -0.164 * | [-0.210, -0.114] |
| D-FINE-M (19M) − RT-DETR R50 (42M) | industrial | AP75 | -0.072 * | [-0.182, -0.002] |
| D-FINE-M (19M) − RT-DETR R50 (42M) | industrial | head recall | -0.209 * | [-0.315, -0.105] |
| D-FINE-M (19M) − RT-DETR R50 (42M) | industrial | head precision | -0.213 * | [-0.264, -0.156] |
| D-FINE-M (19M) − RT-DETR R50 (42M) | industrial | helmet recall | -0.146 * | [-0.205, -0.092] |
| D-FINE-M (19M) − RT-DETR R50 (42M) | industrial | helmet precision | -0.184 * | [-0.234, -0.140] |

![test results](fig_test_results.png)

![validation](fig_validation.png)
