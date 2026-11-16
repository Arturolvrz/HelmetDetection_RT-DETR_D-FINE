# Comparison — paper

Generated 2026-09-29T19:26:14. Test split fingerprint `5e0675f13d96ef9d`. Values: mean ± sd over seeds. Brackets: 95% bootstrap interval of the seed mean (1000 resamples, stratified by source, blocks of 10 consecutive frames for video). Operating metrics use per-class thresholds chosen on validation (see each run's evaluation.md).

## ALL

| recipe | seeds | AP | AP50 | AP75 | head recall | head precision | helmet recall | helmet precision | train min |
|---|---|---|---|---|---|---|---|---|---|
| FT lr 1e-4 (transformer, backbone frozen) | 3 | 0.555 ± 0.075 [0.541, 0.573] | 0.872 ± 0.093 [0.854, 0.889] | 0.645 ± 0.101 | 0.885 ± 0.056 | 0.831 ± 0.101 | 0.861 ± 0.056 | 0.825 ± 0.076 | 21 ± 2 |
| LP (heads only) | 3 | 0.066 ± 0.010 [0.059, 0.074] | 0.117 ± 0.014 [0.105, 0.131] | 0.068 ± 0.012 | 0.328 ± 0.047 | 0.174 ± 0.050 | 0.323 ± 0.051 | 0.110 ± 0.051 | 20 ± 3 |
| LP-FT (heads, then transformer) | 3 | 0.578 ± 0.041 [0.564, 0.595] | 0.891 ± 0.062 [0.875, 0.905] | 0.679 ± 0.053 | 0.873 ± 0.071 | 0.835 ± 0.080 | 0.886 ± 0.042 | 0.829 ± 0.052 | 45 ± 5 |
| FT lr 2e-5 (transformer, backbone frozen) | 3 | 0.572 ± 0.048 [0.557, 0.591] | 0.887 ± 0.056 [0.871, 0.904] | 0.669 ± 0.069 | 0.870 ± 0.099 | 0.847 ± 0.092 | 0.903 ± 0.019 | 0.853 ± 0.014 | 36 ± 11 |

## chinese

| recipe | seeds | AP | AP50 | AP75 | head recall | head precision | helmet recall | helmet precision | train min |
|---|---|---|---|---|---|---|---|---|---|
| FT lr 1e-4 (transformer, backbone frozen) | 3 | 0.567 ± 0.076 [0.553, 0.585] | 0.877 ± 0.090 [0.860, 0.894] | 0.664 ± 0.105 | 0.883 ± 0.055 | 0.845 ± 0.095 | 0.864 ± 0.047 | 0.832 ± 0.068 | 21 ± 2 |
| LP (heads only) | 3 | 0.070 ± 0.012 [0.063, 0.078] | 0.122 ± 0.016 [0.111, 0.138] | 0.072 ± 0.015 | 0.301 ± 0.012 | 0.184 ± 0.039 | 0.331 ± 0.053 | 0.115 ± 0.052 | 20 ± 3 |
| LP-FT (heads, then transformer) | 3 | 0.586 ± 0.043 [0.572, 0.603] | 0.890 ± 0.063 [0.874, 0.905] | 0.693 ± 0.056 | 0.881 ± 0.067 | 0.833 ± 0.084 | 0.883 ± 0.043 | 0.826 ± 0.054 | 45 ± 5 |
| FT lr 2e-5 (transformer, backbone frozen) | 3 | 0.585 ± 0.050 [0.570, 0.603] | 0.892 ± 0.055 [0.876, 0.909] | 0.687 ± 0.073 | 0.871 ± 0.105 | 0.857 ± 0.085 | 0.905 ± 0.012 | 0.854 ± 0.012 | 36 ± 11 |

## industrial

| recipe | seeds | AP | AP50 | AP75 | head recall | head precision | helmet recall | helmet precision | train min |
|---|---|---|---|---|---|---|---|---|---|
| FT lr 1e-4 (transformer, backbone frozen) | 3 | 0.419 ± 0.078 [0.357, 0.512] | 0.863 ± 0.101 [0.775, 0.933] | 0.410 ± 0.086 | 0.870 ± 0.060 | 0.828 ± 0.108 | 0.854 ± 0.188 | 0.827 ± 0.176 | 21 ± 2 |
| LP (heads only) | 3 | 0.043 ± 0.013 [0.037, 0.063] | 0.087 ± 0.027 [0.074, 0.131] | 0.038 ± 0.010 | 0.525 ± 0.167 | 0.124 ± 0.084 | 0.404 ± 0.167 | 0.047 ± 0.027 | 20 ± 3 |
| LP-FT (heads, then transformer) | 3 | 0.472 ± 0.006 [0.394, 0.587] | 0.946 ± 0.012 [0.887, 0.992] | 0.475 ± 0.006 | 0.898 ± 0.051 | 0.893 ± 0.019 | 0.960 ± 0.023 | 0.960 ± 0.022 | 45 ± 5 |
| FT lr 2e-5 (transformer, backbone frozen) | 3 | 0.436 ± 0.027 [0.362, 0.539] | 0.876 ± 0.052 [0.808, 0.937] | 0.456 ± 0.025 | 0.842 ± 0.110 | 0.759 ± 0.153 | 0.980 ± 0.009 | 0.823 ± 0.144 | 36 ± 11 |

## Paired differences (candidate − reference)

Both sides averaged over their seeds and recomputed on the same resampled test sets. `*` = the 95% interval excludes zero.

| candidate − reference | group | metric | Δ | 95% interval |
|---|---|---|---|---|
| LP (heads only) − FT lr 1e-4 (transformer, backbone frozen) | ALL | AP | -0.489 * | [-0.506, -0.474] |
| LP (heads only) − FT lr 1e-4 (transformer, backbone frozen) | ALL | AP50 | -0.755 * | [-0.775, -0.736] |
| LP (heads only) − FT lr 1e-4 (transformer, backbone frozen) | ALL | AP75 | -0.577 * | [-0.605, -0.552] |
| LP (heads only) − FT lr 1e-4 (transformer, backbone frozen) | ALL | head recall | -0.557 * | [-0.598, -0.510] |
| LP (heads only) − FT lr 1e-4 (transformer, backbone frozen) | ALL | head precision | -0.657 * | [-0.698, -0.620] |
| LP (heads only) − FT lr 1e-4 (transformer, backbone frozen) | ALL | helmet recall | -0.538 * | [-0.560, -0.515] |
| LP (heads only) − FT lr 1e-4 (transformer, backbone frozen) | ALL | helmet precision | -0.715 * | [-0.737, -0.691] |
| LP (heads only) − FT lr 1e-4 (transformer, backbone frozen) | chinese | AP | -0.497 * | [-0.515, -0.482] |
| LP (heads only) − FT lr 1e-4 (transformer, backbone frozen) | chinese | AP50 | -0.755 * | [-0.774, -0.735] |
| LP (heads only) − FT lr 1e-4 (transformer, backbone frozen) | chinese | AP75 | -0.592 * | [-0.622, -0.566] |
| LP (heads only) − FT lr 1e-4 (transformer, backbone frozen) | chinese | head recall | -0.582 * | [-0.623, -0.535] |
| LP (heads only) − FT lr 1e-4 (transformer, backbone frozen) | chinese | head precision | -0.661 * | [-0.705, -0.621] |
| LP (heads only) − FT lr 1e-4 (transformer, backbone frozen) | chinese | helmet recall | -0.533 * | [-0.556, -0.509] |
| LP (heads only) − FT lr 1e-4 (transformer, backbone frozen) | chinese | helmet precision | -0.717 * | [-0.740, -0.692] |
| LP (heads only) − FT lr 1e-4 (transformer, backbone frozen) | industrial | AP | -0.375 * | [-0.458, -0.304] |
| LP (heads only) − FT lr 1e-4 (transformer, backbone frozen) | industrial | AP50 | -0.776 * | [-0.842, -0.670] |
| LP (heads only) − FT lr 1e-4 (transformer, backbone frozen) | industrial | AP75 | -0.372 * | [-0.516, -0.256] |
| LP (heads only) − FT lr 1e-4 (transformer, backbone frozen) | industrial | head recall | -0.345 * | [-0.503, -0.139] |
| LP (heads only) − FT lr 1e-4 (transformer, backbone frozen) | industrial | head precision | -0.703 * | [-0.808, -0.582] |
| LP (heads only) − FT lr 1e-4 (transformer, backbone frozen) | industrial | helmet recall | -0.449 * | [-0.606, -0.327] |
| LP (heads only) − FT lr 1e-4 (transformer, backbone frozen) | industrial | helmet precision | -0.781 * | [-0.833, -0.736] |
| LP-FT (heads, then transformer) − FT lr 1e-4 (transformer, backbone frozen) | ALL | AP | +0.023 * | [+0.014, +0.031] |
| LP-FT (heads, then transformer) − FT lr 1e-4 (transformer, backbone frozen) | ALL | AP50 | +0.018 * | [+0.006, +0.029] |
| LP-FT (heads, then transformer) − FT lr 1e-4 (transformer, backbone frozen) | ALL | AP75 | +0.034 * | [+0.019, +0.049] |
| LP-FT (heads, then transformer) − FT lr 1e-4 (transformer, backbone frozen) | ALL | head recall | -0.012 | [-0.029, +0.004] |
| LP-FT (heads, then transformer) − FT lr 1e-4 (transformer, backbone frozen) | ALL | head precision | +0.004 | [-0.016, +0.025] |
| LP-FT (heads, then transformer) − FT lr 1e-4 (transformer, backbone frozen) | ALL | helmet recall | +0.025 * | [+0.013, +0.037] |
| LP-FT (heads, then transformer) − FT lr 1e-4 (transformer, backbone frozen) | ALL | helmet precision | +0.004 | [-0.013, +0.022] |
| LP-FT (heads, then transformer) − FT lr 1e-4 (transformer, backbone frozen) | chinese | AP | +0.018 * | [+0.010, +0.027] |
| LP-FT (heads, then transformer) − FT lr 1e-4 (transformer, backbone frozen) | chinese | AP50 | +0.013 * | [+0.002, +0.024] |
| LP-FT (heads, then transformer) − FT lr 1e-4 (transformer, backbone frozen) | chinese | AP75 | +0.028 * | [+0.012, +0.044] |
| LP-FT (heads, then transformer) − FT lr 1e-4 (transformer, backbone frozen) | chinese | head recall | -0.002 | [-0.020, +0.015] |
| LP-FT (heads, then transformer) − FT lr 1e-4 (transformer, backbone frozen) | chinese | head precision | -0.012 | [-0.034, +0.008] |
| LP-FT (heads, then transformer) − FT lr 1e-4 (transformer, backbone frozen) | chinese | helmet recall | +0.019 * | [+0.007, +0.031] |
| LP-FT (heads, then transformer) − FT lr 1e-4 (transformer, backbone frozen) | chinese | helmet precision | -0.006 | [-0.024, +0.011] |
| LP-FT (heads, then transformer) − FT lr 1e-4 (transformer, backbone frozen) | industrial | AP | +0.054 * | [+0.022, +0.092] |
| LP-FT (heads, then transformer) − FT lr 1e-4 (transformer, backbone frozen) | industrial | AP50 | +0.083 * | [+0.042, +0.122] |
| LP-FT (heads, then transformer) − FT lr 1e-4 (transformer, backbone frozen) | industrial | AP75 | +0.065 * | [+0.002, +0.147] |
| LP-FT (heads, then transformer) − FT lr 1e-4 (transformer, backbone frozen) | industrial | head recall | +0.028 | [-0.041, +0.098] |
| LP-FT (heads, then transformer) − FT lr 1e-4 (transformer, backbone frozen) | industrial | head precision | +0.065 * | [+0.004, +0.118] |
| LP-FT (heads, then transformer) − FT lr 1e-4 (transformer, backbone frozen) | industrial | helmet recall | +0.106 | [+0.000, +0.188] |
| LP-FT (heads, then transformer) − FT lr 1e-4 (transformer, backbone frozen) | industrial | helmet precision | +0.133 * | [+0.064, +0.187] |
| LP-FT (heads, then transformer) − LP (heads only) | ALL | AP | +0.512 * | [+0.497, +0.528] |
| LP-FT (heads, then transformer) − LP (heads only) | ALL | AP50 | +0.774 * | [+0.756, +0.791] |
| LP-FT (heads, then transformer) − LP (heads only) | ALL | AP75 | +0.611 * | [+0.587, +0.640] |
| LP-FT (heads, then transformer) − LP (heads only) | ALL | head recall | +0.545 * | [+0.503, +0.582] |
| LP-FT (heads, then transformer) − LP (heads only) | ALL | head precision | +0.661 * | [+0.631, +0.697] |
| LP-FT (heads, then transformer) − LP (heads only) | ALL | helmet recall | +0.563 * | [+0.540, +0.585] |
| LP-FT (heads, then transformer) − LP (heads only) | ALL | helmet precision | +0.719 * | [+0.696, +0.740] |
| LP-FT (heads, then transformer) − LP (heads only) | chinese | AP | +0.516 * | [+0.501, +0.533] |
| LP-FT (heads, then transformer) − LP (heads only) | chinese | AP50 | +0.768 * | [+0.749, +0.784] |
| LP-FT (heads, then transformer) − LP (heads only) | chinese | AP75 | +0.620 * | [+0.597, +0.648] |
| LP-FT (heads, then transformer) − LP (heads only) | chinese | head recall | +0.580 * | [+0.537, +0.619] |
| LP-FT (heads, then transformer) − LP (heads only) | chinese | head precision | +0.649 * | [+0.616, +0.687] |
| LP-FT (heads, then transformer) − LP (heads only) | chinese | helmet recall | +0.552 * | [+0.529, +0.575] |
| LP-FT (heads, then transformer) − LP (heads only) | chinese | helmet precision | +0.710 * | [+0.687, +0.732] |
| LP-FT (heads, then transformer) − LP (heads only) | industrial | AP | +0.429 * | [+0.346, +0.534] |
| LP-FT (heads, then transformer) − LP (heads only) | industrial | AP50 | +0.859 * | [+0.786, +0.905] |
| LP-FT (heads, then transformer) − LP (heads only) | industrial | AP75 | +0.437 * | [+0.275, +0.638] |
| LP-FT (heads, then transformer) − LP (heads only) | industrial | head recall | +0.373 * | [+0.200, +0.513] |
| LP-FT (heads, then transformer) − LP (heads only) | industrial | head precision | +0.769 * | [+0.686, +0.829] |
| LP-FT (heads, then transformer) − LP (heads only) | industrial | helmet recall | +0.556 * | [+0.469, +0.680] |
| LP-FT (heads, then transformer) − LP (heads only) | industrial | helmet precision | +0.913 * | [+0.852, +0.954] |
| FT lr 2e-5 (transformer, backbone frozen) − LP-FT (heads, then transformer) | ALL | AP | -0.005 | [-0.013, +0.003] |
| FT lr 2e-5 (transformer, backbone frozen) − LP-FT (heads, then transformer) | ALL | AP50 | -0.004 | [-0.014, +0.008] |
| FT lr 2e-5 (transformer, backbone frozen) − LP-FT (heads, then transformer) | ALL | AP75 | -0.010 | [-0.025, +0.005] |
| FT lr 2e-5 (transformer, backbone frozen) − LP-FT (heads, then transformer) | ALL | head recall | -0.003 | [-0.020, +0.015] |
| FT lr 2e-5 (transformer, backbone frozen) − LP-FT (heads, then transformer) | ALL | head precision | +0.011 | [-0.006, +0.029] |
| FT lr 2e-5 (transformer, backbone frozen) − LP-FT (heads, then transformer) | ALL | helmet recall | +0.016 * | [+0.007, +0.025] |
| FT lr 2e-5 (transformer, backbone frozen) − LP-FT (heads, then transformer) | ALL | helmet precision | +0.023 * | [+0.008, +0.040] |
| FT lr 2e-5 (transformer, backbone frozen) − LP-FT (heads, then transformer) | chinese | AP | -0.001 | [-0.009, +0.008] |
| FT lr 2e-5 (transformer, backbone frozen) − LP-FT (heads, then transformer) | chinese | AP50 | +0.002 | [-0.009, +0.014] |
| FT lr 2e-5 (transformer, backbone frozen) − LP-FT (heads, then transformer) | chinese | AP75 | -0.006 | [-0.020, +0.011] |
| FT lr 2e-5 (transformer, backbone frozen) − LP-FT (heads, then transformer) | chinese | head recall | -0.010 | [-0.029, +0.009] |
| FT lr 2e-5 (transformer, backbone frozen) − LP-FT (heads, then transformer) | chinese | head precision | +0.025 * | [+0.006, +0.044] |
| FT lr 2e-5 (transformer, backbone frozen) − LP-FT (heads, then transformer) | chinese | helmet recall | +0.022 * | [+0.012, +0.031] |
| FT lr 2e-5 (transformer, backbone frozen) − LP-FT (heads, then transformer) | chinese | helmet precision | +0.028 * | [+0.012, +0.045] |
| FT lr 2e-5 (transformer, backbone frozen) − LP-FT (heads, then transformer) | industrial | AP | -0.036 * | [-0.080, -0.001] |
| FT lr 2e-5 (transformer, backbone frozen) − LP-FT (heads, then transformer) | industrial | AP50 | -0.070 * | [-0.092, -0.043] |
| FT lr 2e-5 (transformer, backbone frozen) − LP-FT (heads, then transformer) | industrial | AP75 | -0.019 | [-0.092, +0.040] |
| FT lr 2e-5 (transformer, backbone frozen) − LP-FT (heads, then transformer) | industrial | head recall | -0.056 | [-0.138, +0.013] |
| FT lr 2e-5 (transformer, backbone frozen) − LP-FT (heads, then transformer) | industrial | head precision | -0.135 * | [-0.166, -0.091] |
| FT lr 2e-5 (transformer, backbone frozen) − LP-FT (heads, then transformer) | industrial | helmet recall | +0.020 | [+0.000, +0.049] |
| FT lr 2e-5 (transformer, backbone frozen) − LP-FT (heads, then transformer) | industrial | helmet precision | -0.137 * | [-0.220, -0.060] |
| FT lr 2e-5 (transformer, backbone frozen) − FT lr 1e-4 (transformer, backbone frozen) | ALL | AP | +0.018 * | [+0.010, +0.025] |
| FT lr 2e-5 (transformer, backbone frozen) − FT lr 1e-4 (transformer, backbone frozen) | ALL | AP50 | +0.014 * | [+0.005, +0.023] |
| FT lr 2e-5 (transformer, backbone frozen) − FT lr 1e-4 (transformer, backbone frozen) | ALL | AP75 | +0.024 * | [+0.011, +0.037] |
| FT lr 2e-5 (transformer, backbone frozen) − FT lr 1e-4 (transformer, backbone frozen) | ALL | head recall | -0.015 * | [-0.028, -0.002] |
| FT lr 2e-5 (transformer, backbone frozen) − FT lr 1e-4 (transformer, backbone frozen) | ALL | head precision | +0.016 * | [+0.001, +0.029] |
| FT lr 2e-5 (transformer, backbone frozen) − FT lr 1e-4 (transformer, backbone frozen) | ALL | helmet recall | +0.041 * | [+0.032, +0.051] |
| FT lr 2e-5 (transformer, backbone frozen) − FT lr 1e-4 (transformer, backbone frozen) | ALL | helmet precision | +0.028 * | [+0.017, +0.040] |
| FT lr 2e-5 (transformer, backbone frozen) − FT lr 1e-4 (transformer, backbone frozen) | chinese | AP | +0.018 * | [+0.010, +0.024] |
| FT lr 2e-5 (transformer, backbone frozen) − FT lr 1e-4 (transformer, backbone frozen) | chinese | AP50 | +0.015 * | [+0.006, +0.024] |
| FT lr 2e-5 (transformer, backbone frozen) − FT lr 1e-4 (transformer, backbone frozen) | chinese | AP75 | +0.023 * | [+0.009, +0.035] |
| FT lr 2e-5 (transformer, backbone frozen) − FT lr 1e-4 (transformer, backbone frozen) | chinese | head recall | -0.012 | [-0.028, +0.001] |
| FT lr 2e-5 (transformer, backbone frozen) − FT lr 1e-4 (transformer, backbone frozen) | chinese | head precision | +0.013 | [-0.003, +0.028] |
| FT lr 2e-5 (transformer, backbone frozen) − FT lr 1e-4 (transformer, backbone frozen) | chinese | helmet recall | +0.041 * | [+0.031, +0.051] |
| FT lr 2e-5 (transformer, backbone frozen) − FT lr 1e-4 (transformer, backbone frozen) | chinese | helmet precision | +0.022 * | [+0.012, +0.032] |
| FT lr 2e-5 (transformer, backbone frozen) − FT lr 1e-4 (transformer, backbone frozen) | industrial | AP | +0.018 | [-0.019, +0.059] |
| FT lr 2e-5 (transformer, backbone frozen) − FT lr 1e-4 (transformer, backbone frozen) | industrial | AP50 | +0.013 | [-0.033, +0.063] |
| FT lr 2e-5 (transformer, backbone frozen) − FT lr 1e-4 (transformer, backbone frozen) | industrial | AP75 | +0.046 | [-0.015, +0.106] |
| FT lr 2e-5 (transformer, backbone frozen) − FT lr 1e-4 (transformer, backbone frozen) | industrial | head recall | -0.028 | [-0.070, +0.020] |
| FT lr 2e-5 (transformer, backbone frozen) − FT lr 1e-4 (transformer, backbone frozen) | industrial | head precision | -0.069 * | [-0.105, -0.033] |
| FT lr 2e-5 (transformer, backbone frozen) − FT lr 1e-4 (transformer, backbone frozen) | industrial | helmet recall | +0.126 * | [+0.048, +0.193] |
| FT lr 2e-5 (transformer, backbone frozen) − FT lr 1e-4 (transformer, backbone frozen) | industrial | helmet precision | -0.004 | [-0.091, +0.085] |

![test results](fig_test_results.png)

![validation](fig_validation.png)
