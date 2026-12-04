# Validation report

## Verified locally (synthetic data and format fixtures only)

Final pytest output:
```
...................................                                      [100%]
35 passed in 11.19s
```

The 35 tests cover grouped splitting, training-only preprocessing, QFE unit norm and cosine-kernel identity, prototype allocation, all 28 named configurations (including 12 baselines, six alternative kernels, nine component removals and the full model), calibration/statistics, CSV schema fixtures, MIMIC SQL schema and landmark guards, end-to-end nested CV, robustness, serialized model loading, and report generation.

Separate executed smoke check:
```
Optuna trial count: 1 value 0.42063492063492064
SHAP audit: {'patients': 2, 'max_additivity_residual': 0.0}
```

Synthetic results above are functional verification only, not clinical performance.

## Tested environment

Python: 3.13.5 (Linux); CPU only.

| Package | Version |
|---|---|
| numpy | 2.3.5 |
| scipy | 1.17.0 |
| pandas | 2.2.3 |
| scikit-learn | 1.8.0 |
| torch | 2.10.0+cpu |
| xgboost | 3.1.3 |
| lightgbm | 4.6.0 |
| catboost | 1.2.8 |
| optuna | 4.8.0 |
| shap | 0.50.0 |
| matplotlib | 3.10.8 |
| pytest | 9.0.2 |
| psutil | 7.2.2 |
| joblib | 1.5.3 |
| PyYAML | 6.0.3 |

## Not executed / blockers

- External DNS resolution was unavailable; the two UCI downloads were not completed. Loaders were exercised on representative local format fixtures, not official clinical files.
- Full MIMIC-IV requires PhysioNet credentials, authorized local data and PostgreSQL. The generated SQL and 405-feature contract were inspected/tested, not executed against the live database.
- No clinical performance, published metric, GPU execution, full 60-trial publication-scale run, Colab session or exact official baseline equivalence is claimed.
- No original complete MIMIC item dictionary or Section 5.2+ results were supplied; operational choices and limitations are documented in IMPLEMENTATION_NOTES.md and sql/README.md.

Run `python -m pytest -q` and the README smoke command to repeat local tests.
