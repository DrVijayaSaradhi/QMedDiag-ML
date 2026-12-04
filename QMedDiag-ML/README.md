# QMedDiag-ML

**Trust Aware Quantum Inspired Feature Encoding and Kernel Learning for Calibrated Early Disease Risk Prediction from High Dimensional Clinical Data**

QMedDiag-ML is a research implementation of leakage-aware clinical tabular classification with sparse PCA, deterministic sine–cosine encoding, normalized overlap kernels, class-weighted neural prediction, calibration, predictive uncertainty and model-agnostic SHAP. All operations run on classical CPU/GPU hardware; no quantum circuits, quantum simulators or quantum speedup are assumed.

## Installation

Python 3.10+ (Python 3.10/3.11 recommended for the paper-era environment). In the repository root:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pytest -q
```

Install a CUDA-compatible PyTorch wheel from https://pytorch.org if GPU execution is desired. For the core only, `pip install -e .` suffices. For all baselines, explanations and PostgreSQL access, `pip install -e '.[full,dev]'`. The dependencies are version-bounded rather than locking this release to an untested paper-era dependency combination. See `docs/VALIDATION.md` for the environment actually used for testing.

## Quick start (artificial data only)

```bash
python -m qmeddiag run --dataset synthetic --profile smoke --output outputs/smoke --device cpu --robust --report
```

The synthetic dataset contains artificial groups, labels and measurements; results do **not** represent clinical experiments. No patient-level clinical data, clinical checkpoints or manuscript result values are embedded in the program. The synthetic dataset is generated on demand, and its output is clearly tagged in the run manifest and plots.

## Datasets

| Dataset | Source | Prediction target |
|---|---|---|
| MIMIC-IV v2.2 | https://physionet.org/content/mimiciv/2.2/ | In-hospital mortality after the first 24 hours of ICU stay |
| Parkinson's Disease Classification (UCI 470) | https://archive.ics.uci.edu/dataset/470/parkinson+s+disease+classification | PD versus healthy control, grouped by subject |
| Differentiated Thyroid Cancer Recurrence (UCI 915) | https://archive.ics.uci.edu/dataset/915/differentiated+thyroid+cancer+recurrence | Binary recurrence risk |

The Parkinson's archive has a grouping header above the real header and is distributed as a RAR within the ZIP. Automatic extraction uses `rarfile` with a suitable installed RAR backend (unrar, unar or compatible bsdtar/7-Zip). If unavailable, manually extract `pd_speech_features.csv` to `data/`. The 754 attributes reported by UCI include the subject identifier; the loader removes it and retains the actual 753 predictors, including gender. All three recordings stay together. Identical recordings belonging to the same subject are not discarded. The thyroid loader conservatively groups exact duplicate complete records; audits report actual unique groups. `--thyroid-mode pretreatment` drops `Response`; confirm that all remaining staging, pathology and risk features are available at the intended clinical index time before describing the task as early prediction.

```bash
python -m qmeddiag download --dataset all
python -m qmeddiag audit --dataset parkinsons --csv data/pd_speech_features.csv
python -m qmeddiag audit --dataset thyroid --csv data/Thyroid_Diff.csv
python -m qmeddiag run --dataset parkinsons --csv data/pd_speech_features.csv --profile standard --output outputs/pd --report
python -m qmeddiag run --dataset thyroid --csv data/Thyroid_Diff.csv --profile standard --thyroid-mode pretreatment --output outputs/thyroid --report
```

If the network download fails, use the official links above and specify the local CSV explicitly. Source archive retrieval and full clinical runs were not possible in the offline development environment.

### MIMIC-IV (credentialed data only)

Obtain approval, complete required training and sign the data use agreement at PhysioNet. Load the authorized v2.2 files into PostgreSQL using the MIT-LCP mimic-code repository, with `mimiciv_hosp`, `mimiciv_icu`, and the derived `charlson` concept in `mimiciv_derived`. See `sql/README.md` for exact prerequisites, default clinical mappings, and validation requirements. Do not transmit restricted clinical data or derived patient artifacts to third parties, public repositories, or cloud services not permitted by the DUA.

```bash
# Optional: inspect generated SQL without connecting to the database.
python -m qmeddiag prepare-mimic --sql-only --out outputs/mimic_extract.sql
# Authorized local PostgreSQL instance; use a secure credential store/.pgpass.
export MIMIC_DSN='dbname=mimic user=YOUR_USER host=localhost'
python -m qmeddiag prepare-mimic --out data/mimic_24h.csv
python -m qmeddiag audit --dataset mimic --csv data/mimic_24h.csv
python -m qmeddiag run --dataset mimic --csv data/mimic_24h.csv --profile publication --trials 0 --output outputs/mimic_fixed --report
```

The 405-column schema is implemented; actual cohort counts and feature definitions must be audited before claiming reproduction. The default selects the first observed ICU stay per patient. Use `--strict-first-admission` if the first recorded hospital admission must contain that ICU stay. The latter makes prior-hospitalization comorbidity indicators unavailable/zero for most or all patients, exposing the manuscript ambiguity rather than using index-discharge diagnosis codes. The SQL has not been executed against a live authorized PostgreSQL instance in this environment.

## Execution profiles

| Profile | Purpose | Default settings |
|---|---|---|
| smoke | Functional testing | 3 outer/2 inner folds, 1 repeat, 4 epochs, no search, 5 MC passes, shortened SPCA |
| standard | Initial experimentation | 5 outer/3 inner folds, 1 repeat/seed, 50 epochs, 3 search trials, 30 MC passes |
| publication | Full research protocol | 5 outer/3 inner folds, 5 repeats (UCI) / 5 model seeds (MIMIC), 100 epochs, 60 trials per evaluated model per outer split, 30 MC passes, 2,000 bootstrap resamples |

Use `--profile publication --trials 0` for the manuscript's fixed defaults rather than re-tuning. The full nested search is expensive: each trial refits preprocessing, Sparse PCA and the classifier on inner training partitions. `--trials`, `--epochs`, `--folds`, `--repeats`, `--seed` and `--config` are available to override settings. YAML examples are in `configs/`; unspecified fields inherit the selected dataset and profile settings. Actual screened dimensions can be smaller than the requested `r/k`; no artificial feature padding is performed.

### Run all comparisons

```bash
python -m qmeddiag run --dataset thyroid --profile publication --suite full \
  --output outputs/thyroid_full --robust --explain-all --learning-curve --report --save-models
```

`--suite` choices: core, baselines, kernels, ablation, full. Select individual models using `--variants qmed,logistic,kernel_rbf,no_calibration`. Run `python -m qmeddiag run --help` for details. For `--explain` only the first outer fold is explained; `--explain-all` explains sampled held-out patients in each fold and creates cross-fold SHAP rank stability reports. Kernel SHAP can be expensive. Use `--save-models` for local CPU-portable joblib bundles; load only trusted artifacts. `--report` creates plots/tables; regenerate from a completed run:

```bash
python -m qmeddiag report --run-dir outputs/thyroid_full --dpi 600
```

### Baseline IDs

`logistic`, `svm`, `rf`, `gb`, `xgboost`, `lightgbm`, `catboost`, `mlp`, `tabnet`, `saint`, `fttransformer`, `tabtransformer`. Tree methods use their respective libraries. Deep tabular baselines are self-contained reference-style implementations, **not byte-identical official implementations**: TabNet uses sparsemax and layer-normalized GLU blocks; SAINT uses column attention and row summaries with fixed training anchors at inference; FT-Transformer uses feature-specific numeric tokens; TabTransformer contextualizes categorical one-hot groups and concatenates numerical variables. For all-numerical datasets TabTransformer becomes its numeric branch with a constant token. Exact official-package benchmarks require replacing these with the manuscript's original implementations. Conventional baselines use the common preprocessed input; set `baseline_screened: true` to share supervised screening. The kernel comparison uses the same SPCA representation and training prototype indices as QMedDiag-ML; linear and polynomial variants use dimension-scaled inner products, RBF a dimension-scaled bandwidth, and RFF uses 2k random features. The ordinary multi-frequency trigonometric comparator uses two frequencies on a deterministic subset to match the 2k budget. The 128–64 head is held fixed for matched publication comparisons. Search settings and actual dimensions are exported.

### Ablation IDs

`no_missingness`, `no_screening`, `no_compression`, `no_encoding`, `no_normalization`, `no_kernel`, `no_class_weight`, `no_calibration`, `no_uncertainty`. Together with `qmed` these are ten configurations. Ablations inherit the selected QMedDiag settings; normalization is constant rescaling for paired sine/cosine terms. `no_calibration`/`no_uncertainty` reuse the fitted predictor. The former fits a new decision threshold on uncalibrated validation probabilities; the latter simply omits uncertainty (point predictions must remain identical).

## Technical details

- Partition patients before data-dependent fitting; group-average recording predictions. Variance threshold 0.01, Pearson pruning 0.90, MI ranking (3 neighbors), Sparse PCA L1 1.0 with ridge projection 0.01. Numeric scaling uses training median/IQR; constant or zero-IQR inputs use a finite fallback, binary flags are not scaled. Missingness masks are preserved when informative.
- Deterministic encoding `phi(z) = [sin(alpha*z), cos(alpha*z)] / ||phi||`, alpha 0.75. Prototype similarities are inner products; class-stratified k-means++ selects 512 MIMIC prototypes, smaller cohorts use all inner/final training records. No full large Gram matrix is constructed.
- MLP hidden sizes 128/64; ReLU, dropout 0.3, weighted BCE, Xavier, Adam 0.001, weight decay 1e-4, gradient clipping 1.0. Natural class proportions are maintained; no oversampling plus class weights double-counting.
- Temperature is learned on fixed validation data or inner OOF predictions by group-level NLL. Nested training uses the median best epoch selected in inner folds for full outer-train refitting. Deterministic calibrated predictions and raw stochastic dropout variance/entropy/MI are reported separately. Optional isotonic calibration maps patient-mean probability; the current SHAP implementation supports temperature/no-calibration only.
- Risk categories use validation probability quantiles and a high-uncertainty review flag (90th validation uncertainty percentile). These are exploratory thresholds, not clinically validated triage cutoffs. The predicted binary class uses validation macro-F1 optimization unless fixed threshold is configured.
- AUPRC is average precision; trapezoidal PR-AUC is separate. ECE uses 15 equal-mass bins, plus 10 equal-width bin sensitivity. Repeat metrics pool outer held-out patients before computing mean/SD. Paired patient bootstrap and DeLong tests use predictions averaged over repeats, conditional on the fitted models; uncertainty of retraining is not captured by these tests. Holm correction is applied across the tested comparisons per p-value method. Single-repeat SD is undefined (NaN), not zero.
- Robustness uses IQR-scaled Gaussian noise, random feature masking, feature-group masking, prevalence resampling, and an optional learning curve. All perturbations apply to held-out records; risk thresholds are not refitted on test data. DCA is exploratory.
- Global/patient SHAP explains the original input through the deterministic full pipeline with training-only backgrounds. Multi-record patient attributions average recording-level attributions under temperature scaling. Categorical values in the SHAP transport matrix are category codes, not continuous clinical measurements. Selected-feature Kernel SHAP is approximate; do not infer causation. The reported additivity residual is an audit, not a claim of explanation correctness.

## Outputs

Each run uses a new directory with `manifest.json`, `splits.csv`, `inner_splits.csv`, `effective_configs.csv`, `tuning.csv` (if tuned), `fold_metrics.csv`, `predictions.csv`, `dimensions.csv`, `history.csv`, `robustness.csv` (if requested), optional local serialized models and SHAP explanations, plus `tables/` and `figures/` when reported. Figures are PNG/PDF/SVG, 600 DPI by default (smoke CLI uses 150 DPI). Optional SHAP exports include patient attributions, grouped feature importance, beeswarm and waterfall plots. Runtime records include time including/excluding search, deterministic and MC inference time, sampled process RSS and peak CUDA allocation. Process RSS is not model-exclusive allocation. `manifest.json` includes environment, actual cohort audit and status; failed runs include a traceback and cannot be mistaken for successful runs.

## Repository layout

- `qmeddiag/`: loaders, preprocessing, representation, neural/classical models, calibration, statistics, experimental runner, explanations, reporting and CLI.
- `sql/`: explicit MIMIC extraction query and feature dictionary.
- `configs/`: reproducible YAML settings.
- `notebooks/QMedDiag_Colab.ipynb`: setup and synthetic/UCI workflow.
- `tests/`: functional and numerical tests.
- `docs/`: validation, deviations and manuscript-reference scores (never used as predictions).

## Research-use limitations and reproducibility

This package is research software, not a medical device or a validated clinical decision support system. The source manuscript ends at Section 5.1, so later experiment definitions not supplied were operationalized explicitly in `docs/IMPLEMENTATION_NOTES.md`. No external or prospective clinical validation has been performed. Clinical performance, statistical significance, cohort size and manuscript result reproduction must be independently established using the authorized data. No clinical result is manufactured or assumed. Before publication, audit the item dictionary, event availability, exact cohort selection, UCI duplicate handling, disease-stage evidence, and official-baseline equivalence. The UCI case-control dataset does not establish early-stage Parkinson's diagnosis by itself.

## Dataset acknowledgments

Johnson et al., MIMIC-IV v2.2, https://doi.org/10.13026/6mm1-ek67; MIT-LCP mimic-code, https://github.com/MIT-LCP/mimic-code. Sakar et al., Parkinson's Disease Classification, https://doi.org/10.24432/C5MS4X. Borzooei and Tarokhian, Differentiated Thyroid Cancer Recurrence, https://doi.org/10.24432/C5632J. Observe the datasets' separate licenses and restrictions. No code publication license has been selected on behalf of the researcher; choose one before public redistribution.
