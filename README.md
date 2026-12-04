[![DOI](https://zenodo.org/badge/github/1483352964.svg)](https://doi.org/10.5281/zenodo.24828127)
# QMedDiag-ML

## Quantum-Inspired Feature Encoding and Kernel Learning for Calibrated Early Disease Risk Prediction

QMedDiag-ML is a trust-aware, quantum-inspired machine learning framework for calibrated clinical risk prediction using high-dimensional clinical data.

The framework integrates Sparse PCA, deterministic sine–cosine encoding, kernel similarity learning, neural prediction, probability calibration, uncertainty estimation, and SHAP-based explainability.

## Key Features

- Leakage-aware data preprocessing
- Sparse Principal Component Analysis (Sparse PCA)
- Deterministic trigonometric feature encoding
- Normalized kernel similarity learning
- Class-weighted neural network prediction
- Probability calibration
- Predictive uncertainty estimation
- SHAP-based model explainability
- Robustness evaluation
- Multiple machine learning baseline comparisons

## Project Structure

```text

## Project Structure

QMedDiag-ML/
│
├── configs/
│   ├── fixed_method.yaml
│   ├── mimic.yaml
│   ├── parkinsons.yaml
│   ├── synthetic.yaml
│   └── thyroid.yaml
│
├── qmeddiag/
│   ├── __main__.py
│   ├── cli.py
│   ├── config.py
│   ├── datasets.py
│   ├── experiment.py
│   ├── explain.py
│   ├── metrics.py
│   ├── mimic.py
│   ├── models.py
│   ├── preprocessing.py
│   ├── reliability.py
│   ├── report.py
│   ├── representation.py
│   ├── robustness.py
│   ├── splitting.py
│   └── statistics.py
│
├── scripts/
│   └── run_all_experiments.py
│
├── sql/
│   ├── extract_mimic_iv.sql
│   └── feature_dictionary.csv
│
├── pyproject.toml
├── requirements.txt
└── README.md

## Datasets

The framework supports three clinical benchmark datasets.

| Dataset | Prediction Task |
|---|---|
| MIMIC-IV v2.2 | In-hospital mortality prediction |
| Parkinson's Disease Classification | Parkinson's disease classification |
| Differentiated Thyroid Cancer | Cancer recurrence prediction |

### Dataset Sources

- [MIMIC-IV](https://physionet.org/content/mimiciv/2.2/)
- [Parkinson's Disease Classification – UCI](https://archive.ics.uci.edu/dataset/470/parkinson+s+disease+classification)
- [Differentiated Thyroid Cancer Recurrence – UCI](https://archive.ics.uci.edu/dataset/915/differentiated+thyroid+cancer+recurrence)

## Technologies Used

- Python
- PyTorch
- Scikit-learn
- NumPy
- Pandas
- SHAP
- PostgreSQL
- Matplotlib
- Seaborn

## Installation

**Requirements:** Python 3.10 or later. Python 3.10/3.11 is recommended.

Clone the repository:

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment.

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Run the tests:

```bash
python -m pytest -q
```

For GPU execution, install a compatible PyTorch version from [PyTorch](https://pytorch.org/).

## Getting Started

Download the available datasets:

```bash
python -m qmeddiag download --dataset all
```

Audit the Parkinson's dataset:

```bash
python -m qmeddiag audit --dataset parkinsons --csv data/pd_speech_features.csv
```

Run Parkinson's disease classification:

```bash
python -m qmeddiag run --dataset parkinsons --csv data/pd_speech_features.csv --profile standard --output outputs/pd --report
```

Run thyroid cancer recurrence prediction:

```bash
python -m qmeddiag run --dataset thyroid --csv data/Thyroid_Diff.csv --profile standard --thyroid-mode pretreatment --output outputs/thyroid --report
```

## MIMIC-IV Database Setup

MIMIC-IV requires authorized access through PhysioNet.

1. Complete the required training.
2. Obtain dataset access approval.
3. Accept the PhysioNet Data Use Agreement.
4. Load the authorized data into PostgreSQL.
5. Configure the database connection.
6. Execute the extraction and prediction pipeline.

## Model Comparisons

The framework supports comparisons with:

- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM
- CatBoost
- Multi-Layer Perceptron (MLP)
- TabNet
- SAINT
- FT-Transformer
- TabTransformer

## Explainability and Evaluation

The framework provides:

- SHAP feature importance
- Patient-level explanations
- Calibration evaluation
- Accuracy and classification metrics
- ROC-AUC and PR-AUC
- Expected Calibration Error (ECE)
- Predictive uncertainty analysis
- Robustness evaluation
- Statistical comparisons
- Learning curves

## Run All Comparisons

```bash
python -m qmeddiag run --dataset thyroid --profile publication --suite full --output outputs/thyroid_full --robust --explain-all --learning-curve --report --save-models
```

Available suites:

- `core`
- `baselines`
- `kernels`
- `ablation`
- `full`

For additional command options:

```bash
python -m qmeddiag run --help
```

## Output Structure

Each experiment generates a separate output directory containing:

- Model evaluation metrics
- Prediction results
- Training history
- Cross-validation results
- Feature importance
- SHAP explanations
- Robustness analysis
- Statistical evaluation
- Visualization plots
- Experiment configuration and execution details

Figures are saved in PNG, PDF and SVG formats.

## Citation

**QMedDiag-ML: Quantum-Inspired Feature Encoding and Kernel Learning for Calibrated Early Disease Risk Prediction.**

....
