# AMEX Data Science Project

A comprehensive data science project for AMEX customer analysis and modeling.

## Environment Setup

### Prerequisites
- Python 3.11+ (via uv, conda, or system Python)

### Option A: Using `uv` (Recommended - Fastest)

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment
uv venv --python 3.11
source .venv/bin/activate

# Install dependencies
uv pip install -r requirements.txt
```

### Option B: Using Conda (Miniconda)

```bash
# Create conda environment
conda create -n amex python=3.11 -y
conda activate amex

# Install dependencies
pip install -r requirements.txt
```

### Option C: Using pip (System Python)

```bash
# Create virtual environment
python3.11 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Project Structure

```
amex/
├── data/              # Raw and processed data files
│   ├── campus_challenge_r1_data.csv    # Main dataset (53 MB)
│   └── feature_description.csv          # Feature definitions
├── notebooks/         # Jupyter notebooks for EDA and experiments
├── src/               # Reusable Python modules
│   ├── __init__.py
│   ├── load.py        # Data loading & caching
│   ├── clean.py       # Data cleaning & preprocessing
│   ├── transform.py   # Feature engineering
│   └── model.py       # Model building & evaluation
├── outputs/           # Generated submission files & predictions
├── reports/           # Analysis reports & visualizations
│   ├── eda_report.html
│   ├── data_audit.md
│   ├── feature_pnl_map.md
│   └── experiment_log.md
├── requirements.txt   # Python dependencies
└── README.md          # This file
```

## Quick Start

### 1. Activate Environment
```bash
source .venv/bin/activate
```

### 2. Start JupyterLab
```bash
jupyter lab
```

### 3. Generate Initial EDA Report
```python
from src.load import load_data
import ydata_profiling

df = load_data()
profile = ydata_profiling.ProfileReport(df, minimal=False)
profile.to_file("reports/eda_report.html")
```

## Key Packages & Their Purpose

| Package | Purpose |
|---------|---------|
| **pandas** | DataFrame manipulation and analysis |
| **numpy** | Numerical computing & arrays |
| **scipy** | Statistical distributions & tests |
| **scikit-learn** | Scaling, clustering, ML models |
| **pyarrow** | Fast parquet caching (53 MB CSV → instant loads) |
| **matplotlib/seaborn** | Data visualization |
| **openpyxl/xlsxwriter** | Excel submission template handling |
| **missingno** | Missingness pattern visualization |
| **ydata-profiling** | Automated EDA reports |
| **statsmodels** | Advanced statistical methods |
| **polars** | Optional faster DataFrame alternative |
| **lightgbm** | Gradient boosting models |
| **jupyterlab** | Interactive notebook environment |

## Workflow

### Phase 1: Data Loading & Caching
- Load CSV with pandas
- Cache to parquet for fast subsequent reads

### Phase 2: EDA & Data Profiling
- Analyze distributions, correlations, missingness patterns
- Generate automated reports with ydata-profiling

### Phase 3: Missingness Analysis
- Identify structured block patterns
- Develop imputation strategies

### Phase 4: Feature Engineering & Segmentation
- Scale features (StandardScaler/RobustScaler)
- Persona segmentation (k-means/GMM)
- Engineer new features

### Phase 5: Modeling & Validation
- Train surrogate models (XGBoost, LightGBM)
- Ranking-based evaluation (Spearman correlation)
- Generate predictions

## Notes

- The 53 MB CSV is best cached to parquet for iteration speed
- Spearman correlations are preferred (ranking-based relationships)
- The submission template format must be preserved
- Check `knowledge.md` for project context and insights
