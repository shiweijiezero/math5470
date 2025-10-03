# Home Credit Default Risk Prediction

A machine learning project for credit default risk prediction using AutoGluon.

## Project Overview

This project is based on the Kaggle [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) competition, aiming to predict loan default risk. By analyzing customer information, credit history, repayment behavior, and other multi-dimensional data, we build a default prediction model.

## Core Technologies

- **AutoML Framework**: AutoGluon - Automated model selection and ensemble
- **Feature Engineering**: Multi-table joins, time series features, interaction features
- **Model Ensemble**: GBM, CatBoost, Random Forest, Neural Network, and more
- **Evaluation Metric**: ROC-AUC

## Data Setup

### Download Data from Kaggle

**IMPORTANT**: Data files must be downloaded from Kaggle and placed in the `data/` directory.

1. Visit [Home Credit Default Risk Data Page](https://www.kaggle.com/c/home-credit-default-risk/data)
2. Download the following CSV files:
   - `application_train.csv` - Training dataset (main table)
   - `application_test.csv` - Test dataset (main table)
   - `bureau.csv` - Credit bureau data
   - `bureau_balance.csv` - Credit bureau balance data
   - `previous_application.csv` - Previous application records
   - `POS_CASH_balance.csv` - POS and cash loan balances
   - `installments_payments.csv` - Installment payment history
   - `credit_card_balance.csv` - Credit card balance data

3. Create a `data/` folder in the project root and place all CSV files inside:

```
math5470/
├── data/                          # Data directory (create manually)
│   ├── application_train.csv
│   ├── application_test.csv
│   ├── bureau.csv
│   ├── bureau_balance.csv
│   ├── previous_application.csv
│   ├── POS_CASH_balance.csv
│   ├── installments_payments.csv
│   └── credit_card_balance.csv
├── 1_feature_engineering.py
├── 2_train_model.py
├── 3_analyze_results.py
├── utils.py
├── pyproject.toml
└── README.md
```

### Data Tables Description

| Table | Description | Primary Key |
|-------|-------------|-------------|
| application_train/test | Main application table with customer and loan information | SK_ID_CURR |
| bureau | Credit history from other financial institutions | SK_ID_BUREAU |
| bureau_balance | Monthly balance data from credit bureau | - |
| previous_application | Previous loan applications at Home Credit | SK_ID_PREV |
| POS_CASH_balance | Monthly balance of POS and cash loans | - |
| installments_payments | Historical installment payment records | - |
| credit_card_balance | Monthly credit card balance | - |

## Project Structure

```
.
├── data/                          # Data directory (download from Kaggle)
├── autogluon_models/              # Trained models (auto-generated)
├── utils.py                       # Utility functions
├── 1_feature_engineering.py       # Feature engineering script
├── 2_train_model.py              # Model training script
├── 3_analyze_results.py          # Results analysis script
├── pyproject.toml                # Project dependencies
├── train_features.csv            # Training features (generated)
├── test_features.csv             # Test features (generated)
├── submission.csv                # Kaggle submission file (generated)
└── README.md                     # Project documentation
```

## Implementation Details

### 1. Feature Engineering (1_feature_engineering.py)

Feature engineering is the core of this project, including the following steps:

#### Main Table Features
- **Time Features**: Convert days to years (age, employment years, etc.)
- **Ratio Features**:
  - Debt-to-Income Ratio (DTI): Monthly payment as percentage of income
  - Credit-to-Income Ratio: Loan amount relative to annual income
  - Annuity Income Ratio: Monthly payment relative to monthly income
  - Down Payment Ratio: Down payment as percentage of goods price
- **Domain Knowledge Features**:
  - Credit term estimation
  - Employment stability score
  - Family income burden
  - External score combinations

#### Multi-Table Aggregation Features

**Smart Aggregation Strategy**: Select appropriate statistics based on field types
- Amount fields (AMT_*): mean, max, sum
- Count fields (CNT_*): sum, max
- Days fields (DAYS_*): max, min, mean
- Ratio fields (RATIO, RATE): mean, median

**Processing for Each Auxiliary Table**:

1. **Bureau (Credit Bureau Data)**
   - Credit active status score
   - Credit utilization rate
   - Overdue penalty score
   - Credit history length score
   - Comprehensive credit score

2. **Previous Application**
   - Application success rate
   - Difference between applied and approved amounts
   - Down payment ratio analysis

3. **POS_CASH Balance**
   - Installment completion status
   - Days Past Due (DPD) statistics

4. **Installments**
   - Payment timeliness score
   - Payment ratio analysis
   - Recent 12 installments behavior

5. **Credit Card**
   - Credit card utilization rate
   - Cash withdrawal ratio
   - Minimum payment ratio
   - Recent 12 months usage pattern

#### Cross-Table Interaction Features
- Current application vs. historical average credit
- Income vs. historical credit relationship
- Total credit activity

**Final Feature Count**: ~800+ features

### 2. Model Training (2_train_model.py)

#### AutoGluon Configuration
- **Evaluation Metric**: ROC-AUC
- **Preset Mode**: medium_quality (adjustable to best_quality)
- **Time Limit**: 3600 seconds (1 hour, adjustable)

#### Model Ensemble
AutoGluon automatically trains and ensembles multiple models:
- **GBM** (LightGBM): Gradient Boosting Machine
- **CAT** (CatBoost): Category-optimized gradient boosting
- **RF** (Random Forest): Random Forest
- **NN_TORCH** (Neural Network): Deep neural network
- **Ensemble**: Weighted ensemble of multiple models

#### Training Pipeline
1. Load and preprocess data
2. Create TabularPredictor
3. Automatic model training and hyperparameter optimization
4. Generate model leaderboard
5. Feature importance analysis
6. Test set prediction

### 3. Results Analysis (3_analyze_results.py)

Comprehensive model analysis and visualization:

#### Model Performance Analysis
- Top 10 models performance comparison
- Training time vs. performance scatter plot
- Prediction speed comparison
- Score distribution histogram

#### Feature Importance Analysis
- Top 30 feature importance ranking
- Cumulative importance curve
- Number of features needed for 80%/90%/95% importance

#### Prediction Distribution Analysis
- Prediction probability distribution
- Statistics by probability bins

## Installation

This project uses Python 3.12 and the `uv` package manager.

```bash
# Install uv (if not already installed)
pip install uv

# Install project dependencies
uv sync
```

Or use pip:
```bash
pip install autogluon seaborn
```

### Main Dependencies
- `autogluon`: AutoML framework
- `pandas`: Data manipulation
- `numpy`: Numerical computing
- `matplotlib`: Data visualization
- `seaborn`: Statistical plots

## Usage

### Step-by-Step Execution (Recommended)

```bash
# Step 1: Feature Engineering (download data to data/ first)
uv run 1_feature_engineering.py

# Step 2: Model Training
uv run 2_train_model.py

# Step 3: Results Analysis
uv run 3_analyze_results.py
```

## Output Files

After running, the following files will be generated:

| File | Description |
|------|-------------|
| `train_features.csv` | Training features |
| `test_features.csv` | Test features |
| `feature_names.txt` | Feature names list |
| `submission.csv` | **Kaggle submission file** |
| `model_leaderboard.csv` | Model performance leaderboard |
| `feature_importance.csv` | Feature importance scores |
| `model_performance_analysis.png` | Model performance visualization |
| `autogluon_models/` | Trained model files |

## Model Performance

Typical results (medium_quality preset):
- **Validation ROC-AUC**: ~0.78-0.79
- **Training Time**: ~30-60 minutes
- **Number of Models**: 15-20 base models + ensemble

Ways to improve performance:
1. Increase training time limit
2. Use `best_quality` preset
3. Tune hyperparameters
4. Add more domain features

## Feature Engineering Highlights

1. **Smart Aggregation**: Select appropriate statistics based on field semantics to avoid redundancy
2. **Domain Knowledge**:
   - Credit scoring system (active status, overdue penalty, utilization)
   - Repayment behavior analysis (timeliness score, payment pattern)
3. **Time Series**: Recent N periods behavior analysis (last 12 installments, last 12 months credit card usage)
4. **Cross-Table Interactions**: Compare current application with historical behavior

## Technical Features

- ✅ **Fully Automated**: AutoGluon handles model selection, hyperparameter tuning, and ensembling
- ✅ **Extensible**: Modular design, easy to add new features
- ✅ **Interpretable**: Feature importance analysis and model performance reports
- ✅ **Production Ready**: Complete data pipeline and error handling

## Requirements

1. **Data Files**: Must download data from Kaggle and place in `data/` directory
2. **Memory**: At least 8GB RAM recommended
3. **Training Time**: Complete pipeline takes 1-2 hours depending on configuration
4. **Disk Space**: Model and feature files require ~2-3GB

## FAQ

**Q: Cannot find data files?**
A: Ensure all CSV files are downloaded from Kaggle and placed in the `data/` directory.

**Q: Training is too slow?**
A: Adjust `TIME_LIMIT` in `2_train_model.py` or use `medium_quality` preset.

**Q: How to improve model performance?**
A: Increase training time, use `best_quality` preset, or add more feature engineering.

**Q: How to view model details?**
A: Run `3_analyze_results.py` to generate detailed analysis reports and visualizations.

## License

This project is for educational and research purposes only.

## Acknowledgments

- Kaggle Home Credit Default Risk Competition
- AutoGluon Team
