# Adult Census Income Prediction

An end-to-end machine-learning classification project using the **UCI Adult Census Income dataset**. The goal is to predict whether a person's reported annual income is above **$50K** based on demographic and employment-related attributes.

> **Purpose:** Educational and portfolio demonstration only. This model should not be used to make decisions about individuals in employment, lending, insurance, public services, or other consequential settings.

## Project overview

This project follows a complete machine-learning workflow:

1. Load and inspect the Census dataset.
2. Clean whitespace, identify missing values, and remove exact duplicate rows.
3. Explore target distribution and relationships between features and income.
4. Split the data into training and test sets using stratification.
5. Build a preprocessing pipeline for numerical and categorical features.
6. Train and compare Logistic Regression and Random Forest classifiers.
7. Tune Logistic Regression hyperparameters with five-fold cross-validation.
8. Evaluate models using accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, and ROC curve.
9. Explore model coefficients, permutation importance, classification thresholds, and prediction errors.
10. Save the fitted preprocessing-and-model pipeline using Joblib.

## Dataset

- **Name:** Adult / Census Income
- **Source:** [UCI Machine Learning Repository – Adult](https://archive.ics.uci.edu/dataset/2/adult)
- **Target:** `income`
  - `<=50K` is encoded as `0`
  - `>50K` is encoded as `1`
- **Original dataset columns:** 15, including the target.
- **Records after exact duplicate removal in this notebook:** 32,537.

The notebook downloads `adult.data` from the UCI dataset hosting URL. If that URL changes, download the dataset from the UCI page and update the path in the notebook.

## Repository structure

```text
adult-census-income-prediction/
│
├── adult-census-income-prediction.ipynb
│
├── models/
│   └── adult_income_logistic_pipeline.joblib
│
├── reports/
│   ├── README.md
│   |
│   └── figures/
│       ├── income_class_distribution.png
│       ├── numerical_feature_distributions.png
│       ├── correlation_heatmap.png
│       ├── model_comparison.png
│       ├── confusion_matrix.png
│       └── roc_curve.png
│
├── requirements.txt
└── README.md
```

The `reports/` files and figure names above are a recommended organisation. Add the report and images after exporting the relevant charts from your notebook. Do not leave empty placeholder images in the repository.

## Tools and libraries

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook / Google Colab

## Data preparation and modelling

### Cleaning
- Loaded the data with explicit column names.
- Interpreted `?` markers as missing values.
- Removed leading and trailing spaces from text values.
- Removed 24 exact duplicate rows, leaving 32,537 records.
- Kept missing-value imputation inside the training pipeline to avoid leakage from the test data.

### Preprocessing
- Numerical features: median imputation and standard scaling.
- Categorical features: most-frequent imputation and one-hot encoding.
- Used a stratified 80/20 train-test split with a fixed random seed.
- Used scikit-learn Pipelines and ColumnTransformer to keep preprocessing consistent.

### Models
- Logistic Regression with balanced class weights.
- Random Forest with balanced-subsample class weights.
- GridSearchCV with stratified five-fold cross-validation to tune Logistic Regression's `C` parameter using F1-score.

## Model results

The following are the recorded test-set results from the notebook. The positive class is `>50K`.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline Logistic Regression | 0.8090 | 0.5684 | 0.8610 | 0.6848 | 0.9099 |
| Random Forest | 0.8422 | 0.6296 | 0.8380 | 0.7190 | 0.9213 |
| Tuned Logistic Regression | 0.8092 | 0.5688 | 0.8597 | 0.6846 | 0.9097 |

**Cross-validation result:** The best Logistic Regression parameter was `C = 10.0`, with a mean cross-validation F1-score of `0.6799`.

### Interpretation

- Random Forest achieved the strongest recorded test-set F1-score and ROC-AUC among the three evaluated models.
- The tuned Logistic Regression did not improve meaningfully over the baseline Logistic Regression on the held-out test set.
- For the tuned Logistic Regression, the `>50K` class had precision of approximately 0.57 and recall of approximately 0.86 at the default 0.50 threshold.
- The model's threshold changes the precision-recall trade-off. The notebook compares thresholds from 0.30 to 0.70.
- Permutation importance for the tuned Logistic Regression ranked `marital_status` as the most influential original feature by mean decrease in F1-score in this evaluation. This is a model-specific association, not a causal finding.

**Model artifact note:** The notebook saves the tuned Logistic Regression pipeline as `adult_income_logistic_pipeline.joblib`. Although Random Forest had better recorded test metrics, the saved artifact is the tuned Logistic Regression model. This README reports that distinction rather than presenting the saved model as the overall best-performing model.

## How to run

### 1. Clone the repository

```bash
git clone <your-github-repository-url>
cd adult-census-income-prediction
```

### 2. Create and activate a virtual environment (optional but recommended)

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Open the notebook

```bash
jupyter notebook
```

Open `adult-census-income-prediction.ipynb` and run the cells from top to bottom. You can also upload the notebook to Google Colab.

## Using the saved model

The saved Joblib artifact contains the fitted preprocessing pipeline and Logistic Regression estimator. Example:

```python
import joblib
import pandas as pd

model = joblib.load("models/adult_income_logistic_pipeline.joblib")

# Provide a DataFrame with the same input columns used during training.
# Replace this example with a real input record.
prediction = model.predict(input_data)
probability = model.predict_proba(input_data)[:, 1]
```

Only load Joblib files from sources you trust. Pickle-based formats can execute code when loaded.

## Reports folder: what to include

Use `reports/` for outputs that help someone understand the analysis without running every notebook cell:

- `model_evaluation.md`: model comparison table, cross-validation result, confusion matrix interpretation, threshold analysis, and final model-selection explanation.
- `figures/`: exported charts such as target distribution, key EDA plots, correlation heatmap, model comparison, confusion matrix, and ROC curve.
- Optional `eda_summary.md`: a short summary of the strongest descriptive patterns observed in the dataset.

Keep the notebook as the reproducible analysis source. Reports should summarise the important findings rather than duplicate every code cell.

## Limitations and responsible use

- The Adult dataset is historical and may not represent current populations or economic conditions.
- Income is simplified into two classes, which loses detail.
- The dataset contains sensitive attributes, including race and sex.
- Predictive patterns can reflect historical social inequalities and sampling effects.
- Model feature importance and coefficients describe associations learned by the model; they do not establish causation.
- Overall metrics do not establish that model performance is fair across demographic groups. A dedicated fairness analysis would be required before even considering any real-world use.
- The model is intended for learning and portfolio demonstration, not individual-level decisions.

## Author
-Author: NC Chandrakant GitHub: (https://github.com/chandrakant-nc) LinkedIn: (https://www.linkedin.com/in/nc-chandrakant-743688272/)
This repository is part of my Data Analytics and Machine Learning portfolio.
