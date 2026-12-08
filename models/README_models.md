# Trained Model: Adult Census Income Prediction

This folder contains the serialized machine-learning model produced by the Adult Census Income Prediction project.

## Model artifact

| Detail | Value |
|---|---|
| File | `adult_income_logistic_pipeline.joblib` |
| Model type | Logistic Regression |
| Task | Binary classification |
| Positive class | `>50K` (encoded as `1`) |
| Negative class | `<=50K` (encoded as `0`) |
| Hyperparameter selected | `C = 10.0` |
| Cross-validation | Stratified 5-fold cross-validation |
| Model-selection metric | F1-score |
| Best mean cross-validation F1-score | `0.6799` |
| Class weighting | `balanced` |
| Maximum iterations | `2000` |
| Random state | `42` |

## What is saved in the file?

The `.joblib` file stores the **fitted scikit-learn Pipeline**, not just the Logistic Regression estimator.

The pipeline contains:

1. **Numerical preprocessing**
   - Missing-value imputation using the median.
   - Feature scaling using `StandardScaler`.

2. **Categorical preprocessing**
   - Missing-value imputation using the most frequent category.
   - One-hot encoding using `OneHotEncoder(handle_unknown="ignore")`.

3. **Classifier**
   - Tuned Logistic Regression model.
   - `C = 10.0`.
   - `class_weight="balanced"`.

Because preprocessing is included in the saved pipeline, new input records are transformed using the same fitted preprocessing steps used during training.

## Expected input features

Pass a pandas DataFrame containing these input columns, with the same meanings and compatible value formats as the training data:

```text
age
workclass
fnlwgt
education
education_num
marital_status
occupation
relationship
race
sex
capital_gain
capital_loss
hours_per_week
native_country
```

Do not include the target column `income` in the prediction input.

The pipeline handles missing values in numerical and categorical input columns. Unknown categorical values are handled by the one-hot encoder with `handle_unknown="ignore"`.

## Load the model

Run this Python code from the repository root:

```python
import joblib

model_path = "models/adult_income_logistic_pipeline.joblib"

model = joblib.load(model_path)

print("Model loaded successfully.")
```

Only load Joblib files from sources you trust. Joblib uses Python pickle-based serialization, which can execute code when a file is loaded.

## Generate predictions

`predict()` returns the predicted class:
- `0` means `<=50K`
- `1` means `>50K`

`predict_proba()` returns the estimated probability for each class. The second probability column represents class `1` (`>50K`).

```python
# input_data must be a pandas DataFrame with the 14 input columns listed above.

predictions = model.predict(input_data)

probability_over_50k = model.predict_proba(input_data)[:, 1]
```

Example interpretation:

```python
predicted_label = ">50K" if predictions[0] == 1 else "<=50K"

print("Predicted income class:", predicted_label)
print("Probability of >50K:", probability_over_50k[0])
```

The probability is a model estimate, not a guarantee or a verified measure of an individual's actual income.

## Model evaluation context

The notebook recorded the following held-out test-set results for the tuned Logistic Regression model:

| Metric | Score |
|---|---:|
| Accuracy | 0.8092 |
| Precision (`>50K`) | 0.5688 |
| Recall (`>50K`) | 0.8597 |
| F1-score (`>50K`) | 0.6846 |
| ROC-AUC | 0.9097 |

These results correspond to the notebook's recorded test run and default classification threshold of `0.50`. Results may differ if the data, preprocessing, package versions, or randomisation settings change.

**Model-selection note:** Random Forest achieved higher recorded test-set metrics in the notebook comparison. This folder contains the tuned Logistic Regression pipeline because that is the model artifact saved by the notebook. Do not describe this artifact as the best-performing model overall.

## Compatibility

The serialized estimator metadata indicates that the artifact was created with **scikit-learn 1.9.1**. Loading scikit-learn models across different library versions is not guaranteed to work.

For best compatibility:
- Use the same scikit-learn version used to create the artifact (`scikit-learn==1.9.1`).
- Keep the Python and dependency environment consistent where possible.
- If loading produces a version warning or error, recreate the model by running the project notebook in a compatible environment and save it again.

Example dependency entry:

```text
scikit-learn==1.9.1
joblib
pandas
numpy
```

## Important limitations and responsible use

- The Adult Census dataset is historical and may not represent current populations or economic conditions.
- The target simplifies income into two categories.
- The source data contains sensitive attributes, including race and sex.
- Model predictions and feature relationships may reflect historical inequalities and sampling effects.
- Overall model metrics do not demonstrate fairness across demographic groups.
- Predicted probabilities and feature associations should not be interpreted as causal explanations or verified facts about individuals.

**This model is intended for educational and portfolio demonstration only. It must not be used to make decisions about individuals in employment, lending, insurance, public services, or other consequential settings.**




