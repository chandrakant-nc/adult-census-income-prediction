# Project Reports

This folder contains the written findings and visual outputs from the **Adult Census Income Prediction** project.

The purpose of these reports is to make the key analysis results easy to review without having to execute every cell in the Jupyter notebook.

## Folder structure

```text
reports/
│
├── README.md
|
|
│
└── figures/
    ├── income_class_distribution.png
    ├── numerical_feature_distributions.png
    ├── correlation_heatmap.png
    ├── model_comparison.png
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── feature_importance.png
```

> The files and figure names above describe the recommended report structure. Add each report and exported chart when it is ready; do not leave empty placeholder files or images.

## Reports

## Figures

Store exported charts in the `figures/` subfolder. Suggested figures include:

| Figure | What it shows |
|---|---|
| `income_class_distribution.png` | Number of records in each income class |
| `numerical_feature_distributions.png` | Distributions of numerical variables |
| `correlation_heatmap.png` | Pairwise correlations among numerical features |
| `model_comparison.png` | Comparison of model evaluation metrics |
| `confusion_matrix.png` | Correct and incorrect predictions |
| `roc_curve.png` | True-positive rate against false-positive rate |
| `feature_importance.png` | Model coefficient or permutation-importance results |

Export figures from the notebook with clear titles, axis labels and readable text. Make sure each image corresponds to the final notebook outputs.

## Source of truth

The notebook at the root of the repository is the reproducible source for data preparation, analysis, model training and evaluation.

The reports folder is intended to summarise the notebook's findings. If a report and the notebook disagree, rerun the notebook and update the report using the latest outputs.

## Important limitations

- The Adult Census dataset is historical and may not represent current populations or economic conditions.
- The target groups simplify income into two categories.
- The data includes sensitive attributes, including race and sex.
- Model performance and feature importance do not establish causal relationships or fairness.
- The project is for educational and portfolio demonstration only. It should not be used to make decisions about individuals in employment, lending, insurance, public services or other consequential settings.
