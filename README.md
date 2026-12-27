Bank marketing | Term deposit prediction

[Open in Google Colab](https://colab.research.google.com/github/Kevin1077/Bank-project/blob/main/Bank_project_supervised_learning.ipynb) · [View the notebook](Bank_project_supervised_learning.ipynb) · [Download the dataset](https://raw.githubusercontent.com/Kevin1077/Bank-project/main/bank.csv)

Can a bank identify customers likely to subscribe to a term deposit? This project compares four classifiers using customer information, account details and campaign history. It covers data exploration, preprocessing, hyperparameter tuning, evaluation and prediction with a reloaded model.

**Key finding** — The selected K-nearest neighbors (KNN) model achieved 88.29% test accuracy but identified only **1 of 103 subscribers**. Predicting `no` for every customer would have achieved 88.52%. The current model would miss too many interested customers to guide campaign targeting.

## Run the notebook

### Google Colab

1. Open the [notebook on the main branch](https://colab.research.google.com/github/Kevin1077/Bank-project/blob/main/Bank_project_supervised_learning.ipynb).
2. Replace the dataset loading cell that points to the author's Google Drive with the code below. It reads the [bank.csv](bank.csv) included in this repository.
3. Skip or remove the following Google Drive mount cell. Run the remaining cells in order, starting with the imports.

```python
df_bank = pd.read_csv(
    "https://raw.githubusercontent.com/Kevin1077/Bank-project/main/bank.csv",
    sep=";",
    na_values=["unknown", "Unknown", "UNKOWN"]
)
```

### Local Jupyter installation

With Python and Git installed, run these commands in a terminal. A virtual environment is recommended.

```bash
git clone https://github.com/Kevin1077/Bank-project.git
cd Bank-project
python -m pip install jupyterlab pandas numpy scipy matplotlib seaborn scikit-learn imbalanced-learn joblib
python -m jupyter lab
```

Open `Bank_project_supervised_learning.ipynb`. Change the path in the loading cell to `"bank.csv"`, keeping the separator and missing-value settings above. Remove the Colab Drive cell and run the notebook from the beginning.

## Data and preparation

The [Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) comes from telephone campaigns by a Portuguese bank. The repository uses the smaller, semicolon-delimited sample with 4,521 records and 17 columns. The target `y` records whether the customer subscribed to a term deposit (`no = 0`, `yes = 1`).

- **Cleaning** — Treat unknown values as missing, remove `poutcome` and drop records with missing job information. Exclude `duration` because call length is only known once the call ends.
- **Feature engineering** — Create age groups and derive previous contact status from `pdays`.
- **Split** — Use a stratified 80/20 split with `random_state=42`. After cleaning, 3,586 records go to training and 897 to testing.
- **Preprocessing** — Clip numerical outliers using the interquartile range, standardize numerical features, fill missing categorical values with the most frequent category and apply ordinal and one-hot encoding. The resulting model input has 38 columns.

## Model comparison

The notebook reports the following five-fold cross-validation accuracies. These are training-stage results, separate from the held-out test scores.

| Classifier | Baseline | Round 1 | Search method |
|---|---:|---:|---|
| K-nearest neighbors | 88.43% | 88.65% | GridSearchCV |
| Random forest | 88.18% | 88.46% | GridSearchCV |
| Gaussian Naive Bayes | 66.46% | 66.46% | RandomizedSearchCV |
| Logistic regression | 65.45% | 65.70% | RandomizedSearchCV |

**Comparison limits** — The notebook applies SMOTE before cross-validation for Gaussian Naive Bayes and logistic regression. KNN and random forest use the original class distribution. Preprocessing is also fitted on the full training split before the folds are created. This allows information from validation rows to influence training and makes the four scores difficult to compare directly.

The notebook selected KNN for a second search. Its mean validation accuracy rose from 88.65% to **88.73%**, a gain of 0.08 percentage points. The selected model uses 13 neighbors, uniform weights and Minkowski distance with `p=2` (Euclidean distance).

## Held-out test results

| Metric | Result |
|---|---:|
| Accuracy | 88.29% |
| Precision for subscribers | 25.00% |
| Recall for subscribers | 0.97% |
| F1-score for subscribers | 1.87% |
| ROC-AUC | 0.5608 |

### Confusion matrix

| Actual outcome | Predicted no | Predicted yes |
|---|---:|---:|
| No subscription | 791 | 3 |
| Subscription | 102 | 1 |

Only four customers received a positive prediction. One subscribed and three did not. The other 102 subscribers were missed.

A useful next experiment would fit preprocessing and any oversampling within each training fold, evaluate all four models on the same untouched validation rows and compare subscriber recall and precision. Choose the classification threshold using validation data before evaluating on a fresh holdout.

## Saving and reloading

The final cells create two files in the runtime's `saved_models/` directory. They are generated when the notebook runs and are not included in the repository.

| Generated file | Contents |
|---|---|
| `best_bank_model.joblib` | Fitted KNN classifier |
| `bank_label_encoder.joblib` | Encoder for converting predictions to `no` and `yes` |

The notebook checks that the original and reloaded models produce identical predictions. To repeat the demonstration after generating the files, run this in the same notebook session.

```python
import joblib

model = joblib.load("saved_models/best_bank_model.joblib")
encoder = joblib.load("saved_models/bank_label_encoder.joblib")

sample_customers = X_test_final.head(3)
predictions = model.predict(sample_customers)
print(encoder.inverse_transform(predictions))
```

The example uses three **already processed** test rows. The two saved files do not contain the feature preprocessing steps. New customer records require the same feature engineering, fitted transformations and column order used in training. In Colab, download both files before the runtime is deleted if you want to keep them.

## Contributors

| Contributor | Supervised learning responsibilities |
|---|---|
| Kevin Biju Kulangara | Gaussian Naive Bayes and logistic regression training and tuning |
| Saleem | KNN and random forest training, comparison and model selection |
| Sivaranj PS | Second-round KNN tuning and performance comparison |
| Sharon | Test evaluation, model persistence, sample predictions and audit |
