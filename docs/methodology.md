# Methodology

This document describes how the data is prepared, how the models are trained and evaluated,
and why each design choice was made. The code for each step is named in brackets.

## 1. Dataset (`heart_disease/download.py`)

- **Source:** UCI Machine Learning Repository, *Heart Disease*, Cleveland subset, id 45. It is
  fetched with `ucimlrepo`; the fallback is the raw `processed.cleveland.data` file, where
  `?` marks a missing value.
- **Size:** 303 records, 13 attributes + `num` (diagnosis).
- We deliberately did **not** use the popular Kaggle `heart.csv` (1,025 rows). It contains
  duplicated records and uses different encodings.

### Features used (proposal sections 1, 5.1 and 6)

| Feature | Meaning | Type | Treatment |
|---|---|---|---|
| `age` | age in years | numeric | standardised* |
| `sex` | 1 = male, 0 = female | binary | unchanged |
| `cp` | chest pain: 1 typical angina, 2 atypical angina, 3 non-anginal pain, 4 asymptomatic | categorical | one-hot (4 columns) |
| `trestbps` | resting blood pressure (mm Hg) | numeric | standardised* |
| `chol` | serum cholesterol (mg/dl) | numeric | standardised* |
| `fbs` | fasting blood sugar > 120 mg/dl (1 = yes) | binary | unchanged |
| `thalach` | maximum heart rate achieved | numeric | standardised* |
| `exang` | exercise-induced angina (1 = yes) | binary | unchanged |
| `oldpeak` | ST depression induced by exercise | numeric | standardised* |

\* Standardised only for Logistic Regression and SVM. Tree models do not depend on feature
scale.

`cp` is one-hot encoded because its codes are categories, not quantities: "asymptomatic (4)" is
not "four times" "typical angina (1)".

## 2. Target conversion (`heart_disease/data.py`)

`num` grades the diagnosis from 0 (less than 50 % narrowing of a major vessel, no disease) to 4.
The proposal defines a two-class problem (present / absent), so:

```
target = 1 if num > 0 else 0
```

This gives 164 no disease (54 %) and 139 disease (46 %). The classes are reasonably balanced,
so no resampling is needed.

## 3. Cleaning (`heart_disease/data.py`)

| Check | Rule | Rows removed |
|---|---|---|
| Duplicates | exact duplicate records (all 14 columns) | 0 |
| Missing values | in any of the 9 used columns or `num` | 0 |
| Invalid values | outside plausible ranges, or unknown codes | 0 |

Missing values exist only in `ca` (4) and `thal` (2). The project does not use these columns,
so no records are lost.

## 4. Train / test split

A **stratified 80 / 20 split** with `random_state=42` gives 242 training and 61 test records,
both with the same class proportions. The test set is used **once**, at the end.

## 5. Pipelines (`heart_disease/features.py`, `heart_disease/models.py`)

Every model is a scikit-learn `Pipeline` = `ColumnTransformer` + classifier. When a pipeline
is fitted, the scaler's means and standard deviations come only from the data it is fitted on.
Inside cross-validation that is only the training folds. This prevents **data leakage** from
validation or test records.

| Model | Notes |
|---|---|
| Logistic Regression | interpretable linear baseline |
| Decision Tree | an intuitive sequence of feature-based decisions |
| Random Forest | an ensemble of trees; reduces the variance of a single tree |
| SVM (RBF kernel) | margin-based; wrapped in `CalibratedClassifierCV(ensemble=False)` to give probabilities |

## 6. Hyperparameter tuning and nested cross-validation (`heart_disease/evaluation.py`)

| Model | Grid searched |
|---|---|
| Logistic Regression | C ∈ {0.001, 0.01, 0.1, 0.3, 1, 3, 10, 100} |
| Decision Tree | max_depth ∈ {2, 3, 4, 5, 6, 8, None} × min_samples_leaf ∈ {1, 2, 5, 10, 20} |
| Random Forest | n_estimators ∈ {100, 300} × max_depth ∈ {3, 5, 8, None} × min_samples_leaf ∈ {1, 3, 5} |
| SVM | C ∈ {0.1, 0.3, 1, 3, 10, 30} × gamma ∈ {scale, 0.003, 0.01, 0.03, 0.1, 0.3} |

- **Inner loop:** `GridSearchCV` (5-fold stratified, scoring = F1) picks the hyperparameters.
- **Outer loop:** the whole search is evaluated with another 5-fold stratified CV. Each outer
  fold tunes on 4/5 of the training data and is scored on the 1/5 it never saw.

**Why nested?** GridSearchCV's own best score is optimistic, because the parameters were chosen
to maximise that score. The outer loop measures "tune, then predict on unseen data", which is
what the final model actually does.

## 7. Model selection

The model with the **highest nested-CV F1** is selected; CV recall breaks ties. F1 balances
precision and recall, which the proposal (section 7.5) asks for instead of accuracy alone. The
test score is never used for selection, so it remains an unbiased final estimate.

## 8. Further analysis (none of it changes the selection)

| Analysis | Method | Question it answers |
|---|---|---|
| ROC / AUC | `roc_curve` on test-set probabilities | How well does each model rank patients, at every threshold? |
| Repeated CV | `RepeatedStratifiedKFold` 10 × 5 = 50 folds | How stable are the scores, and how big is their spread? |
| Learning curves | `learning_curve`, 8 training sizes, 5 folds | Does a model over-fit? Would more data help? |
| Threshold analysis | out-of-fold probabilities (`cross_val_predict`), thresholds 0.10–0.90 | What does it cost to catch ≥ 90 % of disease cases? |

The threshold analysis chooses its threshold on **training** data (out-of-fold), then checks it
once on the test set. The dashboard keeps the standard 0.5 threshold.

## 9. Explainability (`heart_disease/plots.py`, `heart_disease/explain.py`)

- **Feature importance:** impurity-based importance of the Decision Tree and Random Forest. The
  four one-hot chest-pain columns are summed back into one attribute.
- **SHAP summary:** `TreeExplainer` on the Random Forest over the training data.
- **Single-prediction SHAP:** the `Exact` explainer on the 9 original inputs with 100 background
  records. It works for all four models, and *base value + contributions = predicted
  probability* holds exactly (a test checks this).

All explanations describe how the **model** uses its inputs. They are associations, not medical
causes.

## 10. Reproducibility

- A fixed seed (`random_state=42`) for the split, folds and models.
- Pinned package versions in `requirements.txt` / `requirements-dev.txt`.
- `python -m heart_disease.train` regenerates every table, figure and model.
