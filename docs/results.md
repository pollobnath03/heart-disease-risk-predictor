# Results

All numbers are produced by `python -m heart_disease.train` and saved in `reports/tables/`.
The figures are in `reports/figures/`. Data: 242 training and 61 test records
(test set: 33 no disease, 28 disease).

## 1. Selected hyperparameters

| Model | Best parameters | Tuning F1 (optimistic) |
|---|---|---|
| Logistic Regression | C = 3 | 0.734 |
| Decision Tree | max_depth = 5, min_samples_leaf = 1 | 0.696 |
| Random Forest | max_depth = 3, min_samples_leaf = 1, n_estimators = 300 | 0.726 |
| SVM | C = 0.1, gamma = 0.3 | 0.731 |

Every candidate's score is in `reports/tables/tuning_results.csv`.

## 2. Nested cross-validation (used for selection)

| Model | Accuracy | Precision | Recall | F1 (± std) |
|---|---|---|---|---|
| **Logistic Regression** | **0.769** | **0.757** | **0.730** | **0.743** (± 0.048) |
| Decision Tree | 0.711 | 0.700 | 0.666 | 0.681 (± 0.062) |
| Random Forest | 0.723 | 0.729 | 0.631 | 0.674 (± 0.064) |
| SVM | 0.744 | 0.750 | 0.657 | 0.700 (± 0.063) |

**Selected model: Logistic Regression.** It has the highest nested-CV F1 (0.743), as well as
the highest CV accuracy, precision and recall.

## 3. Test set (used once, at the end)

| Model | Accuracy | Precision | Recall | F1 | AUC | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|
| **Logistic Regression** | **0.918** | 0.897 | **0.929** | **0.912** | 0.959 | 30 | 3 | 2 | 26 |
| Decision Tree | 0.803 | 0.750 | 0.857 | 0.800 | 0.870 | 25 | 8 | 4 | 24 |
| Random Forest | 0.902 | **0.923** | 0.857 | 0.889 | **0.962** | 31 | 2 | 4 | 24 |
| SVM | 0.836 | 0.781 | 0.893 | 0.833 | 0.947 | 26 | 7 | 3 | 25 |

![Test-set metrics](../reports/figures/metrics_comparison.png)

## 4. ROC curves and AUC

![ROC curves](../reports/figures/roc_curves.png)

Random Forest (0.962), Logistic Regression (0.959) and SVM (0.947) rank patients almost equally
well on the test set; the Decision Tree is clearly behind (0.870).

## 5. Repeated cross-validation (10 × 5 = 50 folds)

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **0.765 ± 0.049** | **0.768 ± 0.067** | 0.706 ± 0.086 | **0.732 ± 0.061** | **0.842 ± 0.051** |
| Decision Tree | 0.699 ± 0.066 | 0.690 ± 0.093 | 0.648 ± 0.102 | 0.663 ± 0.075 | 0.708 ± 0.074 |
| Random Forest | 0.745 ± 0.049 | 0.749 ± 0.067 | 0.674 ± 0.075 | 0.707 ± 0.059 | 0.838 ± 0.041 |
| SVM | 0.728 ± 0.052 | 0.685 ± 0.069 | **0.775 ± 0.067** | 0.724 ± 0.047 | 0.817 ± 0.044 |

![Repeated CV box plots](../reports/figures/repeated_cv_boxplots.png)

## 6. Learning curves

| Model | Training F1 | Validation F1 | Gap |
|---|---|---|---|
| Logistic Regression | 0.766 | 0.734 | 0.032 |
| Decision Tree | 0.897 | 0.665 | **0.232** |
| Random Forest | 0.800 | 0.726 | 0.074 |
| SVM | 0.797 | 0.737 | 0.060 |

![Learning curves](../reports/figures/learning_curves.png)

## 7. Threshold analysis (Logistic Regression)

The highest threshold with out-of-fold recall ≥ 90 % is **0.25**.

| Threshold | Data | Precision | Recall | F1 | False positives | False negatives |
|---|---|---|---|---|---|---|
| 0.50 (default) | training, out-of-fold | 0.755 | 0.721 | 0.737 | 26 | 31 |
| 0.25 | training, out-of-fold | 0.660 | 0.910 | 0.765 | 52 | 10 |
| 0.50 (default) | test set | 0.897 | 0.929 | 0.912 | 3 | 2 |
| 0.25 | test set | 0.700 | **1.000** | 0.824 | 12 | **0** |

![Threshold analysis](../reports/figures/threshold_analysis_logistic_regression.png)

## 8. Explainability

![SHAP summary](../reports/figures/shap_summary_random_forest.png)

The most influential inputs are asymptomatic chest pain, ST depression, maximum heart rate,
exercise-induced angina and sex. Feature importance agrees on the top of this ranking. These
are associations learned from this dataset, not medical causes.

## Interpretation

1. **Logistic Regression is the most reliable model here.** It is first on nested-CV F1, first
   on repeated-CV F1 and AUC, and has the smallest over-fitting gap. A simple linear model suits
   a small dataset of 242 training records.
2. **The Decision Tree over-fits.** Its training F1 is 0.90 but its validation F1 is only 0.67,
   even after tuning. Tuning still helped it most (nested-CV F1 0.603 untuned → 0.681), and
   Random Forest's averaging of 300 trees largely removes the problem.
3. **The test set is easier than average.** Test AUC is about 0.95 against a CV AUC of about
   0.83, and test accuracy is 0.92 against about 0.77 in CV. With 61 records, one record moves
   accuracy by 1.6 %. The CV estimates are the realistic ones.
4. **Differences between LR, RF and SVM are small,** mostly within one standard deviation.
   Another random split could reorder them. Only the gap to the Decision Tree is clear.
5. **Recall can be bought with false alarms.** Lowering the threshold to 0.25 cuts missed
   cases from 31 to 10 in CV, but doubles the false positives. In screening, missing a sick
   person is usually worse, but the right trade-off is a clinical decision, not a modelling one.
6. **More data would help only modestly.** The validation curves flatten out towards the full
   training size.
