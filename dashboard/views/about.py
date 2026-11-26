"""About page: project description, methods, limitations and ethics (proposal 15)."""

import streamlit as st

from dashboard import components

ABOUT = """
### AI-Based Heart Disease Prediction and Explainable Risk Assessment System
An educational machine-learning project. It estimates whether a set of health-related
inputs resembles patterns associated with heart disease in a public dataset, compares
four algorithms, and explains which inputs influenced the output.

### Methods
- **Data:** UCI Heart Disease, Cleveland subset (303 records), 9 input attributes.
- **Target:** `num > 0` → heart disease (1), otherwise no heart disease (0).
- **Preprocessing:** scikit-learn pipelines; one-hot encoding of chest pain type; scaling
  for Logistic Regression and SVM; preprocessing is fitted on training data only.
- **Models:** Logistic Regression, Decision Tree, Random Forest, SVM.
- **Tuning:** GridSearchCV (5-fold, F1) on the training data only.
- **Evaluation:** stratified 80/20 split, nested 5-fold cross-validation, accuracy,
  precision, recall, F1 and confusion matrices. The model is selected by nested-CV F1.
- **Further analysis:** ROC curves and AUC, 10 × 5 repeated cross-validation, learning
  curves, and a decision-threshold analysis.
- **Explainability:** tree feature importance and SHAP.

### Limitations and ethical considerations
1. The system is for educational and awareness purposes only and is **not a medical
   diagnostic tool**.
2. Predictions depend on the quality, size, labelling and representativeness of the
   selected dataset.
3. The model may produce false-positive or false-negative results.
4. Performance on a public dataset does not establish clinical validity or suitability
   for real-world medical decisions.
5. Model explanations describe learned patterns and must not be interpreted as medical
   causation.
6. Users should consult qualified healthcare professionals about health concerns; the
   system does not recommend starting, stopping or changing treatment.
7. No unnecessary personal information is collected; prediction history and PDF
   summaries stay in the current session only.
"""


def render() -> None:
    components.page_header("About", "Project description, methods and limitations", "info")
    with st.container(border=True, key="card_about"):
        st.markdown(ABOUT)
