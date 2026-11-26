# Heart Disease Prediction & Explainable Risk Assessment

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
![SHAP](https://img.shields.io/badge/explainability-SHAP-8A2BE2)
![Tests](https://img.shields.io/badge/tests-38%20passing-2ea44f)

> **Educational use only — not a medical diagnosis. Consult a qualified healthcare professional.**

An end-to-end machine-learning project that compares four classifiers on the UCI Heart Disease
(Cleveland) dataset, explains their predictions with SHAP, and presents everything in an
interactive Streamlit dashboard.

*University project — Artificial Intelligence course, Department of CSE, Metropolitan University,
Sylhet (Batch 60, Section D).*

![Home page](docs/images/home.png)

## Highlights

- **Four models, compared fairly.** Logistic Regression, Decision Tree, Random Forest and SVM,
  each in a scikit-learn `Pipeline`, so preprocessing is learned from training data only.
- **Honest evaluation.** GridSearchCV tuning inside **nested cross-validation**. The model is
  selected by nested-CV F1, never by the test score.
- **Deeper analysis.** ROC/AUC, 10 × 5 repeated CV, learning curves, and a decision-threshold
  analysis for recall.
- **Explainable.** Tree feature importance, a SHAP summary, and a SHAP explanation for every
  single prediction.
- **Dashboard.** A home page with headline results; prediction with a probability gauge,
  **model consensus** (all four models side by side), **what-if analysis** (slide one input and
  watch the probability respond), comparison with the dataset and a one-page PDF report; plus
  model comparison, a dataset explorer, session history and a WHO health-awareness page.
- **Quality.** 38 automated tests (pytest + Streamlit AppTest), linted and formatted with ruff,
  with pinned dependencies and deployment config for Streamlit Community Cloud.

## Results

| Model | Nested-CV F1 | Test accuracy | Test recall | Test F1 | Test AUC |
|---|---|---|---|---|---|
| **Logistic Regression** ★ | **0.743** | **0.918** | **0.929** | **0.912** | 0.959 |
| Decision Tree | 0.681 | 0.803 | 0.857 | 0.800 | 0.870 |
| Random Forest | 0.674 | 0.902 | 0.857 | 0.889 | **0.962** |
| SVM | 0.700 | 0.836 | 0.893 | 0.833 | 0.947 |

★ **Selected: Logistic Regression**. It has the highest nested-CV F1, and also the highest CV
accuracy, precision and recall. The 61-record test set turned out easier than average: CV
accuracy is about 71–77 % and CV AUC about 0.82–0.84, so treat the test scores as optimistic.
Full tables and interpretation: [docs/results.md](docs/results.md).

<p>
  <img src="reports/figures/roc_curves.png" width="49%" alt="ROC curves">
  <img src="reports/figures/learning_curves.png" width="49%" alt="Learning curves">
</p>

## Quick start

Requires **Python 3.12** (3.11+ works).

```powershell
git clone https://github.com/pollobnath03/heart-disease-risk-predictor.git
cd heart-disease-risk-predictor

# Windows (PowerShell) - on Mac/Linux use  python3 -m venv venv  and  venv/bin/python
py -3.12 -m venv venv
venv\Scripts\python.exe -m pip install -r requirements-dev.txt

venv\Scripts\python.exe -m streamlit run app.py      # open http://localhost:8501
```

The trained models, dataset and figures are already in the repository, so the app runs
immediately. To rebuild everything from scratch:

| Command | What it does |
|---|---|
| `python -m heart_disease.download` | Download the UCI Cleveland dataset to `data/` |
| `python -m heart_disease.data` | Print the data-cleaning report |
| `python -m heart_disease.train` | Tune, evaluate, analyse and save models, tables and figures (~1 min) |
| `python -m pytest` | Run the 38 tests |
| `python -m ruff check .` | Lint the code (`ruff format .` formats it) |
| `streamlit run app.py` | Start the dashboard |

Run these from the project root with the venv's Python (`venv\Scripts\python.exe` or
`venv/bin/python`).

## Project structure

```
heart-disease-prediction/
├── app.py                    # Streamlit entry point: page setup + navigation
├── heart_disease/            # core ML package
│   ├── config.py             #   paths, features, settings, colours (single source of truth)
│   ├── download.py           #   fetch the dataset
│   ├── data.py               #   cleaning, binary target, stratified split
│   ├── features.py           #   ColumnTransformer (scaling, one-hot encoding)
│   ├── models.py             #   the four pipelines + hyperparameter grids
│   ├── evaluation.py         #   nested CV, test metrics, ROC, repeated CV, learning curves, thresholds
│   ├── plots.py              #   all report figures
│   ├── explain.py            #   SHAP explanation of one prediction
│   ├── report.py             #   dataset comparison + one-page PDF
│   └── train.py              #   the full training pipeline
├── dashboard/                # Streamlit UI package
│   ├── loaders.py            #   cached loading of models, data, tables, figures
│   ├── charts.py             #   interactive Altair charts (gauge, consensus, what-if, ...)
│   ├── components.py         #   styled building blocks (hero, KPI cards, header, footer)
│   ├── style.css             #   custom styling on top of the theme
│   └── views/                #   one module per page (home, predict, comparison, ...)
├── tests/                    # pytest suite (data, models, report, end-to-end app)
├── notebooks/eda.ipynb       # exploratory data analysis (executed)
├── data/                     # heart_cleveland.csv (303 records)
├── models/                   # trained pipelines (.joblib) + metadata.json
├── reports/
│   ├── tables/               # results as CSV
│   └── figures/              # results as PNG
├── docs/                     # methodology, results, deployment, screenshots
├── .streamlit/config.toml    # app theme (colours, fonts, dark sidebar)
├── pyproject.toml            # project metadata, pytest + ruff configuration
├── requirements.txt          # runtime dependencies (pinned) - used for deployment
└── requirements-dev.txt      # + training, notebook, test and lint tools
```

## Dashboard

| Prediction: gauge, verdict and PDF | What-if analysis |
|---|---|
| ![Prediction](docs/images/predict.png) | ![What-if analysis](docs/images/predict_whatif.png) |
| **Model consensus** | **Model comparison** |
| ![Model consensus](docs/images/predict_consensus.png) | ![Model comparison](docs/images/model_comparison.png) |

Pages: **Home** · **Predict** · **Model Comparison** (overview, ROC & AUC, repeated CV, learning curves,
thresholds) · **Explainability** · **Dataset** · **History** · **Health Awareness** · **About**.
Pages can be linked directly, e.g. `http://localhost:8501/?page=model-comparison`.

## Documentation

- [docs/methodology.md](docs/methodology.md) covers the dataset, target conversion,
  preprocessing, models, tuning, nested CV and the analysis methods.
- [docs/results.md](docs/results.md) has every results table, the figures and their
  interpretation.
- [docs/deployment.md](docs/deployment.md) explains how to push to GitHub and deploy on
  Streamlit Community Cloud.

## Dataset

UCI Machine Learning Repository, *Heart Disease*, Cleveland subset (id 45): 303 records, 9 of
the 13 attributes used, as in the project proposal. Target: `1` if `num > 0` (disease present),
else `0`, giving 164 no disease and 139 disease. Creators: Janosi, Steinbrunn, Pfisterer and
Detrano (1988). License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Limitations and ethics

1. Educational and awareness purposes only. This is **not a medical diagnostic tool**.
2. Results depend on a small (303 records), old (1988), single-clinic, mostly male dataset.
3. The model can produce false positives and false negatives.
4. Performance on a public dataset does not establish clinical validity.
5. Feature importance and SHAP describe learned patterns, **not medical causation**.
6. The app never recommends starting, stopping or changing treatment. Consult a qualified
   healthcare professional.
7. No personal data is stored. History and PDFs exist only in the current browser session.

---

**Educational use only — not a medical diagnosis. Consult a qualified healthcare professional.**
