# Project Guide — Heart Disease Prediction & Explainable Risk Assessment

A beginner-friendly explanation of the whole project. Read it from top to bottom once, then use
the contents list to jump to what you need, for example before your viva.

> **Educational use only — not a medical diagnosis. Consult a qualified healthcare professional.**

## Contents

1. [What the project does](#1-what-the-project-does)
2. [Every feature in the app](#2-every-feature-in-the-app)
3. [Every page of the app](#3-every-page-of-the-app)
4. [Every input field](#4-every-input-field)
5. [How the results work](#5-how-the-results-work)
6. [Every file and folder](#6-every-file-and-folder)
7. [The full workflow](#7-the-full-workflow)
8. [The 4 models](#8-the-4-models)
9. [All the metrics](#9-all-the-metrics)
10. [All charts and figures](#10-all-charts-and-figures)
11. [How to run everything](#11-how-to-run-everything)
12. [Common problems and fixes](#12-common-problems-and-fixes)
13. [Limitations — why it is not a medical diagnosis](#13-limitations--why-it-is-not-a-medical-diagnosis)
14. [20 likely viva questions](#14-20-likely-viva-questions)
15. [Glossary of words](#15-glossary-of-words)

---

## 1. What the project does

1. It uses real, public data about **303 patients** from a hospital in Cleveland, USA (1988).
2. For each patient we use **9 health measurements**, such as age, chest-pain type and cholesterol.
3. We trained **4 machine-learning models** to learn the difference between patients
   *with* and *without* heart disease.
4. We tested the models fairly and picked the best one: **Logistic Regression**.
5. A website (made with **Streamlit**) lets anyone enter 9 values and see the model's answer,
   with a probability and an explanation of *why* the model answered that way.
6. It is a **learning project**, not a medical tool. It cannot tell anyone whether they are ill.

**In one sentence:** the computer looks at old patient records, learns patterns, and tells you
whether a new set of values *looks like* the heart-disease patients in that data.

---

## 2. Every feature in the app

Start the app (see [section 11](#11-how-to-run-everything)), then open
`http://localhost:8501` in your browser. The menu on the left side (the **sidebar**) has the pages.

| Feature | What it is | Where to find it |
|---|---|---|
| Home overview | Summary of the project and the main results | **Home** page |
| Prediction | Enter 9 values, get the model's answer | **Predict** page |
| Sample profiles | One-click example patients for a quick demo | Top of **Predict** |
| Probability gauge | A half-circle meter showing the probability | Right side of **Predict** |
| SHAP explanation | Shows which values pushed the answer up or down | **Predict** → tab "Why? (SHAP)" |
| What-if analysis | Change one value and watch the probability move | **Predict** → tab "What-if analysis" |
| Model consensus | What all 4 models say about the same input | **Predict** → tab "Model consensus" |
| Compare with dataset | Where your values sit among the 303 patients | **Predict** → tab "Compared with the dataset" |
| PDF report | Download a one-page summary of a prediction | **Predict** → "Download PDF report" |
| Model comparison | Scores of all 4 models, with charts | **Model Comparison** page |
| Explainability | Which inputs the models rely on most | **Explainability** page |
| Dataset explorer | Statistics and interactive charts of the data | **Dataset** page |
| History | All predictions you made in this session | **History** page |
| Health awareness | WHO warning signs and heart-health tips | **Health Awareness** page |
| About | Methods, limitations and ethics | **About** page |
| Model status card | Shows which model is used and its scores | Sidebar |
| Disclaimer | "Educational use only" warning on every page | Sidebar |
| Hover effect | Cards rise a little when the mouse moves over them | Everywhere |
| Page links | Each page has its own web address | e.g. `http://localhost:8501/?page=predict` |

### How to make a prediction (step by step)

1. Click **Predict** in the sidebar (or **Start a prediction** on the Home page).
2. Either type values into the form, or click **Sample profile A** (lower-risk example) or
   **Sample profile B** (higher-risk example) to fill it in automatically.
3. Leave the **Model** box on "Logistic Regression · selected model" (or try another model).
4. Click the blue **Predict** button.
5. Read the result card on the right: the gauge shows the probability, and the box under it
   says whether the input resembles heart-disease patterns.
6. Scroll down to the four tabs to understand the answer.
7. Click **Download PDF report** to save a one-page summary.

### How to use the What-if analysis

1. Make a prediction first.
2. Open the **What-if analysis** tab.
3. Choose a measurement, for example "Maximum heart rate".
4. The line shows the model's probability for every possible value of that measurement,
   while all your other values stay the same. The **orange dot** is your value.
5. The dashed line is 50 %. If the curve crosses it, the caption tells you at which value.

### How to read History

Every prediction is added to a table on the **History** page: time, model, result, probability
and the 9 inputs. Click **Clear history** to empty it. History is **not saved**: reloading the
page erases it. This protects privacy.

---

## 3. Every page of the app

### Home
- **Big blue banner** — project title and key ideas.
- **Two buttons** — "Start a prediction" opens Predict; "View model results" opens Model Comparison.
- **Five cards (KPIs)** — the key numbers: 303 records, selected model, nested-CV F1 0.743,
  test accuracy 91.8 %, test ROC AUC 0.959.
- **Model leaderboard** — a bar for each model's cross-validated F1 score. The blue bar is the
  selected model. The thin black line on each bar shows the spread (± 1 standard deviation).
- **Key findings** — the 5 main lessons in plain words.
- **How it works** — the 6 steps of the project (data → prepare → train → evaluate → explain → predict).
- **Explore the system** — shortcut cards to every page.

### Predict
- **Sample profile buttons** and **Reset form** at the top.
- **Input form** (left): Demographics, Symptoms, Measurements, and the model choice.
- **Result card** (right): gauge, verdict box, warning text, PDF button. If a value is outside the
  range seen in training, a yellow warning appears ("less reliable").
- **Four tabs** below: SHAP, What-if, Model consensus, Compared with the dataset.

### Model Comparison
Five tabs:
1. **Overview** — the full results table (selected model highlighted in blue), a grouped bar
   chart you can switch between "Test set" and "Cross-validation", and 4 confusion matrices.
2. **ROC & AUC** — the ROC curve chart plus a table of AUC values.
3. **Repeated CV** — scores over 50 rounds of testing (mean ± spread) and box plots.
4. **Learning curves** — how the models improve with more data; table of gaps.
5. **Threshold analysis** — what happens if we change the 50 % cut-off.

### Explainability
- Feature importance charts for **Random Forest** and **Decision Tree**.
- **SHAP summary** chart for Random Forest.
- A reminder: these show what the *model* uses, not what *causes* heart disease.

### Dataset
- Three cards: total records (303), no disease (164, 54 %), disease (139, 46 %).
- **Summary statistics** table (mean, minimum, maximum, etc.) for the 5 number features.
- **Class balance** bar chart.
- **Feature distribution** — pick any feature; blue = no disease, orange = disease.
  For numbers you can change the number of bins (bars).
- **View the cleaned data** — open to see all 303 rows.

### History
Table of this session's predictions and a **Clear history** button.

### Health Awareness
- **Warning signs** of heart attack and stroke (from the WHO) and the emergency number for
  Bangladesh (**999**).
- **Key facts**: 19.8 million deaths from heart and blood-vessel disease in 2022 (about 32 % of
  all deaths worldwide).
- **Tips** from the WHO: stop tobacco, eat less salt (under 5 g a day), more fruit and
  vegetables, at least 150 minutes of moderate activity a week, avoid harmful alcohol.
- **Sources** with dates.

### About
Project description, methods, and the 7 limitations and ethical points from the proposal.

---

## 4. Every input field

| Field (code name) | Simple meaning | What to enter |
|---|---|---|
| **Age** (`age`) | Age in years | 18–100 (dataset: 29–77) |
| **Sex** (`sex`) | Male or female | Male = 1, Female = 0 (choose from the list) |
| **Chest pain type** (`cp`) | What kind of chest pain the person has | 1 Typical angina, 2 Atypical angina, 3 Non-anginal pain, 4 Asymptomatic |
| **Resting blood pressure** (`trestbps`) | Blood pressure when resting, in mm Hg | 80–220 (dataset: 94–200; normal about 120) |
| **Serum cholesterol** (`chol`) | Amount of cholesterol (a fat) in the blood, mg/dl | 100–600 (dataset: 126–564) |
| **Fasting blood sugar > 120** (`fbs`) | Is blood sugar high after not eating? | Yes = 1, No = 0 |
| **Maximum heart rate** (`thalach`) | Highest heart beats per minute during an exercise test | 60–220 (dataset: 71–202) |
| **Exercise-induced angina** (`exang`) | Does exercise cause chest pain? | Yes = 1, No = 0 |
| **ST depression** (`oldpeak`) | How much a part of the ECG line (the "ST segment") drops during exercise compared to rest | 0.0–10.0 (dataset: 0–6.2) |

**What the chest-pain types mean, simply:**
- **Typical angina** — classic chest pain caused by the heart (pressure, on effort, relieved by rest).
- **Atypical angina** — chest pain that has only some of those classic signs.
- **Non-anginal pain** — chest pain probably not from the heart.
- **Asymptomatic** — no chest pain symptoms.

> Surprising fact: in this dataset, "asymptomatic" patients had the **highest** disease rate (73 %).
> These patients were sent for tests for other reasons. It is a pattern in this data, not a medical rule.

**Default values** in the form: age 54, male, non-anginal pain, BP 130, cholesterol 240, no high
sugar, max heart rate 150, no exercise angina, ST depression 1.0.

**Sample profiles** (made-up examples, not real patients):
- **A (lower-risk pattern):** 41, female, atypical angina, BP 120, chol 205, no high sugar,
  heart rate 172, no exercise angina, ST depression 0.0.
- **B (higher-risk pattern):** 63, male, asymptomatic, BP 150, chol 286, high sugar,
  heart rate 108, exercise angina, ST depression 2.8 → the model gives about **99 %**.

---

## 5. How the results work

### Probability
- A number from 0 % to 100 %.
- It means: "how much this input looks like the heart-disease patients in the data,
  according to the model".
- It is a **model score**, not a personal risk. 70 % does **not** mean "70 % chance of being ill".

### Prediction (the verdict)
- If the probability is **50 % or more**, the app says the input **resembles patterns associated
  with heart disease in the dataset**.
- If it is **under 50 %**, it says the input **does not strongly resemble** those patterns.
- The 50 % line is called the **threshold**.
- The gauge turns **orange** at 50 % or more and **blue** below 50 %.

### SHAP chart (the "why")
- SHAP is a method that splits the result into **one contribution per input**.
- Start from the **average** probability over training patients (about **42.7 %**).
- Each bar shows how much one input **pushed the probability up** (orange) or **down** (blue),
  in percentage points.
- Average + all bars = the final probability. Example for Sample B:
  42.7 % + (chest pain ≈ +13) + (max heart rate ≈ +12) + (ST depression ≈ +11) + (sex ≈ +7)
  + ... smaller bars ≈ **99 %**. (Numbers are percentage points, read from the chart.)

**How to explain a SHAP chart in the viva:**
> "The longest orange bar is 'Chest pain type = Asymptomatic'. This means that, for this person,
> having asymptomatic chest pain is the input that increased the model's probability the most.
> It shows how the model behaves, not what causes the disease."

### Model consensus
- All 4 models predict for the same input.
- "4 of 4 models agree" makes the result more convincing.
- If the models disagree, the input is a **borderline case**.

### Compared with the dataset
- For numbers: "Higher than 77 % of records" means 77 % of the 303 patients had a lower value.
- For categories: "48 % of records have this value".
- The group columns show the typical value in each class (median), e.g. maximum heart rate
  median 161 (no disease) vs 142 (disease).

---

## 6. Every file and folder

```
heart-disease-prediction/
├── app.py
├── heart_disease/      ← the machine-learning code
├── dashboard/          ← the website code
├── tests/              ← automatic checks
├── data/  models/  reports/  notebooks/  docs/
└── settings files (requirements, pyproject, .gitignore ...)
```

### Main file
| File | What it does | Why we need it |
|---|---|---|
| `app.py` | Starts the website: page settings, sidebar menu, which page to show | It is the "front door" — `streamlit run app.py` |

### `heart_disease/` — the machine-learning package
| File | What it does |
|---|---|
| `__init__.py` | Marks the folder as a Python package; lists the modules |
| `config.py` | **All settings in one place**: file paths, the 9 features, their labels, colours, random seed (42), disclaimer text |
| `download.py` | Downloads the dataset from the UCI website and saves `data/heart_cleveland.csv` |
| `data.py` | Cleans the data, makes the yes/no target (`num > 0`), splits into 80 % training / 20 % test |
| `features.py` | Prepares the inputs: scales numbers, turns chest-pain type into 4 yes/no columns |
| `models.py` | Defines the 4 models and the settings to try for each (the "grids") |
| `evaluation.py` | Calculates every score: nested CV, test results, ROC, repeated CV, learning curves, thresholds |
| `plots.py` | Draws all the PNG charts in `reports/figures/` |
| `explain.py` | Calculates the SHAP explanation for one prediction |
| `report.py` | Compares inputs with the dataset and builds the one-page PDF |
| `train.py` | Runs the whole training process from start to end and saves everything |

### `dashboard/` — the website package
| File | What it does |
|---|---|
| `__init__.py` | Marks the folder as a package |
| `loaders.py` | Loads models, data, tables and pictures (with friendly error messages if missing) |
| `charts.py` | Builds the interactive charts (gauge, leaderboard, SHAP bars, what-if line, ...) |
| `components.py` | Ready-made design pieces: hero banner, cards, page headers, footer, sidebar parts |
| `style.css` | The custom look: colours, cards, shadows, fonts, sizes |
| `styles.py` | The hover "lift" effect on cards |
| `views/home.py` | Home page |
| `views/predict.py` | Predict page (form, result, tabs, PDF) |
| `views/comparison.py` | Model Comparison page |
| `views/explainability.py` | Explainability page |
| `views/dataset.py` | Dataset page |
| `views/history.py` | History page |
| `views/health.py` | Health Awareness page |
| `views/about.py` | About page |

### `tests/` — automatic checks (41 tests)
| File | What it checks |
|---|---|
| `conftest.py` | Shared setup for the tests (loads data and models once) |
| `test_data.py` | Data has 303 rows, target is correct, cleaning removes bad rows, split is 80/20 |
| `test_models.py` | 4 models exist, preprocessing learns from training data only, selection uses CV not test |
| `test_report.py` | SHAP values add up to the probability, PDF is created, dataset comparison is correct |
| `test_app.py` | Every page opens without errors, predictions work for all 4 models, buttons work |
| `test_styles.py` | The design files contain nothing that would break the styling |

### Data and results folders
| Folder / file | What it holds |
|---|---|
| `data/heart_cleveland.csv` | The original dataset (303 rows, 14 columns) |
| `models/all_models.joblib` | The 4 trained models, saved to a file |
| `models/best_model.joblib` | Only the selected model (Logistic Regression) |
| `models/metadata.json` | Information about training: best model, features, settings, versions |
| `reports/tables/` | All results as CSV tables (open in Excel) |
| `reports/figures/` | All charts as PNG pictures |
| `notebooks/eda.ipynb` | The data exploration notebook (EDA) with charts and notes |
| `docs/methodology.md` | Detailed explanation of the methods |
| `docs/results.md` | All result tables and interpretation |
| `docs/deployment.md` | How to publish on GitHub and Streamlit Cloud |
| `docs/images/` | Screenshots of the app for the README |

### Settings files
| File | What it does |
|---|---|
| `README.md` | Front page of the project on GitHub |
| `PROJECT_GUIDE.md` | This guide |
| `requirements.txt` | Packages needed to **run the app** (with exact versions) |
| `requirements-dev.txt` | Extra packages to **train, test and develop** |
| `pyproject.toml` | Project information and settings for the test and lint tools |
| `.streamlit/config.toml` | App theme: colours, fonts, dark sidebar |
| `.gitignore` | Files git must not upload (venv, caches, proposal with student IDs) |
| `.gitattributes` | Tells git which files are binary (models, pictures) |
| `venv/` | Your private Python environment with all packages (not uploaded) |

---

## 7. The full workflow

```
Download data → Clean → Split 80/20 → Prepare features → Train + tune 4 models
→ Evaluate fairly → Select best → Explain → Save → Show in the app
```

1. **Get the data** (`download.py`) — 303 patients from UCI.
2. **Clean** (`data.py`) — check for duplicates, missing values and impossible values.
   Result: nothing had to be removed. (The only missing values were in 2 columns we don't use.)
3. **Make the target** — the original column `num` goes from 0 to 4 (severity).
   We turn it into yes/no: **`target = 1 if num > 0 else 0`**. Result: 164 no / 139 yes.
4. **Split** — 80 % for training (242 patients), 20 % for the final test (61 patients).
   "Stratified" means both parts keep the same yes/no balance.
5. **Prepare features** (`features.py`)
   - **Scaling**: put numbers on a similar scale (needed by Logistic Regression and SVM).
   - **One-hot encoding**: chest-pain type 1–4 becomes 4 yes/no columns, because the numbers
     are categories, not amounts.
   - These steps are inside a **pipeline**, so they learn only from the training data
     (this avoids "data leakage" — the test data must stay unseen).
6. **Train and tune** (`models.py`, `evaluation.py`) — each model tries many settings
   (**GridSearchCV**) and keeps the best ones.
7. **Evaluate fairly** — **nested cross-validation** on the training data, then **one** final
   check on the test data.
8. **Select** — the model with the highest cross-validated F1 wins: **Logistic Regression**.
9. **Extra analysis** — ROC/AUC, repeated CV, learning curves, threshold analysis.
10. **Explain** — feature importance and SHAP.
11. **Save** — models in `models/`, tables and charts in `reports/`.
12. **App** — `app.py` loads the saved models and shows everything.

---

## 8. The 4 models

### Logistic Regression ✅ (selected)
- Gives each input a **weight** (how important it is and in which direction).
- Adds them up and turns the total into a probability between 0 and 1 (using an "S-shaped" curve).
- **Simple, fast and easy to explain.** Best setting found: C = 3 (C controls how simple the model must stay).

### Decision Tree
- Asks a series of **yes/no questions**, like a flowchart:
  "Is chest pain asymptomatic? → Is max heart rate below 150? → ..."
- Easy to understand, but it can **memorise** the training data (over-fitting).
- Best settings: max depth 5, min samples per leaf 1.

### Random Forest
- Builds **many decision trees** (here 300), each on a random part of the data,
  and lets them **vote**.
- More stable than one tree. Best settings: 300 trees, max depth 3.

### SVM (Support Vector Machine)
- Tries to draw the **best dividing line (boundary)** between the two groups, with the widest
  possible gap. With the RBF "kernel" this line can bend.
- Wrapped in "calibration" so it can give probabilities. Best settings: C = 0.1, gamma = 0.3.

### Why Logistic Regression was selected
1. It had the **highest nested-CV F1 score: 0.743** (the rule we decided in advance).
2. It also had the best CV accuracy, precision and recall.
3. In repeated CV (50 rounds) it was again first on F1 (0.732) and AUC (0.842).
4. It **over-fits the least** (gap between training and validation score only 0.03).
5. It is the **easiest to explain** — important for a health-related project.
6. We did **not** choose it because of the test score (though it also scored best there: 91.8 %).

> The differences between Logistic Regression, SVM and Random Forest are small. Only the
> Decision Tree is clearly weaker.

---

## 9. All the metrics

First, four words from the **confusion matrix** (test set, Logistic Regression):

| | Model says "no disease" | Model says "disease" |
|---|---|---|
| **Really no disease (33)** | **TN = 30** (correct) | **FP = 3** (false alarm) |
| **Really disease (28)** | **FN = 2** (missed!) | **TP = 26** (correct) |

- **TP (true positive)** — sick, and the model said sick.
- **TN (true negative)** — healthy, and the model said healthy.
- **FP (false positive)** — healthy, but the model said sick (false alarm).
- **FN (false negative)** — sick, but the model said healthy (missed case — the most dangerous error).

| Metric | Simple meaning | Formula | Your result (LR, test) |
|---|---|---|---|
| **Accuracy** | How many answers were correct overall | (TP+TN) / all | (26+30)/61 = **91.8 %** |
| **Precision** | When it says "disease", how often is it right? | TP / (TP+FP) | 26/29 = **89.7 %** |
| **Recall** (sensitivity) | Of all sick people, how many did it find? | TP / (TP+FN) | 26/28 = **92.9 %** |
| **F1 score** | One number that balances precision and recall | 2·P·R / (P+R) | **0.912** |
| **ROC AUC** | How well it ranks sick people above healthy ones (1 = perfect, 0.5 = guessing) | area under ROC curve | **0.959** |

### Cross-validation (CV)
- Instead of testing once, split the training data into **5 parts**.
- Train on 4 parts, test on the 5th, and repeat 5 times. Take the average.
- **Nested CV** (what we used): the setting search happens *inside* each round, so the score is
  honest. Logistic Regression: **CV F1 = 0.743 ± 0.048**, CV accuracy 76.9 %.
- **Repeated CV (10 × 5)**: do 5-fold CV 10 times with different shuffles = **50 scores**.
  Logistic Regression: F1 **0.732 ± 0.061**, AUC **0.842 ± 0.051**.

### Why are test scores higher than CV scores?
- Test accuracy 91.8 % vs CV accuracy ~77 %.
- The test set has only **61 patients**. One patient changes accuracy by 1.6 %.
- Our 61 test patients happened to be easier than average.
- So the **CV numbers are the realistic estimate** (about 71–77 % accuracy).

### All 4 models (your results)

| Model | CV F1 | Test accuracy | Test precision | Test recall | Test F1 | Test AUC |
|---|---|---|---|---|---|---|
| **Logistic Regression** | **0.743** | **0.918** | 0.897 | **0.929** | **0.912** | 0.959 |
| Decision Tree | 0.681 | 0.803 | 0.750 | 0.857 | 0.800 | 0.870 |
| Random Forest | 0.674 | 0.902 | **0.923** | 0.857 | 0.889 | **0.962** |
| SVM | 0.700 | 0.836 | 0.781 | 0.893 | 0.833 | 0.947 |

---

## 10. All charts and figures

All in `reports/figures/` and shown in the app.

| Chart | What it shows | What we learned |
|---|---|---|
| `eda_class_distribution.png` | Number of patients with / without disease | Classes are balanced (164 vs 139), so no special fixing needed |
| `eda_histograms.png` | Each feature, split by disease / no disease | Disease patients: lower max heart rate (~139 vs ~158), higher ST depression (~1.6 vs ~0.6), more often asymptomatic chest pain and exercise angina, more often male |
| `eda_correlation_heatmap.png` | How strongly features move together (−1 to +1) | Strongest links to disease: exercise angina (+0.43), ST depression (+0.42), max heart rate (−0.42), chest pain (+0.41) |
| `metrics_comparison.png` | Accuracy, precision, recall, F1 for each model (test) | Logistic Regression best overall; Decision Tree weakest |
| `confusion_matrix_*.png` (4) | Correct and wrong answers for each model | LR made only 5 mistakes out of 61 (3 false alarms, 2 missed) |
| `roc_curves.png` | Recall vs false-alarm rate at every threshold | LR, RF and SVM are almost equal (AUC 0.95–0.96); Decision Tree lower (0.87) |
| `repeated_cv_boxplots.png` | Spread of 50 F1 and AUC scores per model | Same ranking as before; Decision Tree has the widest spread (least stable) |
| `learning_curves.png` | Training vs validation score as data grows | Decision Tree over-fits (0.90 vs 0.67). LR has the smallest gap. More data would help only a little |
| `threshold_analysis_logistic_regression.png` | Precision, recall, F1 at thresholds 0.10–0.90 | Lowering the threshold to 0.25 finds ≥ 90 % of sick patients, but doubles false alarms |
| `feature_importance_random_forest.png` | Which inputs the Random Forest uses most | Chest pain type, max heart rate, ST depression are most important |
| `feature_importance_decision_tree.png` | Same for the Decision Tree | Similar top features |
| `shap_summary_random_forest.png` | Each dot = one patient; right = pushes towards disease; red = high value | Asymptomatic chest pain, high ST depression, low max heart rate, exercise angina and male sex push towards disease |

### Threshold analysis in numbers (Logistic Regression)
| Threshold | Data | Recall | Precision | False alarms | Missed |
|---|---|---|---|---|---|
| 0.50 (normal) | training (CV) | 72 % | 75.5 % | 26 | 31 |
| 0.25 | training (CV) | 91 % | 66 % | 52 | 10 |
| 0.50 (normal) | test | 92.9 % | 89.7 % | 3 | 2 |
| 0.25 | test | **100 %** | 70 % | 12 | **0** |

**Lesson:** you can catch more sick people if you accept more false alarms. The app keeps the
normal 0.5 threshold; choosing a different one would be a medical decision.

---

## 11. How to run everything

Open **PowerShell** (or the VS Code terminal) in the project folder.

### First time only
```powershell
py -3.12 -m venv venv
venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

### Start the app (most common)
```powershell
venv\Scripts\python.exe -m streamlit run app.py
```
Open **http://localhost:8501**. Stop it with **Ctrl + C** in the terminal.

### Rebuild everything from scratch (optional)
```powershell
venv\Scripts\python.exe -m heart_disease.download    # 1. download the data
venv\Scripts\python.exe -m heart_disease.data        # 2. (optional) show the cleaning report
venv\Scripts\python.exe -m heart_disease.train       # 3. train all models (about 1 minute)
venv\Scripts\python.exe -m pytest                    # 4. run the 41 tests
venv\Scripts\python.exe -m streamlit run app.py      # 5. start the app
```

### Save your changes to GitHub
```powershell
git add .
git commit -m "Describe what changed"
git push
```
Repository: https://github.com/pollobnath03/heart-disease-risk-predictor

On **Mac/Linux**, use `python3 -m venv venv` and `venv/bin/python` instead of `venv\Scripts\python.exe`.

---

## 12. Common problems and fixes

| Problem | Cause | Fix |
|---|---|---|
| "Trained model files were not found" | Models not trained yet | Run `venv\Scripts\python.exe -m heart_disease.train` |
| "Dataset not found" | Data not downloaded | Run `venv\Scripts\python.exe -m heart_disease.download` |
| `ModuleNotFoundError: No module named 'streamlit'` (or another package) | Using the wrong Python, or packages not installed | Always use `venv\Scripts\python.exe ...`; reinstall with `pip install -r requirements-dev.txt` |
| "An Application Control policy has blocked this file" | Windows **Smart App Control** blocked a package file | Run the same command again; it usually works on the second try |
| Port 8501 is already in use | The app is already running in another terminal | Use that tab, close the other terminal, or run `streamlit run app.py --server.port 8502` |
| Page looks unstyled or old | Browser cached the old page | Press **F5** (or Ctrl + F5) to refresh |
| Fonts look plain | No internet (fonts come from Google Fonts) | Normal offline; everything else still works |
| Models won't load after updating packages | Saved models need the same scikit-learn version | Keep versions from `requirements.txt`, or retrain |
| `py -3.12` not found | Python 3.12 not installed | Install Python 3.12 from python.org (tick "Add to PATH") |
| `git push` asks to sign in | GitHub needs your login | Sign in with your GitHub account in the window that opens |
| Download fails | No internet or UCI website down | The dataset is already in `data/`; you can skip the download |

---

## 13. Limitations — why it is not a medical diagnosis

1. **Small and old data** — only 303 patients, from one US hospital, in 1988.
2. **Not representative** — mostly men; may not match people in Bangladesh or today.
3. **Mistakes happen** — the model can give false alarms and miss sick people.
4. **Only 9 inputs** — real doctors use many more tests (ECG, imaging, blood tests, history).
5. **Patterns, not causes** — SHAP and feature importance show what the model *uses*,
   not what *causes* heart disease.
6. **Test set is tiny** — 61 patients, so the 91.8 % accuracy is optimistic; CV says about 77 %.
7. **No clinical testing** — a medical tool must be tested on real patients and approved by
   authorities. This project was not.
8. **No advice on treatment** — the app never says to start, stop or change any treatment.
9. **Privacy** — nothing you type is saved; history disappears when you reload.

**That is why every page says:** *Educational use only — not a medical diagnosis.
Consult a qualified healthcare professional.*

---

## 14. 20 likely viva questions

1. **What does your project do?**
   It predicts whether a set of 9 health values resembles heart-disease patterns in the UCI
   Cleveland dataset, compares 4 models, and explains each prediction with SHAP.

2. **Which dataset did you use and why?**
   UCI Heart Disease, Cleveland subset (303 patients). It is public, well documented and widely
   used. We avoided the Kaggle 1,025-row version because it has duplicates.

3. **How did you create the target?**
   The original `num` is 0–4 (severity). We used `target = 1 if num > 0 else 0`, because our
   proposal defines a yes/no problem.

4. **Why these 9 features?**
   They were listed in our proposal and can be explained to a non-expert. We left out `ca` and
   `thal`, which also had missing values.

5. **How did you handle missing values and duplicates?**
   We checked both. There were no duplicates, and the only missing values were in `ca` and
   `thal`, which we don't use. So no rows were removed.

6. **What is one-hot encoding and why did you use it?**
   It turns a category into yes/no columns. Chest-pain type 1–4 are categories, not amounts,
   so "4" is not "four times 1".

7. **Why did you scale the features?**
   Logistic Regression and SVM are affected by the size of numbers (cholesterol ~240 vs ST
   depression ~1). Scaling puts them on a similar scale. Trees don't need it.

8. **What is data leakage and how did you avoid it?**
   Leakage is when test information sneaks into training. We used pipelines, so scaling and
   encoding learn only from the training data.

9. **Why stratified 80/20 split?**
   80/20 is a common choice. Stratified keeps the same disease/no-disease balance in both parts.

10. **What is cross-validation?**
    Splitting the training data into 5 parts, training on 4 and testing on 1, five times, then
    averaging. It gives a more reliable score than one test.

11. **What is nested cross-validation?**
    Two loops: the inner loop picks the best settings, the outer loop measures the score on data
    the search never saw. It prevents an over-optimistic score.

12. **What is GridSearchCV?**
    It tries every combination of settings in a list (a "grid") and keeps the best by CV score.

13. **Which model did you select and why?**
    Logistic Regression: highest nested-CV F1 (0.743), smallest over-fitting, and easiest to
    explain. We chose by CV, not by test score.

14. **Why F1 and not accuracy?**
    F1 balances precision and recall. In health, missing sick people matters, and accuracy alone
    can hide that.

15. **What are precision and recall, using your results?**
    Precision 89.7 %: when it said "disease", it was right 26 of 29 times. Recall 92.9 %: it
    found 26 of the 28 sick patients.

16. **Explain your confusion matrix.**
    30 true negatives, 26 true positives, 3 false alarms, 2 missed cases — 5 mistakes out of 61.

17. **Why is the test accuracy (91.8 %) higher than CV (~77 %)?**
    The test set is only 61 patients and happened to be easy. The CV estimate is more realistic.

18. **What is ROC AUC?**
    It measures how well the model ranks sick patients above healthy ones at every threshold.
    1 is perfect, 0.5 is guessing. Logistic Regression: 0.959 on the test set, 0.842 in repeated CV.

19. **What is SHAP and what does your SHAP chart show?**
    SHAP splits a prediction into one contribution per input. The most influential inputs are
    asymptomatic chest pain, ST depression, max heart rate, exercise angina and sex. It shows
    model behaviour, not medical causes.

20. **Can this app be used by doctors? What would you improve?**
    No. It is educational only: small, old, single-hospital data and no clinical testing.
    Improvements: more and newer data (including from Bangladesh), more features, external
    validation, and a doctor-chosen threshold.

**Bonus questions**
- *What does the Decision Tree learning curve show?* — Over-fitting: 0.90 on training vs 0.67 on validation.
- *What is the threshold analysis?* — Lowering the cut-off from 0.5 to 0.25 finds ≥ 90 % of sick
  patients but doubles false alarms. The trade-off is a medical decision.
- *What tools did you use?* — Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, SHAP,
  Streamlit, Altair, joblib, pytest.

---

## 15. Glossary of words

| Word | Simple meaning |
|---|---|
| **Machine learning** | The computer learns patterns from examples instead of being given rules |
| **Feature** | One input value (e.g. age) |
| **Target / label** | The answer we want to predict (disease yes/no) |
| **Training data** | Examples the model learns from (242 patients) |
| **Test data** | Examples kept aside to check the model at the end (61 patients) |
| **Model** | The learned "recipe" that turns inputs into a prediction |
| **Pipeline** | Preparation steps + model joined together, so they always run in the same order |
| **Hyperparameter** | A setting chosen before training (e.g. tree depth, C) |
| **Over-fitting** | The model memorises training data and does worse on new data |
| **Threshold** | The cut-off (50 %) that turns a probability into yes/no |
| **Probability** | A number from 0 to 1 (0 %–100 %) showing how strongly the model leans to "disease" |
| **Explainability** | Showing *why* the model gave an answer |
| **SHAP** | A method that measures each input's contribution to one prediction |
| **Streamlit** | A Python tool for making web apps quickly |
| **Virtual environment (venv)** | A private folder with the exact Python packages this project needs |
| **joblib** | Saves trained models to files and loads them again |
| **Median** | The middle value when numbers are sorted |
| **Standard deviation (std)** | How spread out the numbers are |

---

*Educational use only — not a medical diagnosis. Consult a qualified healthcare professional.*
