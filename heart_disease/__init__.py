"""Core machine-learning package of the Heart Disease Prediction project.

Modules
    config      paths, feature definitions, settings and colours (single source of truth)
    download    fetch the UCI Cleveland dataset        ->  python -m heart_disease.download
    data        clean the data, binary target, stratified split
    features    the ColumnTransformer (scaling / one-hot encoding)
    models      the four pipelines and their hyperparameter grids
    evaluation  nested CV, test metrics, ROC, repeated CV, learning curves, thresholds
    plots       every report figure (matplotlib / seaborn / SHAP)
    explain     SHAP explanation of a single prediction
    report      dataset comparison and the one-page PDF summary
    train       the full training pipeline                ->  python -m heart_disease.train

Educational use only - not a medical diagnostic tool.
"""

__version__ = "1.0.0"
