# Heart Disease Predictive Model

A binary classification project predicting heart disease from the [2020 CDC Behavioral Risk Factor Surveillance System](https://www.cdc.gov/brfss/) survey data (`heart_2020_cleaned.csv`, ~320k responses, ~8.6% positive class).

The full workflow lives in [HeartDisease.ipynb](HeartDisease.ipynb): data loading, preprocessing, feature engineering, model training, evaluation, and a Gradio demo.

## Dataset

The notebook attempts to download `heart_2020_cleaned.csv` automatically on first run if it isn't present.

## Setup

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

In VS Code, open the notebook and select the `.venv` interpreter as the kernel.

## Approach

- **Preprocessing:** Yes/No columns mapped to {0,1}; multi-category columns kept as pandas `category` dtype for native LightGBM/CatBoost handling.
- **Class imbalance:** handled via `class_weight='balanced'` rather than SMOTE (avoids leakage when applied pre-split).
- **Feature engineering:** clinically-driven risk score, age-numeric interaction with health burden.
- **Feature selection:** LightGBM importance via `SelectFromModel`, fit on training data only.
- **Split:** `StratifiedShuffleSplit` to preserve the natural positive-class rate.
- **Models compared:** KNN, Logistic Regression, Random Forest, Gradient Boosting, XGBoost, LightGBM, CatBoost, Naive Bayes, MLP, plus Stacking/Voting ensembles.
- **Evaluation:** 5-fold cross-validation via `cross_val_predict`, ROC/AUC, accuracy, precision/recall/F1, MCC.
- **Tuning:** Optuna for hyperparameter search.
- **Serving:** trained model saved with joblib; Gradio app for interactive predictions.
