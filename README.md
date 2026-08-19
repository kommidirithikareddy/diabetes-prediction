# Diabetes Prediction

Predicts whether a patient has diabetes from 8 basic clinical measurements — a classic binary classification project, built as a guided, step-by-step learning exercise (not a black-box notebook dump).

## The problem

Given a patient's pregnancies, glucose level, blood pressure, skin thickness, insulin, BMI, diabetes pedigree function, and age, predict whether they have diabetes (`1`) or not (`0`).

## Dataset

**Pima Indians Diabetes Database** — 768 patients, 8 features + binary outcome, sourced from Kaggle (`uciml/pima-indians-diabetes-database`).

**A key data-quality catch:** `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI` all use `0` as a placeholder for "not measured" — a real value of `0` is medically impossible for these. Left untreated, this silently corrupts any model trained on the raw data. The notebook walks through detecting this (via `.describe()`) and fixing it (converting to `NaN`, then median-imputing using **only training-set statistics**, to avoid leaking test-set information into preprocessing).

## Approach

1. **EDA** — class balance, feature distributions, correlation heatmap
2. **Fix hidden missing data** — described above
3. **Train/test split** — 80/20, stratified, split *before* imputation to prevent leakage
4. **Two models** — Logistic Regression (interpretable baseline) vs. Random Forest
5. **Metrics beyond accuracy** — precision, recall, F1, ROC-AUC (accuracy alone is misleading on this ~65/35 imbalanced dataset)
6. **Improve recall** — `class_weight="balanced"`, then a cross-validated threshold tuned for a target recall (since missing an actual diabetic is worse than a false alarm)
7. **Explainability** — SHAP summary plot showing which features actually drive predictions

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.708 | 0.600 | 0.500 | 0.545 | 0.813 |
| Random Forest | 0.740 | 0.659 | 0.537 | 0.592 | 0.816 |
| RF + `class_weight="balanced"` | 0.740 | 0.617 | 0.685 | 0.649 | 0.829 |
| **RF + balanced + tuned threshold (0.31)** | 0.714 | 0.558 | **0.889** | **0.686** | 0.829 |

The final model catches **89% of actual diabetics** (missing only 6 of 54 in the test set) — a big improvement over the naive baseline's 50% recall, at the cost of more false alarms. For a screening tool, that's the right trade-off: a false alarm means a follow-up test, a missed case means an undetected diabetic.

### Class balance
![Class balance](outputs/class_balance.png)

### Feature distributions
![Feature distributions](outputs/feature_distributions.png)

### Correlation heatmap
![Correlation heatmap](outputs/correlation_heatmap.png)

### Model comparison — confusion matrices
| Logistic Regression | Random Forest | Tuned Random Forest |
|---|---|---|
| ![LR confusion matrix](outputs/confusion_matrix_logreg.png) | ![RF confusion matrix](outputs/confusion_matrix_rf.png) | ![Tuned RF confusion matrix](outputs/confusion_matrix_tuned_rf.png) |

### ROC curve
![ROC curve](outputs/roc_curve.png)

### SHAP feature importance
Glucose, BMI, and Age turned out to be the strongest predictors — all in the medically expected direction (higher value → pushes toward "diabetic"). This is a good sign the model learned real signal, not noise.

![SHAP summary](outputs/shap_summary.png)

## Files

- `diabetes_prediction.ipynb` — the main notebook, built cell-by-cell with explanatory markdown throughout
- `diabetes_prediction_123.ipynb` — a fully pre-executed reference copy (all outputs included) — useful if you just want to see the full run without re-executing
- `outputs/` — extracted result images (also embedded above)

## How to run

```bash
pip install -r requirements.txt
jupyter notebook diabetes_prediction.ipynb
```

Dataset: download `diabetes.csv` from [Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) and place it at `../data/diabetes.csv` relative to this folder (or adjust the path in the notebook).

## What I learned

- Hidden missing data disguised as valid values (`0`) is a common, easy-to-miss trap in real datasets
- Always split before preprocessing/imputing — fitting transforms on the full dataset leaks test information into training
- Accuracy alone is a misleading metric on imbalanced data; recall/precision/F1/ROC-AUC tell a fuller story
- `class_weight="balanced"` and threshold tuning can improve a model more than switching to a fancier algorithm
- SHAP makes a "black box" model's reasoning inspectable — important for trust in a healthcare context
