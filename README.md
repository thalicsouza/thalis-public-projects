# Project Customer Churn Prediction & Audience Segmentation

End-to-end churn prediction pipeline: exploratory analysis → feature engineering → model training → evaluation → audience segmentation → extended analysis → CRM-ready export.

**Dataset:** [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (7,043 customers, 21 features)

---

## Folder Structure

```
churn_predictions/
├── project_02_churn_prediction.ipynb   # Main notebook (all logic)
├── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Raw dataset (input)
├── churn_scored_audiences.csv          # Full dataset scored with churn probability
├── churn_crm.db                        # SQLite database with CRM action queue
├── churn_model_evaluation.png          # ROC curves + XGBoost feature importance
├── shap_importance.png                 # SHAP global feature importance
├── survival_analysis.png               # Kaplan-Meier survival curves
├── smote_pr_curve.png                  # Precision-Recall: baseline vs SMOTE
└── revenue_impact.png                  # Revenue impact simulation charts
```

---

## Environment

**Conda env:** `ab_test_env` (Python 3.12)

**System dependency** — required for XGBoost on macOS (Apple Silicon):
```bash
brew install libomp
```

**Python packages:**
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn shap lifelines imbalanced-learn
```

---

## Notebook Sections

### Setup
- Imports all libraries.
- XGBoost requires `libomp` at `/opt/homebrew/opt/libomp/lib/libomp.dylib` (installed via Homebrew).

---

### 1. Data Loading
**File read:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`

```python
df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
```

- Shape: 7,043 rows × 21 columns
- Churn rate: ~26.5%
- Alternative loader (commented out): BigQuery public dataset `bigquery-public-data.ml_datasets.telco_churn`

---

### 2. Exploratory Data Analysis
Three charts produced:
- **Churn distribution** — pie chart (~73.5% No / 26.5% Yes)
- **Tenure by churn** — histogram overlay; churners leave earlier
- **Monthly charges by churn** — box plot; churners pay more per month
- **Churn rate by Contract type** — month-to-month contracts churn far more
- **Churn rate by Payment method** — electronic check customers churn most

---

### 3. Feature Engineering
Key transformations:

| Feature | Logic |
|---|---|
| `TotalCharges` | Coerced to numeric; NaNs filled with median |
| `avg_monthly_spend` | `TotalCharges / (tenure + 1)` |
| `is_new_customer` | `1` if `tenure ≤ 3` months |
| `has_support` | `1` if `TechSupport == Yes` OR `OnlineBackup == Yes` |
| `target` | `1` if `Churn == Yes` |
| All categorical columns | Label-encoded with `sklearn.LabelEncoder` |

Final feature set: **22 features** after engineering.

---

### 4. Model Training
Train/test split: 80/20, stratified by target, `random_state=42`.

**Logistic Regression** (baseline — interpretable):
```python
LogisticRegression(max_iter=1000, class_weight='balanced')
```
Trained on `StandardScaler`-normalised features.

**XGBoost** (primary model):
```python
XGBClassifier(
    n_estimators=300, max_depth=4, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8,
    scale_pos_weight=(y==0).sum() / (y==1).sum()   # handles class imbalance
)
```
Trained on raw (unscaled) features.

---

### 5. Model Evaluation
**Output file:** `churn_model_evaluation.png`, `shap_importance.png`

Metrics reported:
- ROC-AUC (both models)
- Classification report (precision, recall, F1 per class)
- XGBoost top-15 feature importances (gain)
- SHAP TreeExplainer bar plot — global feature impact

Typical results:
- Logistic Regression AUC: ~0.84
- XGBoost AUC: ~0.85

---

### 6. Scoring & Audience Segmentation
**Output file:** `churn_scored_audiences.csv`

All 7,043 customers scored with `xgb.predict_proba(X)[:, 1]` and segmented:

| Segment | Churn Probability | CRM Action |
|---|---|---|
| High Risk | ≥ 70% | Immediate retention offer |
| Medium Risk | 40–70% | Nurture campaign |
| Low Risk | < 40% | Loyalty / upsell |

```python
df_scored['risk_tier'] = pd.cut(df_scored['churn_probability'], bins=[0, 0.4, 0.7, 1.0], ...)
```

---

### 7. Survival Analysis (Kaplan-Meier)
**Output file:** `survival_analysis.png`

**Library:** `lifelines`

Uses `KaplanMeierFitter` to model time-to-churn rather than a binary label:
- `duration` = `tenure` (months)
- `event_observed` = `Churn == Yes`

Two plots:
1. Overall survival curve (all customers) — median survival time printed
2. Survival curves split by **Contract type** — month-to-month customers drop off sharply in early months; two-year contracts maintain high survival through 72 months

---

### 8. SMOTE Oversampling
**Output file:** `smote_pr_curve.png`

**Library:** `imbalanced-learn`

```python
X_train_sm, y_train_sm = SMOTE(random_state=42).fit_resample(X_train, y_train)
```

- Balances training set from ~26% → 50% churn rate
- `xgb_smote` trained on resampled data
- Compared via **Precision-Recall curve** (more informative than ROC for imbalanced data)
- Average Precision (AP) reported for both baseline and SMOTE models

---

### 9. Retraining Pipeline with GridSearchCV
**Library:** `sklearn.pipeline.Pipeline`, `sklearn.model_selection.GridSearchCV`

Wraps `StandardScaler` + `LogisticRegression` into a leak-free pipeline:

```python
pipe = Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(...))])
```

Grid searched over:
- `clf__C`: `[0.01, 0.1, 1, 10]`
- `clf__penalty`: `['l1', 'l2']`
- `clf__solver`: `['liblinear']`

5-fold `StratifiedKFold`, scored by `roc_auc`. Best params and test AUC printed.

---

### 10. Revenue Impact Simulation
**Output file:** `revenue_impact.png`

Business assumptions (adjustable):

| Parameter | Default |
|---|---|
| Retention rate | 30% of contacted high-risk customers stay |
| Cost per CRM outreach | $5 |
| Tenure gain per retained customer | 12 months |

Outputs:
- Projected revenue saved
- Campaign cost
- ROI

Two charts:
1. Monthly revenue at risk by segment tier
2. High-risk tier: revenue lost with vs without campaign

---

### 11. CRM-Ready Export — SQLite
**Output file:** `churn_crm.db`

**Library:** `sqlite3` (Python stdlib — no install needed)

```python
conn = sqlite3.connect('churn_crm.db')
df_scored.to_sql('scored_audiences', conn, if_exists='replace', index=False)
```

Creates a `crm_action_queue` SQL view that joins churn probability with recommended action:

```sql
SELECT customerID, churn_probability, risk_tier, recommended_action
FROM crm_action_queue
WHERE risk_tier = 'High Risk'
ORDER BY churn_probability DESC;
```

---

## Output Files Summary

| File | Type | Produced by |
|---|---|---|
| `churn_scored_audiences.csv` | CSV | Section 6 — full dataset with churn probability + risk tier |
| `churn_crm.db` | SQLite DB | Section 12 — `scored_audiences` table + `crm_action_queue` view |
| `churn_model_evaluation.png` | PNG | Section 5 — ROC curves + XGBoost feature importances |
| `shap_importance.png` | PNG | Section 5 — SHAP global feature importance |
| `survival_analysis.png` | PNG | Section 8 — Kaplan-Meier survival curves |
| `smote_pr_curve.png` | PNG | Section 9 — Precision-Recall: baseline vs SMOTE |
| `revenue_impact.png` | PNG | Section 11 — Revenue at risk + campaign ROI |

---

## Key Variables (Kernel State)

| Variable | Type | Description |
|---|---|---|
| `df` | DataFrame | Raw dataset (7,043 × 21) |
| `df_model` | DataFrame | Preprocessed + engineered features |
| `X`, `y` | DataFrame / Series | Full feature matrix and target |
| `X_train`, `X_test` | DataFrame | Train/test split (unscaled) |
| `X_train_s`, `X_test_s` | ndarray | Scaled versions for Logistic Regression |
| `X_train_sm`, `y_train_sm` | DataFrame / Series | SMOTE-resampled training set |
| `lr` | LogisticRegression | Baseline model |
| `xgb` | XGBClassifier | Primary model |
| `xgb_smote` | XGBClassifier | Model trained on SMOTE data |
| `best_pipe` | Pipeline | Best pipeline from GridSearchCV |
| `df_scored` | DataFrame | Scored audiences with risk tier |
| `scaler` | StandardScaler | Fitted scaler (for lr inference) |
| `features` | list | 22 feature names used in both models |
