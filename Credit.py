# %% [markdown]
# 
# # Credit Card Fraud Detection (Highly Imbalanced Classification)
# 
# Identify fraudulent transactions from anonymized credit card transaction data.  
# This notebook demonstrates **end‑to‑end ML** for an extreme class imbalance scenario using:
# - Exploratory data analysis (EDA)
# - Robust train/validation split with stratification
# - Preprocessing & scaling
# - **Baseline classifiers** with `class_weight='balanced'`
# - **Anomaly detection** methods (Isolation Forest)
# - **Threshold tuning** for business‑aligned precision/recall
# - **PR‑AUC** (more informative than ROC‑AUC for imbalanced data)
# - Optional **SMOTE** (oversampling) for comparison
# - Model saving for deployment
# 

# %%

# If you run into missing packages, uncomment and run:
# %pip install -U scikit-learn imbalanced-learn pandas matplotlib numpy
# (Avoid seaborn for plots; we will use pure matplotlib as requested.)

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import IsolationForest

# Optional: SMOTE
try:
    from imblearn.over_sampling import SMOTE
    IMBLEARN_AVAILABLE = True
except Exception:
    IMBLEARN_AVAILABLE = False

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


# %% [markdown]
# 
# ## 1) Load Data
# 
# - Expected file: **`creditcard.csv`** (Kaggle anonymized dataset) in the same folder as this notebook.  
#   Columns typically include `V1..V28`, `Time`, `Amount`, and target `Class` (1 = fraud, 0 = normal).  
# - If you have a different file, set `DATA_PATH` accordingly and ensure the target column name in `TARGET_COL`.
# 

# %%

# === Configure your dataset here ===
DATA_PATH = "default.xls"   # Change to your file path if different
TARGET_COL = "Y"
      # Change if your target is named differently, e.g., "is_fraud"

assert os.path.exists(DATA_PATH), f"File not found: {DATA_PATH}. Place creditcard.csv next to this notebook or update DATA_PATH."

# Memory-friendly read
df = pd.read_excel(DATA_PATH)
print("Shape:", df.shape)
df.head()


# %% [markdown]
# ### Basic Info & Class Balance

# %%
display(df.describe().T)

# Check target distribution
assert TARGET_COL in df.columns, f"Expected target column '{TARGET_COL}' not found. Found columns: {df.columns.tolist()}"

# 🔹 Convert target column to numeric (fix mixed int/str issue)
df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce").astype("Int64")

# 🔹 Drop rows where target is missing (optional but safer)
df = df.dropna(subset=[TARGET_COL])

# Class distribution
class_counts = df[TARGET_COL].value_counts().sort_index()
print("Class counts:\n", class_counts)
print("Fraud rate = {:.6f}%".format(100 * class_counts.get(1, 0) / class_counts.sum()))

# Plot class imbalance
plt.figure()
class_counts.plot(kind='bar')
plt.title("Class Distribution")
plt.xlabel("Class")
plt.ylabel("Count")
plt.show()


# %% [markdown]
# 
# ## 2) Train/Validation Split & Preprocessing
# We stratify by the target to preserve the small fraud rate in both splits.  
# We **scale** numeric features (especially `Amount`, `Time`) to help linear models.
# 

# %%
# Separate features & target
y = df[TARGET_COL].astype(int).values
X = df.drop(columns=[TARGET_COL])

# Convert features to numeric where possible
for col in X.columns:
    X[col] = pd.to_numeric(X[col], errors="coerce")

# Select numeric columns for scaling
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
print("Numeric columns after conversion:", num_cols)

# Scale numeric features
scaler = StandardScaler()
X_scaled = X.copy()
X_scaled[num_cols] = scaler.fit_transform(X[num_cols])

# Train-test split
X_train, X_val, y_train, y_val = train_test_split(
    X_scaled, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
X_train.shape, X_val.shape


# %% [markdown]
# ## 3) Evaluation Utilities

# %%

def evaluate_scores(y_true, y_score, threshold=0.5, verbose=True, label="Model"):
    """Compute ROC-AUC, PR-AUC, confusion matrix at given threshold."""
    roc = roc_auc_score(y_true, y_score)
    pr  = average_precision_score(y_true, y_score)

    y_pred = (y_score >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    tn, fp, fn, tp = cm.ravel()

    if verbose:
        print(f"[{label}] ROC-AUC: {roc:.4f} | PR-AUC: {pr:.4f}")
        print("Confusion Matrix (threshold=%.3f):" % threshold)
        print(pd.DataFrame(cm, index=['Actual 0','Actual 1'], columns=['Pred 0','Pred 1']))
        # Derived metrics
        precision = tp / (tp + fp) if (tp+fp)>0 else 0.0
        recall    = tp / (tp + fn) if (tp+fn)>0 else 0.0
        f1        = 2*precision*recall/(precision+recall) if (precision+recall)>0 else 0.0
        print(f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}")
    return roc, pr

def plot_roc_pr(y_true, y_score, label="Model"):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    prec, rec, _ = precision_recall_curve(y_true, y_score)

    plt.figure()
    plt.plot(fpr, tpr, label=label)
    plt.plot([0,1],[0,1],'--')
    plt.xlabel('FPR')
    plt.ylabel('TPR')
    plt.title('ROC Curve')
    plt.legend()
    plt.show()

    plt.figure()
    plt.plot(rec, prec, label=label)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve (PR)')
    plt.legend()
    plt.show()

def optimal_threshold_for_f1(y_true, y_score):
    prec, rec, thr = precision_recall_curve(y_true, y_score)
    # Skip last threshold (scikit adds extra point where threshold is 1 more than max score)
    best_f1, best_thr = 0.0, 0.5
    for p, r, t in zip(prec[:-1], rec[:-1], thr):
        f1 = 2*p*r/(p+r) if (p+r)>0 else 0.0
        if f1 > best_f1:
            best_f1, best_thr = f1, float(t)
    return best_thr, best_f1


# %% [markdown]
# ## 4) Baseline Classifiers

# %%

# Logistic Regression with class weighting
log_clf = LogisticRegression(max_iter=500, class_weight='balanced', n_jobs=None, random_state=RANDOM_STATE)
log_clf.fit(X_train, y_train)
log_scores = log_clf.predict_proba(X_val)[:,1]

thr, best_f1 = optimal_threshold_for_f1(y_val, log_scores)
print(f"[LogReg] Best F1 threshold: {thr:.4f} (F1={best_f1:.4f})\n")
evaluate_scores(y_val, log_scores, threshold=thr, label="LogisticRegression (balanced)")
plot_roc_pr(y_val, log_scores, label="LogReg (balanced)")


# %%

rf_clf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    n_jobs=-1,
    class_weight='balanced',
    random_state=RANDOM_STATE
)
rf_clf.fit(X_train, y_train)
rf_scores = rf_clf.predict_proba(X_val)[:,1]

thr_rf, best_f1_rf = optimal_threshold_for_f1(y_val, rf_scores)
print(f"[RandomForest] Best F1 threshold: {thr_rf:.4f} (F1={best_f1_rf:.4f})\n")
evaluate_scores(y_val, rf_scores, threshold=thr_rf, label="RandomForest (balanced)")
plot_roc_pr(y_val, rf_scores, label="RandomForest (balanced)")


# %% [markdown]
# ## 5) Anomaly Detection (Isolation Forest)

# %%

# Train on *all* data but set contamination to approximate fraud rate from training set
fraud_rate_train = y_train.mean() if y_train.mean() > 0 else 0.001
iso = IsolationForest(
    n_estimators=300,
    contamination=float(fraud_rate_train),
    random_state=RANDOM_STATE,
    n_jobs=-1
)
iso.fit(X_train)  # uses only X to learn "normality"
# decision_function -> higher means more normal; so invert for anomaly score
iso_scores = -iso.decision_function(X_val)

thr_iso, best_f1_iso = optimal_threshold_for_f1(y_val, iso_scores)
print(f"[IsolationForest] Best F1 threshold: {thr_iso:.4f} (F1={best_f1_iso:.4f})\n")
evaluate_scores(y_val, iso_scores, threshold=thr_iso, label="IsolationForest (anomaly score)")
plot_roc_pr(y_val, iso_scores, label="IsolationForest")


# %% [markdown]
# ## 6) Optional: SMOTE Oversampling (Compare Carefully)

# %%

if IMBLEARN_AVAILABLE:
    smote = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
    X_tr_sm, y_tr_sm = smote.fit_resample(X_train, y_train)
    print("Resampled shape:", X_tr_sm.shape, "| Class balance:", np.mean(y_tr_sm))

    log_sm = LogisticRegression(max_iter=500, n_jobs=None, random_state=RANDOM_STATE)
    log_sm.fit(X_tr_sm, y_tr_sm)
    log_sm_scores = log_sm.predict_proba(X_val)[:,1]
    thr_sm, best_f1_sm = optimal_threshold_for_f1(y_val, log_sm_scores)
    print(f"[LogReg + SMOTE] Best F1 threshold: {thr_sm:.4f} (F1={best_f1_sm:.4f})\n")
    evaluate_scores(y_val, log_sm_scores, threshold=thr_sm, label="LogReg + SMOTE")
    plot_roc_pr(y_val, log_sm_scores, label="LogReg + SMOTE")
else:
    print("imblearn not found. To enable SMOTE: %pip install imbalanced-learn")


# %% [markdown]
# ## 7) Threshold for Precision or Recall Targets

# %%

def threshold_for_precision(y_true, y_score, target_precision=0.90):
    prec, rec, thr = precision_recall_curve(y_true, y_score)
    # pick smallest threshold that achieves >= target precision
    for p, t in zip(prec[:-1], thr):
        if p >= target_precision:
            return float(t)
    return 0.5

target_precision = 0.95  # Example business target
thr_p = threshold_for_precision(y_val, rf_scores, target_precision=target_precision)
print(f"Threshold achieving >= {target_precision:.0%} precision (RandomForest): {thr_p:.4f}")
evaluate_scores(y_val, rf_scores, threshold=thr_p, label=f"RandomForest @ {target_precision:.0%} precision")


# %% [markdown]
# ## 8) Save Model

# %%

import joblib
# Example: save the RandomForest and the scaler
joblib.dump(rf_clf, "rf_fraud_model.joblib")
joblib.dump(scaler, "scaler.joblib")
print("Saved rf_fraud_model.joblib and scaler.joblib") 


# %% [markdown]
# 
# ## 9) Next Steps
# - Add **cross‑validation** with stratified folds for more robust estimates.
# - Try **LightGBM/XGBoost** (often strong on tabular + imbalanced).
# - Engineer **time‑aware** validation (avoid leakage when using `Time`).
# - Calibrate probabilities with **Platt scaling** or **isotonic regression** when necessary.
# - Deploy with a **threshold** chosen on validation data that aligns with business costs.
# 


