"""
Customer Churn Prediction Model
================================
Compares Logistic Regression, Random Forest, and Gradient Boosting
on a synthetic subscription-service dataset.

Install dependencies:
    pip install pandas numpy scikit-learn xgboost matplotlib seaborn
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. SYNTHETIC DATA GENERATION
# ─────────────────────────────────────────────

np.random.seed(42)
N = 10_000

def generate_churn_dataset(n=10_000):
    """
    Generates a realistic subscription-service churn dataset.
    Features mirror telco/SaaS customer data patterns.
    """
    df = pd.DataFrame()

    # --- Demographics ---
    df["senior_citizen"]  = np.random.binomial(1, 0.16, n)
    df["has_partner"]     = np.random.binomial(1, 0.48, n)
    df["has_dependents"]  = np.random.binomial(1, 0.30, n)

    # --- Account info ---
    df["tenure"]          = np.random.randint(1, 73, n)           # months
    df["contract_type"]   = np.random.choice(
        ["Month-to-month", "One year", "Two year"],
        n, p=[0.55, 0.24, 0.21]
    )
    df["paperless_billing"] = np.random.binomial(1, 0.59, n)
    df["payment_method"]  = np.random.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        n, p=[0.34, 0.23, 0.22, 0.21]
    )

    # --- Service usage ---
    df["monthly_charges"] = np.round(np.random.uniform(18, 120, n), 2)
    df["total_charges"]   = np.round(
        df["monthly_charges"] * df["tenure"] * np.random.uniform(0.85, 1.10, n), 2
    )
    df["tech_support"]    = np.random.binomial(1, 0.29, n)
    df["internet_service"] = np.random.choice(
        ["DSL", "Fiber optic", "No"], n, p=[0.34, 0.44, 0.22]
    )
    df["login_frequency"] = np.random.poisson(18, n).clip(0, 60)   
    df["support_tickets"] = np.random.poisson(1.5, n).clip(0, 10)

    # --- Churn label (realistic rule-based probability) ---
    churn_prob = (
        0.35 * (df["contract_type"] == "Month-to-month").astype(float)
        + 0.10 * (df["contract_type"] == "One year").astype(float)
        + 0.20 * ((df["monthly_charges"] > 75) & (df["tenure"] < 12)).astype(float)
        + 0.15 * (df["support_tickets"] >= 3).astype(float)
        + 0.10 * (df["login_frequency"] < 8).astype(float)
        + 0.08 * (df["tech_support"] == 0).astype(float)
        + 0.05 * df["senior_citizen"]
        - 0.15 * (df["tenure"] > 36).astype(float)
    ).clip(0.03, 0.95)

    df["churn"] = np.random.binomial(1, churn_prob, n)
    return df


df = generate_churn_dataset(N)
print(f"Dataset shape : {df.shape}")
print(f"Churn rate    : {df['churn'].mean():.1%}\n")

# ─────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────

# Encode categoricals
cat_cols = ["contract_type", "payment_method", "internet_service"]

# One LabelEncoder per categorical column
encoders = {}
for col in cat_cols:
    encoder = LabelEncoder()
    df[col + "_enc"] = encoder.fit_transform(df[col])
    encoders[col] = encoder

feature_cols = [
    "senior_citizen", "has_partner", "has_dependents",
    "tenure", "contract_type_enc", "paperless_billing",
    "payment_method_enc", "monthly_charges", "total_charges",
    "tech_support", "internet_service_enc",
    "login_frequency", "support_tickets",
]

X = df[feature_cols]
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}\n")

# ─────────────────────────────────────────────
# 3. MODEL DEFINITIONS
# ─────────────────────────────────────────────

models = {
    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("clf",     LogisticRegression(
            C=1.0, max_iter=1000, random_state=42, class_weight="balanced"
        )),
    ]),
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf",     RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=5,
            class_weight="balanced", random_state=42, n_jobs=-1
        )),
    ]),
    "Gradient Boosting": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("clf",     GradientBoostingClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=5,
            subsample=0.8, random_state=42
        )),
    ]),
}

# ─────────────────────────────────────────────
# 4. TRAINING & EVALUATION
# ─────────────────────────────────────────────

results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print(f"{'Model':<25} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7}")
print("─" * 60)

for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    y_pred  = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall":    recall_score(y_test, y_pred, zero_division=0),
        "f1":        f1_score(y_test, y_pred, zero_division=0),
        "roc_auc":   roc_auc_score(y_test, y_proba),
        "y_pred":    y_pred,
        "y_proba":   y_proba,
        "cv_f1":     cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1").mean(),
    }
    results[name] = metrics
    print(
        f"{name:<25} "
        f"{metrics['accuracy']:>7.3f} "
        f"{metrics['precision']:>7.3f} "
        f"{metrics['recall']:>7.3f} "
        f"{metrics['f1']:>7.3f} "
        f"{metrics['roc_auc']:>7.3f}"
    )

# ─────────────────────────────────────────────
# 5. DETAILED REPORT FOR BEST MODEL
# ─────────────────────────────────────────────

best_name = max(results, key=lambda k: results[k]["roc_auc"])
print(f"\n─── Best model: {best_name} ───")
print(classification_report(y_test, results[best_name]["y_pred"],
                             target_names=["No Churn", "Churn"]))

# ─────────────────────────────────────────────
# 6. FEATURE IMPORTANCE
# ─────────────────────────────────────────────

gb_clf = models["Gradient Boosting"].named_steps["clf"]
importances = pd.Series(
    gb_clf.feature_importances_, index=feature_cols
).sort_values(ascending=False)
print("\nTop 10 features (Gradient Boosting):")
print(importances.head(10).to_string())

# ─────────────────────────────────────────────
# 7. VISUALIZATIONS
# ─────────────────────────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle("Customer Churn Prediction — Model Analysis", fontsize=14, fontweight="bold", y=1.01)
colors = {"Logistic Regression": "#378ADD", "Random Forest": "#1D9E75", "Gradient Boosting": "#639922"}

# ── 7a. ROC Curves ──────────────────────────
ax = axes[0, 0]
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
    ax.plot(fpr, tpr, label=f"{name} (AUC={res['roc_auc']:.3f})", color=colors[name], linewidth=2)
ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random baseline")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("ROC Curves"); ax.legend(fontsize=9); ax.grid(alpha=0.3)

# ── 7b. Metrics Comparison ──────────────────
ax = axes[0, 1]
metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]
x = np.arange(len(metric_names)); width = 0.25
for i, (name, res) in enumerate(results.items()):
    vals = [res[m] for m in metric_names]
    ax.bar(x + i * width, vals, width, label=name, color=colors[name], alpha=0.85)
ax.set_xticks(x + width); ax.set_xticklabels(["Accuracy","Precision","Recall","F1","AUC"], fontsize=9)
ax.set_ylim(0.7, 1.0); ax.set_title("Model Metrics Comparison")
ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

# ── 7c. Confusion Matrix (best model) ───────
ax = axes[1, 0]
cm = confusion_matrix(y_test, results[best_name]["y_pred"])
sns.heatmap(cm, annot=True, fmt="d", cmap="YlGn", ax=ax,
            xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title(f"Confusion Matrix — {best_name}")

# ── 7d. Feature Importance ──────────────────
ax = axes[1, 1]
top10 = importances.head(10)
bars = ax.barh(top10.index[::-1], top10.values[::-1], color="#639922", alpha=0.85)
ax.set_xlabel("Importance score")
ax.set_title("Feature Importance (Gradient Boosting)")
ax.grid(axis="x", alpha=0.3)
for bar, val in zip(bars, top10.values[::-1]):
    ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", fontsize=8)

plt.tight_layout()
plt.savefig("churn_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
print("\nPlot saved to churn_analysis.png")

# ─────────────────────────────────────────────
# 8. LIVE PREDICTOR FUNCTION
# ─────────────────────────────────────────────

def predict_churn_risk(customer: dict) -> dict:
    """
    Predict churn probability for a single customer.

    Example
    -------
    predict_churn_risk({
        "senior_citizen": 0,
        "has_partner": 1,
        "has_dependents": 0,
        "tenure": 6,
        "contract_type": "Month-to-month",
        "paperless_billing": 1,
        "payment_method": "Electronic check",
        "monthly_charges": 89.5,
        "total_charges": 537.0,
        "tech_support": 0,
        "internet_service": "Fiber optic",
        "login_frequency": 5,
        "support_tickets": 4,
    })
    """
    row = customer.copy()
    for col in cat_cols:
        row[col + "_enc"] = encoders[col].transform([row.pop(col)])[0]

    X_new = pd.DataFrame([row])[feature_cols]
    best_pipe = models[best_name]
    prob = best_pipe.predict_proba(X_new)[0, 1]
    label = "High" if prob >= 0.6 else "Medium" if prob >= 0.35 else "Low"
    return {"churn_probability": round(prob, 4), "risk_level": label}


# ── Demo prediction ──────────────────────────
sample = {
    "senior_citizen": 0,
    "has_partner": 0,
    "has_dependents": 0,
    "tenure": 5,
    "contract_type": "Month-to-month",
    "paperless_billing": 1,
    "payment_method": "Electronic check",
    "monthly_charges": 95.0,
    "total_charges": 475.0,
    "tech_support": 0,
    "internet_service": "Fiber optic",
    "login_frequency": 3,
    "support_tickets": 5,
}
pred = predict_churn_risk(sample)
print(f"\nSample prediction → churn prob: {pred['churn_probability']:.1%}  |  risk: {pred['risk_level']}")
