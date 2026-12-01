
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "customers_cleaned.csv"
MODEL_PATH = ROOT / "models" / "best_churn_model.joblib"
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load data and trained model
df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)

X = df.drop(columns=["Churn", "customerID"])
y = df["Churn"].map({"No": 0, "Yes": 1})

# Recreate the same test split used during training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

# Predictions
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

sns.set_theme(style="whitegrid")


# --------------------------------------------------
# 1. CONFUSION MATRIX
# --------------------------------------------------

cm = confusion_matrix(y_test, predictions)

fig, ax = plt.subplots(figsize=(7, 5))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Retained", "Churned"],
).plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
)

ax.set_title("Customer Churn - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=150,
)
plt.close()


# --------------------------------------------------
# 2. ROC CURVE
# --------------------------------------------------

fpr, tpr, thresholds = roc_curve(
    y_test,
    probabilities,
)

auc_score = roc_auc_score(
    y_test,
    probabilities,
)

fig, ax = plt.subplots(figsize=(7, 5))

ax.plot(
    fpr,
    tpr,
    label=f"Logistic Regression (AUC = {auc_score:.3f})",
)

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier",
)

ax.set_title("Receiver Operating Characteristic")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "roc_curve.png",
    dpi=150,
)
plt.close()


# --------------------------------------------------
# 3. LOGISTIC REGRESSION COEFFICIENTS
# --------------------------------------------------

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

feature_names = preprocessor.get_feature_names_out()
coefficients = classifier.coef_[0]

importance = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients,
})

importance = importance.sort_values(
    "Coefficient",
    ascending=False,
)

top_positive = importance.head(10)
top_negative = importance.tail(10)

selected = pd.concat([
    top_positive,
    top_negative,
])

selected = selected.sort_values("Coefficient")

fig, ax = plt.subplots(figsize=(10, 8))

ax.barh(
    selected["Feature"],
    selected["Coefficient"],
)

ax.axvline(0, linestyle="--")

ax.set_title(
    "Logistic Regression: Features Associated with Churn"
)
ax.set_xlabel("Model Coefficient")
ax.set_ylabel("Customer Feature")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "feature_coefficients.png",
    dpi=150,
)
plt.close()

# Save full coefficient table
importance.to_csv(
    OUTPUT_DIR / "feature_coefficients.csv",
    index=False,
)

print("\n========== MODEL EVALUATION ==========")
print(f"ROC-AUC: {auc_score:.4f}")
print("\nConfusion Matrix:")
print(cm)

print("\nTop positive coefficients:")
print(top_positive.to_string(index=False))

print("\nTop negative coefficients:")
print(top_negative.to_string(index=False))

print("\nEvaluation completed.")
print("Visualizations saved in:", OUTPUT_DIR)
