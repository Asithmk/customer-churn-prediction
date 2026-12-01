
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "processed" / "customers_cleaned.csv"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("\n========== MODEL TRAINING ==========")
print("Dataset shape:", df.shape)

# Remove customer identifier: it is not a useful
# predictive feature.
X = df.drop(columns=["Churn", "customerID"])

# Convert target into binary values.
y = df["Churn"].map({"No": 0, "Yes": 1})


# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            StandardScaler(),
            numeric_features,
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features,
        ),
    ]
)


# --------------------------------------------------
# TRAIN / TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# --------------------------------------------------
# DEFINE MODELS
# --------------------------------------------------

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ),
}


# --------------------------------------------------
# TRAIN AND EVALUATE
# --------------------------------------------------

results = {}
trained_models = {}

for model_name, classifier in models.items():

    print(f"\n========== {model_name} ==========")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }

    results[model_name] = metrics
    trained_models[model_name] = pipeline

    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Retained", "Churned"],
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))


# --------------------------------------------------
# SELECT BEST MODEL USING ROC-AUC
# --------------------------------------------------

best_model_name = max(
    results,
    key=lambda name: results[name]["roc_auc"],
)

best_model = trained_models[best_model_name]

model_path = MODEL_DIR / "best_churn_model.joblib"
joblib.dump(best_model, model_path)


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

results_path = OUTPUT_DIR / "model_metrics.json"

with open(results_path, "w") as file:
    json.dump(
        {
            "selected_model": best_model_name,
            "results": results,
        },
        file,
        indent=4,
    )


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n========== MODEL COMPARISON ==========")

for name, metrics in results.items():
    print(
        f"{name}: "
        f"ROC-AUC={metrics['roc_auc']:.4f}, "
        f"F1={metrics['f1_score']:.4f}, "
        f"Recall={metrics['recall']:.4f}"
    )

print("\nSelected model:", best_model_name)
print("Saved model:", model_path)
print("Saved metrics:", results_path)

print("\nModel training completed successfully.")
