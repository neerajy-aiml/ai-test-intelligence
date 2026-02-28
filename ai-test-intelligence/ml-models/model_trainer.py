"""
model_trainer.py
----------------
Trains a Machine Learning model to predict test case failures.
Uses historical test execution data to identify patterns that lead to failures.

Author: Neeraj Yadav
"""

import pandas as pd
import numpy as np
import joblib
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ─────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────
DATA_PATH = "../data/test_results.csv"
MODEL_OUTPUT_DIR = "../mlops/saved_models"
MODEL_NAME = "test_failure_predictor"
MLFLOW_EXPERIMENT = "test-failure-prediction"

FEATURES = [
    "execution_time_sec",
    "failure_count_last_30_days",
    "code_changes_last_7_days",
    "env_stability_score",
    "flaky_score"
]
TARGET = "label"


# ─────────────────────────────────────────────
# Data Loading & Preprocessing
# ─────────────────────────────────────────────
def load_and_preprocess(path: str) -> tuple:
    """Load CSV data and prepare features."""
    print("📦 Loading data...")
    df = pd.read_csv(path)

    print(f"✅ Loaded {len(df)} records")
    print(f"📊 Class distribution:\n{df[TARGET].value_counts()}\n")

    X = df[FEATURES]
    y = df[TARGET]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler, df


# ─────────────────────────────────────────────
# Model Training
# ─────────────────────────────────────────────
def train_model(X_train, y_train) -> RandomForestClassifier:
    """Train a Random Forest classifier."""
    print("🏋️ Training Random Forest model...")

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=2,
        random_state=42,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)
    print("✅ Model training complete!\n")
    return model


# ─────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────
def evaluate_model(model, X_test, y_test) -> dict:
    """Evaluate model and return metrics."""
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0)
    }

    print("📈 Model Performance:")
    print(f"  Accuracy  : {metrics['accuracy']:.4f}")
    print(f"  Precision : {metrics['precision']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}")
    print(f"  F1 Score  : {metrics['f1']:.4f}")
    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["PASS", "FAIL"]))

    return metrics


# ─────────────────────────────────────────────
# Feature Importance Plot
# ─────────────────────────────────────────────
def plot_feature_importance(model, feature_names: list):
    """Plot and save feature importance chart."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    plt.figure(figsize=(10, 6))
    plt.title("Feature Importances — Test Failure Predictor", fontsize=14)
    sns.barplot(
        x=importances[indices],
        y=[feature_names[i] for i in indices],
        palette="viridis"
    )
    plt.xlabel("Importance Score")
    plt.tight_layout()

    os.makedirs("../reports", exist_ok=True)
    plt.savefig("../reports/feature_importance.png", dpi=150)
    print("📊 Feature importance chart saved to reports/")
    plt.close()


# ─────────────────────────────────────────────
# Save Model
# ─────────────────────────────────────────────
def save_model(model, scaler):
    """Save model and scaler to disk."""
    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
    joblib.dump(model, f"{MODEL_OUTPUT_DIR}/{MODEL_NAME}.pkl")
    joblib.dump(scaler, f"{MODEL_OUTPUT_DIR}/scaler.pkl")
    print(f"💾 Model saved to {MODEL_OUTPUT_DIR}/")


# ─────────────────────────────────────────────
# Main Pipeline
# ─────────────────────────────────────────────
def main():
    print("=" * 50)
    print("🤖 AI Test Intelligence — Model Trainer")
    print("=" * 50)

    # Load data
    X, y, scaler, df = load_and_preprocess(DATA_PATH)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # MLflow tracking
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    with mlflow.start_run(run_name="random_forest_v1"):

        # Train
        model = train_model(X_train, y_train)

        # Evaluate
        metrics = evaluate_model(model, X_test, y_test)

        # Log to MLflow
        mlflow.log_params({"n_estimators": 100, "max_depth": 10})
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, "model")

        print("📡 Metrics logged to MLflow\n")

    # Feature importance
    plot_feature_importance(model, FEATURES)

    # Save
    save_model(model, scaler)

    print("\n✅ Training pipeline complete!")
    print("➡️  Next: Run failure_predictor.py to make predictions")


if __name__ == "__main__":
    main()
