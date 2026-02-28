"""
train_pipeline.py
------------------
MLOps pipeline for automated model training, evaluation,
versioning, and deployment using Azure ML + MLflow.

Author: Neeraj Yadav
"""

import os
import sys
import logging
import mlflow
import mlflow.sklearn
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

load_dotenv("../azure-ai/.env")

# Add parent path
sys.path.append(str(Path(__file__).parent.parent))

from ml_models.model_trainer import (
    load_and_preprocess,
    train_model,
    evaluate_model,
    save_model,
    plot_feature_importance,
    DATA_PATH,
    MODEL_OUTPUT_DIR,
    FEATURES
)
from sklearn.model_selection import train_test_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
log = logging.getLogger(__name__)

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
MODEL_VERSION_FILE = "../mlops/model_version.txt"


def get_model_version() -> str:
    """Generate a timestamped model version string."""
    return f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def should_retrain(new_metrics: dict, threshold: float = 0.80) -> bool:
    """
    Determine if the new model meets quality threshold.
    Returns True if model is good enough to deploy.
    """
    return new_metrics.get("f1", 0) >= threshold


def run_pipeline():
    """Full MLOps training pipeline."""
    log.info("=" * 55)
    log.info("🚀 AI Test Intelligence — MLOps Training Pipeline")
    log.info("=" * 55)

    version = get_model_version()
    log.info(f"📦 Model Version: {version}")

    # Set up MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("ai-test-intelligence-mlops")

    with mlflow.start_run(run_name=f"pipeline_{version}") as run:
        # Step 1: Load Data
        log.info("Step 1/5: Loading & preprocessing data...")
        X, y, scaler, df = load_and_preprocess(DATA_PATH)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        mlflow.log_param("train_size", len(X_train))
        mlflow.log_param("test_size", len(X_test))
        mlflow.log_param("model_version", version)

        # Step 2: Train
        log.info("Step 2/5: Training model...")
        model = train_model(X_train, y_train)

        # Step 3: Evaluate
        log.info("Step 3/5: Evaluating model...")
        metrics = evaluate_model(model, X_test, y_test)
        mlflow.log_metrics(metrics)

        # Step 4: Quality Gate
        log.info("Step 4/5: Checking quality gate (F1 >= 0.80)...")
        if should_retrain(metrics):
            log.info("✅ Quality gate PASSED — Model meets threshold")

            # Step 5: Save & Register
            log.info("Step 5/5: Saving model...")
            save_model(model, scaler)
            mlflow.sklearn.log_model(
                model,
                artifact_path="model",
                registered_model_name="test-failure-predictor"
            )

            # Save version info
            Path(MODEL_VERSION_FILE).parent.mkdir(exist_ok=True)
            with open(MODEL_VERSION_FILE, "w") as f:
                f.write(f"{version}\n{run.info.run_id}\n{metrics['f1']:.4f}")

            log.info(f"💾 Model {version} saved and registered in MLflow")
            plot_feature_importance(model, FEATURES)

        else:
            log.warning(
                f"❌ Quality gate FAILED — F1={metrics['f1']:.4f} < 0.80 | Model not deployed"
            )

    log.info("\n✅ MLOps Pipeline Complete!")
    log.info(f"   Run ID     : {run.info.run_id}")
    log.info(f"   MLflow UI  : mlflow ui --port 5000")
    log.info(f"   Dashboard  : streamlit run reports/dashboard.py")


if __name__ == "__main__":
    run_pipeline()
