"""
failure_predictor.py
---------------------
Loads the trained ML model and predicts test failure probability
for incoming test cases.

Author: Neeraj Yadav
"""

import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path

MODEL_PATH = "../mlops/saved_models/test_failure_predictor.pkl"
SCALER_PATH = "../mlops/saved_models/scaler.pkl"

FEATURES = [
    "execution_time_sec",
    "failure_count_last_30_days",
    "code_changes_last_7_days",
    "env_stability_score",
    "flaky_score"
]

RISK_THRESHOLDS = {
    "LOW": 0.3,
    "MEDIUM": 0.6,
    "HIGH": 1.0
}


def load_model():
    """Load trained model and scaler from disk."""
    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(
            "Model not found! Please run model_trainer.py first."
        )
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    print("✅ Model loaded successfully\n")
    return model, scaler


def get_risk_level(probability: float) -> str:
    """Map failure probability to human-readable risk level."""
    if probability < RISK_THRESHOLDS["LOW"]:
        return "🟢 LOW"
    elif probability < RISK_THRESHOLDS["MEDIUM"]:
        return "🟡 MEDIUM"
    else:
        return "🔴 HIGH"


def predict(test_data: list[dict], model, scaler) -> list[dict]:
    """
    Predict failure probability for a list of test cases.

    Args:
        test_data: List of dicts with feature values
        model: Trained classifier
        scaler: Fitted StandardScaler

    Returns:
        List of prediction results with risk levels
    """
    df = pd.DataFrame(test_data)[FEATURES]
    X_scaled = scaler.transform(df)

    probabilities = model.predict_proba(X_scaled)[:, 1]  # Prob of FAIL
    predictions = model.predict(X_scaled)

    results = []
    for i, test in enumerate(test_data):
        prob = probabilities[i]
        result = {
            "test_id": test.get("test_id", f"T{i+1:03d}"),
            "test_name": test.get("test_name", "Unknown"),
            "failure_probability": round(float(prob), 4),
            "risk_level": get_risk_level(prob),
            "predicted_outcome": "FAIL" if predictions[i] == 1 else "PASS",
            "recommendation": get_recommendation(prob)
        }
        results.append(result)

    return results


def get_recommendation(probability: float) -> str:
    """Provide actionable recommendation based on risk."""
    if probability < 0.3:
        return "✅ Safe to run — low failure risk"
    elif probability < 0.6:
        return "⚠️ Monitor closely — consider running in isolation"
    else:
        return "🚨 High risk — investigate before running; check recent code changes"


def print_results(results: list[dict]):
    """Print prediction results in a formatted table."""
    print("=" * 70)
    print("🔮 TEST FAILURE PREDICTION REPORT")
    print("=" * 70)

    for r in results:
        print(f"\n📝 Test: {r['test_name']} ({r['test_id']})")
        print(f"   Failure Probability : {r['failure_probability'] * 100:.1f}%")
        print(f"   Risk Level          : {r['risk_level']}")
        print(f"   Predicted Outcome   : {r['predicted_outcome']}")
        print(f"   Recommendation      : {r['recommendation']}")

    # Summary
    high_risk = [r for r in results if "HIGH" in r["risk_level"]]
    print(f"\n📊 Summary: {len(high_risk)} high-risk tests out of {len(results)} total")
    print("=" * 70)


def save_results(results: list[dict], output_path: str = "../reports/predictions.json"):
    """Save prediction results to JSON."""
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n💾 Results saved to {output_path}")


# ─────────────────────────────────────────────
# Sample Usage
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("🤖 AI Test Intelligence — Failure Predictor")
    print("-" * 50)

    # Sample test cases to predict
    sample_tests = [
        {
            "test_id": "T021",
            "test_name": "Payment_Gateway_Integration",
            "execution_time_sec": 9.2,
            "failure_count_last_30_days": 8,
            "code_changes_last_7_days": 5,
            "env_stability_score": 0.68,
            "flaky_score": 0.82
        },
        {
            "test_id": "T022",
            "test_name": "User_Login_Happy_Path",
            "execution_time_sec": 1.5,
            "failure_count_last_30_days": 0,
            "code_changes_last_7_days": 0,
            "env_stability_score": 0.98,
            "flaky_score": 0.05
        },
        {
            "test_id": "T023",
            "test_name": "Inventory_Update_API",
            "execution_time_sec": 4.1,
            "failure_count_last_30_days": 3,
            "code_changes_last_7_days": 2,
            "env_stability_score": 0.85,
            "flaky_score": 0.35
        }
    ]

    model, scaler = load_model()
    results = predict(sample_tests, model, scaler)
    print_results(results)
    save_results(results)
