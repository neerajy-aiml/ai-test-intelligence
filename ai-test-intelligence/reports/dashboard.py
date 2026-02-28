"""
dashboard.py
-------------
Streamlit dashboard for AI Test Intelligence Platform.
Visualizes test failure predictions, risk levels, and ML model metrics.

Author: Neeraj Yadav

Run: streamlit run reports/dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Test Intelligence Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .risk-high { color: #ff4444; font-weight: bold; }
    .risk-medium { color: #ffaa00; font-weight: bold; }
    .risk-low { color: #00aa44; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Load Data
# ─────────────────────────────────────────────
@st.cache_data
def load_test_data():
    """Load test results data."""
    data_path = Path("../data/test_results.csv")
    if data_path.exists():
        return pd.read_csv(data_path)
    # Sample data fallback
    return pd.DataFrame({
        "test_id": [f"T{i:03d}" for i in range(1, 11)],
        "test_name": [f"Test_{i}" for i in range(1, 11)],
        "module": ["Auth", "Shopping", "API"] * 3 + ["Auth"],
        "execution_time_sec": np.random.uniform(1, 10, 10),
        "failure_count_last_30_days": np.random.randint(0, 10, 10),
        "flaky_score": np.random.uniform(0, 1, 10),
        "label": np.random.randint(0, 2, 10)
    })


@st.cache_data
def load_predictions():
    """Load ML predictions."""
    pred_path = Path("../reports/predictions.json")
    if pred_path.exists():
        with open(pred_path) as f:
            return json.load(f)
    return []


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=80)
st.sidebar.title("🤖 AI Test Intelligence")
st.sidebar.markdown("---")
selected_module = st.sidebar.selectbox(
    "Filter by Module",
    ["All", "Auth", "Shopping", "API", "UI", "Orders", "Performance"]
)
risk_filter = st.sidebar.multiselect(
    "Filter by Risk Level",
    ["HIGH", "MEDIUM", "LOW"],
    default=["HIGH", "MEDIUM", "LOW"]
)
st.sidebar.markdown("---")
st.sidebar.info("Built by **Neeraj Yadav**\nQA Automation Engineer | CSU MS CS")


# ─────────────────────────────────────────────
# Main Dashboard
# ─────────────────────────────────────────────
st.title("🤖 AI Test Intelligence Dashboard")
st.markdown("*Powered by Machine Learning + Azure OpenAI*")
st.markdown("---")

df = load_test_data()
predictions = load_predictions()

# ─── KPI Metrics ───
col1, col2, col3, col4 = st.columns(4)

total_tests = len(df)
failing_tests = df["label"].sum()
pass_rate = ((total_tests - failing_tests) / total_tests * 100)
avg_flakiness = df["flaky_score"].mean() * 100

col1.metric("📋 Total Tests", total_tests)
col2.metric("✅ Pass Rate", f"{pass_rate:.1f}%")
col3.metric("🔴 Failing Tests", int(failing_tests))
col4.metric("⚡ Avg Flakiness", f"{avg_flakiness:.1f}%")

st.markdown("---")

# ─── Charts ───
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("📊 Failure Distribution by Module")
    module_failures = df.groupby("module")["label"].sum().reset_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(data=module_failures, x="module", y="label", palette="Reds_r", ax=ax)
    ax.set_xlabel("Module")
    ax.set_ylabel("Failure Count")
    ax.set_title("Failures by Module")
    st.pyplot(fig)
    plt.close()

with col_right:
    st.subheader("⚡ Flakiness Score Distribution")
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.hist(df["flaky_score"], bins=10, color="#667eea", alpha=0.8, edgecolor="white")
    ax2.set_xlabel("Flakiness Score")
    ax2.set_ylabel("Number of Tests")
    ax2.set_title("Test Flakiness Distribution")
    st.pyplot(fig2)
    plt.close()

st.markdown("---")

# ─── Predictions Table ───
st.subheader("🔮 ML Failure Predictions")

if predictions:
    pred_df = pd.DataFrame(predictions)
    pred_df["failure_probability"] = pred_df["failure_probability"].apply(
        lambda x: f"{x * 100:.1f}%"
    )
    st.dataframe(pred_df, use_container_width=True)
else:
    st.info("No predictions available yet. Run `failure_predictor.py` to generate predictions.")

st.markdown("---")

# ─── Raw Data ───
with st.expander("📄 View Raw Test Data"):
    st.dataframe(df, use_container_width=True)

st.caption("AI Test Intelligence Platform v1.0 | Neeraj Yadav | CSU MS CS 2025")
