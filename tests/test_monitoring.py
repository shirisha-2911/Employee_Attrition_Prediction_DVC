from pathlib import Path
import numpy as np
import pandas as pd

from src.monitor_drift import (
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    analyze_drift,
    generate_alert_markdown,
    log_inference,
    send_drift_alert,
)


def _sample_employee_df():
    return pd.DataFrame(
        [
            {
                "Age": 39,
                "Years at Company": 13,
                "Monthly Income": 7354,
                "Number of Promotions": 1,
                "Distance from Home": 50,
                "Number of Dependents": 1,
                "Company Tenure": 56,
                "Gender": "Male",
                "Job Role": "Technology",
                "Work-Life Balance": "Good",
                "Job Satisfaction": "High",
                "Performance Rating": "Average",
                "Overtime": "No",
                "Education Level": "Bachelor’s Degree",
                "Marital Status": "Married",
                "Job Level": "Mid",
                "Company Size": "Medium",
                "Remote Work": "No",
                "Leadership Opportunities": "No",
                "Innovation Opportunities": "No",
                "Company Reputation": "Good",
                "Employee Recognition": "Medium",
            }
        ],
        columns=FEATURE_COLUMNS,
    )


def test_log_inference_writes_record(tmp_path):
    """Verify that logging inference appends a valid structured record."""
    test_log = tmp_path / "test_logs.csv"
    input_sample = _sample_employee_df()

    log_inference(
        input_sample,
        "Left",
        {"Left": 0.72, "Stayed": 0.28},
        log_path=test_log,
    )

    assert test_log.exists()
    logged_df = pd.read_csv(test_log)
    assert len(logged_df) == 1
    assert logged_df.iloc[0]["predicted_class"] == "Left"
    assert "timestamp" in logged_df.columns
    assert logged_df.iloc[0]["prob_Left"] == 0.72
    assert logged_df.iloc[0]["prob_Stayed"] == 0.28


def test_analyze_drift_no_drift_when_identical():
    """Verify that identical distributions report no drift."""
    rng = np.random.RandomState(42)
    data = {col: rng.normal(50.0, 5.0, 100) for col in NUMERIC_FEATURES}
    ref_df = pd.DataFrame(data)
    curr_df = pd.DataFrame(data)

    report = analyze_drift(ref_df, curr_df)
    assert report["dataset_drift_detected"] is False
    assert report["drifted_features"] == 0
    assert report["drift_share_pct"] == 0.0


def test_analyze_drift_detects_distribution_shift():
    """Verify that significant shifts are detected by the KS test."""
    rng = np.random.RandomState(42)
    ref_data = {col: rng.normal(20.0, 2.0, 150) for col in NUMERIC_FEATURES}
    # Current data shifted significantly
    curr_data = {col: rng.normal(80.0, 2.0, 150) for col in NUMERIC_FEATURES}

    ref_df = pd.DataFrame(ref_data)
    curr_df = pd.DataFrame(curr_data)

    report = analyze_drift(ref_df, curr_df)
    assert report["dataset_drift_detected"] is True
    assert report["drifted_features"] == len(NUMERIC_FEATURES)


def test_generate_alert_markdown_creates_valid_report(tmp_path):
    """Verify that alert markdown is written with all tables and headers."""
    alert_path = tmp_path / "test_alert.md"
    rng = np.random.RandomState(42)
    ref_df = pd.DataFrame({col: rng.normal(20.0, 2.0, 100) for col in NUMERIC_FEATURES})
    curr_df = pd.DataFrame({col: rng.normal(80.0, 2.0, 100) for col in NUMERIC_FEATURES})

    report = analyze_drift(ref_df, curr_df)
    md_text = generate_alert_markdown(report, output_path=alert_path)

    assert alert_path.exists()
    assert "DATA DRIFT DETECTED" in md_text
    assert "Continuous Training Required" in md_text
    assert "Kolmogorov-Smirnov" in md_text


def test_send_drift_alert_graceful_without_webhook():
    """Verify send_drift_alert handles missing webhook without crashing."""
    report = {
        "dataset_drift_detected": True,
        "drifted_features": 7,
        "total_features": 7,
        "drift_share_pct": 100.0,
    }
    result = send_drift_alert(report, webhook_url=None)
    assert result is False
