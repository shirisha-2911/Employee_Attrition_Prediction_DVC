from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

MODEL_PATH = Path("models/best_attrition_hpt_pipeline.pkl")
FEATURES = [
    "Age",
    "Gender",
    "Years at Company",
    "Job Role",
    "Monthly Income",
    "Work-Life Balance",
    "Job Satisfaction",
    "Performance Rating",
    "Number of Promotions",
    "Overtime",
    "Distance from Home",
    "Education Level",
    "Marital Status",
    "Number of Dependents",
    "Job Level",
    "Company Size",
    "Company Tenure",
    "Remote Work",
    "Leadership Opportunities",
    "Innovation Opportunities",
    "Company Reputation",
    "Employee Recognition",
]
VALID_CLASSES = {"Left", "Stayed"}


def _make_sample_row(**overrides):
    row = {
        "Age": 39,
        "Gender": "Male",
        "Years at Company": 13,
        "Job Role": "Technology",
        "Monthly Income": 7354,
        "Work-Life Balance": "Good",
        "Job Satisfaction": "High",
        "Performance Rating": "Average",
        "Number of Promotions": 1,
        "Overtime": "No",
        "Distance from Home": 50,
        "Education Level": "Bachelor’s Degree",
        "Marital Status": "Married",
        "Number of Dependents": 1,
        "Job Level": "Mid",
        "Company Size": "Medium",
        "Company Tenure": 56,
        "Remote Work": "No",
        "Leadership Opportunities": "No",
        "Innovation Opportunities": "No",
        "Company Reputation": "Good",
        "Employee Recognition": "Medium",
    }
    row.update(overrides)
    return row


@pytest.fixture(scope="module")
def model():
    assert MODEL_PATH.exists(), f"Champion model not found at {MODEL_PATH}"
    return joblib.load(MODEL_PATH)


def test_model_pipeline_structure(model):
    """Ensure the champion is a Pipeline with preprocessor and model stages."""
    assert hasattr(model, "steps"), "Model should be a scikit-learn Pipeline"
    step_names = [name for name, _ in model.steps]
    assert "preprocessor" in step_names, "Pipeline missing 'preprocessor' stage"
    assert "model" in step_names, "Pipeline missing 'model' stage"


def test_single_row_inference(model):
    """Test inference on a typical employee profile."""
    sample = pd.DataFrame([_make_sample_row()], columns=FEATURES)
    pred = model.predict(sample)
    assert len(pred) == 1
    assert pred[0] in VALID_CLASSES


def test_batch_inference_and_probabilities(model):
    """Test batch inference and verify probability distributions sum to ~1.0."""
    batch = pd.DataFrame(
        [
            _make_sample_row(
                Age=25,
                **{"Years at Company": 1, "Overtime": "Yes", "Job Satisfaction": "Low"},
            ),
            _make_sample_row(
                Age=40,
                **{"Years at Company": 15, "Monthly Income": 9500, "Work-Life Balance": "Excellent"},
            ),
            _make_sample_row(
                Age=52,
                **{"Years at Company": 25, "Job Level": "Senior", "Remote Work": "Yes"},
            ),
        ],
        columns=FEATURES,
    )

    preds = model.predict(batch)
    assert len(preds) == 3
    for p in preds:
        assert p in VALID_CLASSES

    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(batch)
        assert probas.shape == (3, 2)
        for row in probas:
            assert np.isclose(np.sum(row), 1.0, atol=1e-5)


def test_prediction_determinism(model):
    """Ensure identical inputs yield identical outputs (deterministic)."""
    sample = pd.DataFrame([_make_sample_row()], columns=FEATURES)
    pred_1 = model.predict(sample)[0]
    pred_2 = model.predict(sample)[0]
    assert pred_1 == pred_2
