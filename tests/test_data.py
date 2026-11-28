from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import load_params
from src.data_ingestion import clean_data, load_data
from src.data_preprocessing import preprocess_data

RAW_DATA_PATH = Path("data/Employee Attrition.csv")

NUMERIC_FEATURES = [
    "Age",
    "Years at Company",
    "Monthly Income",
    "Number of Promotions",
    "Distance from Home",
    "Number of Dependents",
    "Company Tenure",
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Job Role",
    "Work-Life Balance",
    "Job Satisfaction",
    "Performance Rating",
    "Overtime",
    "Education Level",
    "Marital Status",
    "Job Level",
    "Company Size",
    "Remote Work",
    "Leadership Opportunities",
    "Innovation Opportunities",
    "Company Reputation",
    "Employee Recognition",
]

EXPECTED_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
EXPECTED_TARGET = "Attrition"
VALID_CLASSES = {"Left", "Stayed"}


def test_raw_dataset_exists_and_valid():
    """Verify raw Employee Attrition dataset exists, has expected columns and no nulls."""
    assert RAW_DATA_PATH.exists(), f"Raw dataset not found at {RAW_DATA_PATH}"
    df = pd.read_csv(RAW_DATA_PATH)

    assert len(df) == 59598, f"Expected 59598 rows in raw dataset, got {len(df)}"
    for col in EXPECTED_FEATURES + [EXPECTED_TARGET]:
        assert col in df.columns, f"Missing column {col} in raw data"

    assert df[EXPECTED_FEATURES].isnull().sum().sum() == 0, "Null values found in features"
    assert df[EXPECTED_TARGET].isnull().sum() == 0, "Null values found in target"
    assert set(df[EXPECTED_TARGET].unique()) == VALID_CLASSES


def test_preprocessed_splits_consistent():
    """Verify cleaning, preprocessing, and stratified train/test split consistency."""
    params = load_params()
    df = load_data(RAW_DATA_PATH)
    assert df is not None

    cleaned_df = clean_data(df)
    X, y = preprocess_data(cleaned_df)

    assert "Employee ID" not in X.columns
    assert EXPECTED_TARGET not in X.columns
    assert len(X.columns) == len(EXPECTED_FEATURES)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=params["test_size"],
        random_state=params["random_state"],
        stratify=y,
    )

    total_rows = len(X_train) + len(X_test)
    assert total_rows == len(cleaned_df), (
        f"Expected {len(cleaned_df)} deduplicated rows across splits, got {total_rows}"
    )

    for col in EXPECTED_FEATURES:
        assert col in X_train.columns
        assert col in X_test.columns

    # Verify both splits contain both target classes (stratified)
    assert set(y_train.unique()) == VALID_CLASSES
    assert set(y_test.unique()) == VALID_CLASSES
