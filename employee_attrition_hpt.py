# EMPLOYEE ATTRITION PREDICTION - MODULAR HPT PROJECT

import os
import time
import warnings
import joblib
import pandas as pd
import mlflow

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix

from src.data_ingestion import load_data, clean_data
from src.data_preprocessing import preprocess_data
from src.feature_engineering import make_preprocessor
from src.model_building import tune_models, build_best_model
from src.model_evaluation import evaluate_model
from src.config import load_params

warnings.filterwarnings("ignore")
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "Employee Attrition.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")

TARGET = "Attrition"
POSITIVE_CLASS = "Left"

# Load project parameters from params.yaml
params = load_params()

N_TRIALS = params["n_trials"]
TEST_SIZE = params["test_size"]
RANDOM_STATE = params["random_state"]
CV_SPLITS = params["cv_splits"]

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = load_data(DATA_PATH)

if df is None:
    raise ValueError("Dataset could not be loaded.")

# --------------------------------------------------
# 3. CLEAN DATA
# --------------------------------------------------

df = clean_data(df)

print("\nTarget distribution:")
print(df[TARGET].value_counts())

# --------------------------------------------------
# 4. PREPROCESS DATA
# --------------------------------------------------

X, y = preprocess_data(df)

if X.isnull().any().any():
    raise ValueError("Input features contain missing values.")

# --------------------------------------------------
# 5. TRAIN / TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

# Identify numerical and categorical features

numeric_features = X_train.select_dtypes(
    include="number"
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

print("\nNumerical features:", len(numeric_features))
print("Categorical features:", len(categorical_features))

# --------------------------------------------------
# 6. OPTUNA HYPERPARAMETER TUNING
# --------------------------------------------------

best_params, best_scores = tune_models(
    X_train,
    y_train,
    make_preprocessor,
    numeric_features,
    categorical_features,
    n_trials=N_TRIALS,
    cv_splits=CV_SPLITS
)

# --------------------------------------------------
# 7. BUILD AND EVALUATE BEST MODEL FOR EACH ALGORITHM
# --------------------------------------------------

results = {}
best_pipelines = {}

mlflow.set_experiment("EMPLOYEE_ATTRITION_HPT")

for model_name, params in best_params.items():

    print(f"\n========== {model_name} ==========")

    scaler_type = params["scaler_type"]

    best_model = build_best_model(model_name, params)

    pipeline = Pipeline([
        ("preprocessor", make_preprocessor(
            numeric_features,
            categorical_features,
            scaler_type
        )),
        ("model", best_model)
    ])

    start_time = time.time()

    metrics = evaluate_model(
        pipeline,
        X_train,
        X_test,
        y_train,
        y_test
    )

    evaluation_time = time.time() - start_time

    best_pipelines[model_name] = pipeline

    results[model_name] = {
        "best_cv_recall": best_scores[model_name],
        "train_accuracy": metrics["train_accuracy"],
        "test_accuracy": metrics["test_accuracy"],
        "precision_left": metrics["precision_left"],
        "recall_left": metrics["recall_left"],
        "f1_left": metrics["f1_left"],
        "optimization_time_sec": evaluation_time,
        "best_params": params
    }

    # MLflow logging

    with mlflow.start_run(run_name=f"{model_name}_best"):

        mlflow.log_param("model_name", model_name)
        mlflow.log_param("scaler_type", scaler_type)

        mlflow.log_params({
            key: str(value)
            for key, value in params.items()
        })

        mlflow.log_metric(
            "best_cv_recall_left",
            best_scores[model_name]
        )

        mlflow.log_metric(
            "train_accuracy",
            metrics["train_accuracy"]
        )

        mlflow.log_metric(
            "test_accuracy",
            metrics["test_accuracy"]
        )

        mlflow.log_metric(
            "precision_left",
            metrics["precision_left"]
        )

        mlflow.log_metric(
            "recall_left",
            metrics["recall_left"]
        )

        mlflow.log_metric(
            "f1_left",
            metrics["f1_left"]
        )

        mlflow.log_param(
            "model_logging",
            "Skipped - saved locally using joblib"
        )

# --------------------------------------------------
# 8. MODEL COMPARISON
# --------------------------------------------------

results_df = pd.DataFrame(results).T

print("\n========== HPT MODEL COMPARISON ==========")

print(
    results_df[
        [
            "best_cv_recall",
            "train_accuracy",
            "test_accuracy",
            "precision_left",
            "recall_left",
            "f1_left",
            "optimization_time_sec"
        ]
    ].sort_values("recall_left", ascending=False)
)

# Select the model with highest cross-validation recall

best_name = max(
    results,
    key=lambda name: results[name]["best_cv_recall"]
)

best_attrition_pipeline = best_pipelines[best_name]

print(f"\nBest model based on CV recall: {best_name}")

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        best_attrition_pipeline.predict(X_test),
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        best_attrition_pipeline.predict(X_test)
    )
)

# --------------------------------------------------
# 9. SAVE MODEL AND RESULTS
# --------------------------------------------------

os.makedirs(MODEL_DIR, exist_ok=True)

joblib.dump(
    best_attrition_pipeline,
    os.path.join(
        MODEL_DIR,
        "best_attrition_hpt_pipeline.pkl"
    )
)

results_df.to_csv(
    os.path.join(
        MODEL_DIR,
        "attrition_hpt_results.csv"
    ),
    index=True
)

print("\nSaved successfully:")
print("1. models/best_attrition_hpt_pipeline.pkl")
print("2. models/attrition_hpt_results.csv")

print("\nTo view MLflow runs:")
print("Run: mlflow ui")
print("Open: http://127.0.0.1:5000")