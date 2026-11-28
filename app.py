"""Streamlit serving application for the Employee Attrition MLOps Pipeline.

Features:
- Live model inference with class probability visualization.
- Production payload and prediction logging for data drift tracking.
- Interactive model metadata and lineage inspector.
- Real-time data drift monitoring dashboard.
"""
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

from src.monitor_drift import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    INFERENCE_LOG_PATH,
    NUMERIC_FEATURES,
    REFERENCE_DATA_PATH,
    analyze_drift,
    load_inference_logs,
    log_inference,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_attrition_hpt_pipeline.pkl"
RESULTS_CSV_PATH = BASE_DIR / "models" / "attrition_hpt_results.csv"

st.set_page_config(
    page_title="Employee Attrition MLOps Portal",
    page_icon="👨‍💼",
    layout="wide",
)


@st.cache_resource
def load_champion_model():
    if not MODEL_PATH.exists():
        # Cloud deployment fallback: train lightweight champion if raw dataset exists
        if REFERENCE_DATA_PATH.exists():
            from sklearn.compose import ColumnTransformer
            from sklearn.pipeline import Pipeline
            from sklearn.preprocessing import OneHotEncoder, StandardScaler
            from sklearn.tree import DecisionTreeClassifier

            raw_data = pd.read_csv(REFERENCE_DATA_PATH).drop_duplicates().dropna(subset=["Attrition"])
            X = raw_data[FEATURE_COLUMNS]
            y = raw_data["Attrition"]
            preprocessor = ColumnTransformer(
                transformers=[
                    ("num", StandardScaler(), NUMERIC_FEATURES),
                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
                ],
                remainder="drop",
            )
            fallback_pipeline = Pipeline([
                ("preprocessor", preprocessor),
                (
                    "model",
                    DecisionTreeClassifier(
                        criterion="gini",
                        max_depth=5,
                        min_samples_split=5,
                        min_samples_leaf=11,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ])
            fallback_pipeline.fit(X, y)
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(fallback_pipeline, MODEL_PATH)
            return fallback_pipeline
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_hpt_results():
    if RESULTS_CSV_PATH.exists():
        df = pd.read_csv(RESULTS_CSV_PATH, index_col=0)
        df.index.name = "Model"
        return df
    return None


# -----------------------------------------------------------------------------
# Sidebar: MLOps Model Lineage & System Info
# -----------------------------------------------------------------------------
model = load_champion_model()
results_df = load_hpt_results()

with st.sidebar:
    st.title("👨‍💼 MLOps Platform")
    st.caption("Automated Champion Model Serving")

    if results_df is not None and not results_df.empty:
        champ_name = results_df["best_cv_recall"].idxmax()
        champ_row = results_df.loc[champ_name]
        model_size_mb = (MODEL_PATH.stat().st_size / (1024 * 1024)) if MODEL_PATH.exists() else 0.0

        st.subheader("🏆 Active Champion")
        st.info(f"**Model:** {champ_name}")

        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("CV Recall (Left)", f"{float(champ_row['best_cv_recall']) * 100:.1f}%")
            st.metric("F1 (Left)", f"{float(champ_row['f1_left']) * 100:.1f}%")
        with col_b:
            st.metric("Test Acc", f"{float(champ_row['test_accuracy']) * 100:.1f}%")
            st.metric("Size", f"{model_size_mb:.3f} MB")

        with st.expander("Selection Rationale & Params"):
            st.write("Selected via highest 5-fold Stratified CV Recall on the `Left` attrition class.")
            st.code(str(champ_row.get("best_params", "")), language="python")
    else:
        st.warning("Model metadata not found. Run `dvc repro` to build.")

    st.divider()
    st.subheader("📡 Live Monitoring")
    log_df = load_inference_logs(INFERENCE_LOG_PATH)
    st.metric("Logged Inferences", len(log_df))

    st.caption("Powered by DVC, MLflow, Optuna & Streamlit")


# -----------------------------------------------------------------------------
# Main Application Tabs
# -----------------------------------------------------------------------------
tab_predict, tab_metrics, tab_monitoring = st.tabs([
    "👨‍💼 Live Inference",
    "📊 Model Lineage & Metrics",
    "🛡️ Data Drift & Monitoring",
])

# ------------------ TAB 1: PREDICTION ------------------
with tab_predict:
    st.header("Employee Attrition Prediction")
    st.write(
        "Enter employee details below to receive real-time attrition predictions "
        "from the production champion model:"
    )

    if model is None:
        st.error(
            f"Champion model not found at `{MODEL_PATH}`. "
            "Please run `dvc repro` to train and select the champion model."
        )
        st.stop()

    with st.form("employee_prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age", min_value=18, max_value=59, value=39)
            gender = st.selectbox("Gender", ["Female", "Male"])
            years_at_company = st.number_input("Years at Company", min_value=1, max_value=51, value=13)
            job_role = st.selectbox(
                "Job Role",
                ["Education", "Finance", "Healthcare", "Media", "Technology"],
            )
            monthly_income = st.number_input("Monthly Income", min_value=1316, max_value=16149, value=7354)
            work_life_balance = st.selectbox("Work-Life Balance", ["Excellent", "Fair", "Good", "Poor"])
            job_satisfaction = st.selectbox("Job Satisfaction", ["High", "Low", "Medium", "Very High"])
            performance_rating = st.selectbox("Performance Rating", ["Average", "Below Average", "High", "Low"])
            number_of_promotions = st.number_input("Number of Promotions", min_value=0, max_value=4, value=1)
            overtime = st.selectbox("Overtime", ["No", "Yes"])
            distance_from_home = st.number_input("Distance from Home", min_value=1, max_value=99, value=50)

        with col2:
            education_level = st.selectbox(
                "Education Level",
                [
                    "Associate Degree",
                    "Bachelor’s Degree",
                    "High School",
                    "Master’s Degree",
                    "PhD",
                ],
            )
            marital_status = st.selectbox("Marital Status", ["Divorced", "Married", "Single"])
            number_of_dependents = st.number_input("Number of Dependents", min_value=0, max_value=6, value=1)
            job_level = st.selectbox("Job Level", ["Entry", "Mid", "Senior"])
            company_size = st.selectbox("Company Size", ["Large", "Medium", "Small"])
            company_tenure = st.number_input("Company Tenure", min_value=2, max_value=128, value=56)
            remote_work = st.selectbox("Remote Work", ["No", "Yes"])
            leadership_opportunities = st.selectbox("Leadership Opportunities", ["No", "Yes"])
            innovation_opportunities = st.selectbox("Innovation Opportunities", ["No", "Yes"])
            company_reputation = st.selectbox("Company Reputation", ["Excellent", "Fair", "Good", "Poor"])
            employee_recognition = st.selectbox("Employee Recognition", ["High", "Low", "Medium", "Very High"])

        submitted = st.form_submit_button("Predict Attrition", type="primary")

    if submitted:
        input_data = pd.DataFrame([{
            "Age": age,
            "Gender": gender,
            "Years at Company": years_at_company,
            "Job Role": job_role,
            "Monthly Income": monthly_income,
            "Work-Life Balance": work_life_balance,
            "Job Satisfaction": job_satisfaction,
            "Performance Rating": performance_rating,
            "Number of Promotions": number_of_promotions,
            "Overtime": overtime,
            "Distance from Home": distance_from_home,
            "Education Level": education_level,
            "Marital Status": marital_status,
            "Number of Dependents": number_of_dependents,
            "Job Level": job_level,
            "Company Size": company_size,
            "Company Tenure": company_tenure,
            "Remote Work": remote_work,
            "Leadership Opportunities": leadership_opportunities,
            "Innovation Opportunities": innovation_opportunities,
            "Company Reputation": company_reputation,
            "Employee Recognition": employee_recognition,
        }])

        prediction = model.predict(input_data)[0]

        proba_dict = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(input_data)[0]
            classes = [str(c) for c in model.classes_]
            proba_dict = {classes[i]: float(proba[i]) for i in range(len(classes))}

        # Log inference to monitoring CSV
        log_inference(input_data, prediction, proba_dict)

        st.divider()
        if prediction == "Left":
            st.error("⚠️ Prediction: Employee is likely to **LEAVE** (`Left`).")
        else:
            st.success("✅ Prediction: Employee is likely to **STAY** (`Stayed`).")

        if proba_dict:
            st.write("##### Prediction Probabilities")
            proba_df = pd.DataFrame(
                list(proba_dict.items()), columns=["Attrition Class", "Probability"]
            ).set_index("Attrition Class")
            st.bar_chart(proba_df)

        st.caption(
            "This prediction is generated by a machine-learning model "
            "and should be used as an analytical aid, not as the sole "
            "basis for employment decisions."
        )


# ------------------ TAB 2: MODEL LINEAGE & METRICS ------------------
with tab_metrics:
    st.header("Model Lineage & Optuna HPT Benchmark")
    st.write(
        "All 7 candidate algorithms were tuned with Optuna (optimizing 5-fold Stratified CV Recall "
        "on the `Left` class) and logged to MLflow:"
    )

    if results_df is not None and not results_df.empty:
        display_cols = [
            "best_cv_recall",
            "train_accuracy",
            "test_accuracy",
            "precision_left",
            "recall_left",
            "f1_left",
            "optimization_time_sec",
        ]
        available_cols = [c for c in display_cols if c in results_df.columns]
        st.dataframe(results_df.sort_values("best_cv_recall", ascending=False))

        chart_cols = [c for c in ["best_cv_recall", "test_accuracy", "recall_left", "f1_left"] if c in available_cols]
        if chart_cols:
            st.subheader("Candidate Model Comparison")
            st.bar_chart(results_df[chart_cols])
    else:
        st.info("Run `dvc repro` to generate `models/attrition_hpt_results.csv`.")


# ------------------ TAB 3: DATA DRIFT MONITORING ------------------
with tab_monitoring:
    st.header("Production Data Drift & Quality Monitoring")
    st.write(
        "Monitoring production inputs against the reference Employee Attrition dataset using the "
        "**Kolmogorov-Smirnov (KS) two-sample test**."
    )

    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        run_check = st.button("Run Drift Check", type="primary")

    log_df = load_inference_logs(INFERENCE_LOG_PATH)
    if not log_df.empty:
        st.write(f"**Total production records logged:** `{len(log_df)}`")

        if run_check or len(log_df) >= 5:
            if REFERENCE_DATA_PATH.exists():
                ref_df = pd.read_csv(REFERENCE_DATA_PATH).drop_duplicates()
                report = analyze_drift(ref_df, log_df)

                status_color = "red" if report["dataset_drift_detected"] else "green"
                status_msg = "⚠️ DRIFT DETECTED" if report["dataset_drift_detected"] else "✅ HEALTHY DISTRIBUTION"

                st.markdown(f"#### Status: :{status_color}[{status_msg}]")
                st.write(
                    f"Drifted features: **{report['drifted_features']} / {report['total_features']}** "
                    f"({report['drift_share_pct']}%)"
                )

                drift_rows = []
                for feat, d in report["features"].items():
                    drift_rows.append({
                        "Feature": feat,
                        "Status": "DRIFT ⚠️" if d["drift_detected"] else "HEALTHY ✅",
                        "p-value": round(d["p_value"], 4),
                        "KS Statistic": round(d["ks_statistic"], 4),
                        "Reference Mean": round(d["reference_mean"], 2),
                        "Production Mean": round(d["current_mean"], 2),
                        "Mean Shift": round(d["mean_shift"], 2),
                    })
                st.dataframe(pd.DataFrame(drift_rows))
            else:
                st.warning(f"Reference dataset not found at `{REFERENCE_DATA_PATH}`.")

        with st.expander("View Recent Production Logs (Last 10 Requests)"):
            st.dataframe(log_df.tail(10))
    else:
        st.info(
            "No production inferences logged yet. Head over to the 'Live Inference' tab "
            "to submit predictions or run `python -m src.monitor_drift --generate-sample-data`."
        )
