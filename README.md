# 📊 Employee Attrition Prediction – End-to-End MLOps Project

**Python · SQL/Data Processing · DVC · MLflow · Optuna · Docker · Streamlit · Pytest**

An end-to-end Machine Learning Operations (MLOps project that predicts employee attrition (whether an employee is likely to **Stay** or **Leave**). It demonstrates data preparation, feature engineering, model training and hyperparameter tuning, experiment tracking, versioned pipeline execution, containerized inference, a Streamlit web interface, and groundwork for data-drift monitoring.

## 🏛️ Project Workflow

```mermaid
flowchart TD
    A[Employee Attrition CSV] --> B[Data Ingestion & Cleaning]
    B --> C[Feature Engineering / Preprocessing]
    C --> D[Model Training & Optuna Tuning]
    D --> E[Evaluation]
    E --> F[Save Best Pipeline]
    F --> G[MLflow Experiment Tracking]
    F --> H[DVC Pipeline & Versioning]
    F --> I[Streamlit Prediction App]
    I --> J[Docker Container]
    I --> K[Streamlit Community Cloud]
    L[Monitoring Data] --> M[Data Drift Checks]
```

## 📁 Repository Directory Structure

```text
Employee_Attrition_Docker/
├── data/
│   ├── Employee Attrition.csv       # Employee dataset
│   └── monitoring/                  # Monitoring data / drift inputs
├── models/
│   ├── attrition_hpt_results.csv   # Hyperparameter search results
│   └── best_attrition_hpt_pipeline.pkl # Saved best pipeline
├── reports/
│   └── results/                     # Results and report outputs
├── src/
│   ├── data_ingestion.py            # Loading and cleaning data
│   ├── data_preprocessing.py         # Preprocessing steps
│   ├── feature_engineering.py        # Feature processing pipeline
│   ├── model_building.py             # Model training / tuning
│   ├── model_evaluation.py            # Evaluation metrics
│   └── monitor_drift.py               # Drift monitoring utilities
├── tests/
│   ├── test_data.py                 # Data tests
│   ├── test_model.py                 # Model tests
│   └── test_monitoring.py             # Monitoring tests
├── app.py                            # Streamlit prediction app
├── employee_attrition_hpt.py          # Training and hyperparameter tuning entrypoint
├── Dockerfile                         # Docker deployment definition
├── dvc.yaml                           # DVC pipeline definition
├── dvc.lock                           # Pipeline lock file
├── params.yaml                         # Pipeline parameters
├── requirements.txt                     # Dependencies
└── .gitignore
```

> The repository structure may evolve as monitoring and deployment work is completed.

## ⚙️ Core Project Components

### 1. Data Ingestion and Preparation
- Load the employee attrition CSV dataset.
- Clean and prepare the data for modeling.
- Separate the target (`Attrition`) from model input features.
- Prepare training and test data for model development and evaluation.

### 2. Feature Engineering and Preprocessing
- Handle numerical and categorical features in the modeling pipeline.
- Scale numerical features (StandardScaler / MinMaxScaler as configured).
- Encode categorical features using OneHotEncoder.
- Keep preprocessing together with the trained estimator in the saved pipeline for inference.

### 3. Model Training and Hyperparameter Tuning
- Train classification models for employee attrition prediction.
- Use Optuna to search model hyperparameters.
- Use cross-validation during tuning.
- Save the selected best pipeline for later inference.

### 4. Model Evaluation
Evaluate the model on held-out data using classification metrics such as accuracy, precision, recall, and F1-score. The project focuses on identifying the `Left` class as the attrition outcome.

### 5. MLflow Experiment Tracking
MLflow is used in the training workflow to track experiments, parameters, and evaluation results.

### 6. DVC Pipeline and Reproducibility
The training workflow is managed with DVC. Pipeline configuration and experiment parameters are stored in `dvc.yaml` and `params.yaml`.

Reproduce the pipeline with:

```bash
dvc repro
```

### 7. Streamlit Prediction Interface
The Streamlit app (`app.py`) loads the saved model pipeline and lets users enter employee attributes to receive an attrition prediction:
- **Stayed** – predicted employee retention
- **Left** – predicted employee attrition
- Prediction probability scores, when available from the model

Run locally:

```bash
streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal (usually `http://localhost:8501` or `http://localhost:8503`, depending on your configuration).

### 8. Docker Deployment
The app is containerized using Docker, so it can run in a consistent environment.

Build the image:

```bash
docker build -t employee-attrition-app .
```

Run the container (example port mapping):

```bash
docker run -d -p 8503:8501 --name employee-attrition-container-new employee-attrition-app
```

Open:

```text
http://localhost:8503
```

Check running containers:

```bash
docker ps
```

### 9. Streamlit Community Cloud
The app can be hosted on Streamlit Community Cloud from the GitHub repository.

Deployment outline:
1. Push the app, requirements, and saved model to GitHub.
2. Sign in to Streamlit Community Cloud with GitHub.
3. Create an app and select the repository.
4. Select branch `main` and entrypoint `app.py`.
5. Deploy and review the app build logs if an error occurs.

The saved model is required at `models/best_attrition_hpt_pipeline.pkl` for inference. Keep the serving dependency versions compatible with the version used to serialize the model (currently pinned to `scikit-learn==1.6.1`).

## 🛡️ Data Drift Monitoring

The project includes a drift-monitoring module (`src/monitor_drift.py`) and a `data/monitoring/` location for monitoring-related data. The monitoring workflow is being developed to compare a reference dataset with newer data and help identify distribution changes in input features.

Typical drift-monitoring workflow:
1. Establish reference (training) data.
2. Collect or prepare current data for comparison.
3. Compare feature distributions.
4. Review drift results and determine whether investigation or model retraining is warranted.

> Drift monitoring is a work-in-progress component. This README does not claim automated alerts, scheduled retraining, or a production drift dashboard unless those features are implemented and verified.

## 🧪 Testing
The repository contains tests under `tests/`. Run them with:

```bash
pytest tests/ -v
```

## 📦 Installation and Local Setup

Clone the repository:

```bash
git clone https://github.com/shirisha-2911/Employee_Attrition_Prediction_DVC.git
cd Employee_Attrition_Prediction_DVC
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app.py
```

## 🧰 Tech Stack

- **Python** – programming language
- **Pandas / NumPy / SciPy** – data manipulation and numeric operations
- **Scikit-learn** – preprocessing, ML models, and evaluation
- **Optuna** – hyperparameter optimization
- **MLflow** – experiment tracking
- **DVC** – data/pipeline versioning and reproducibility
- **Streamlit** – interactive prediction interface
- **Docker** – containerization
- **Pytest** – automated testing
- **Git / GitHub** – source control and repository hosting

## 🎯 Project Goals

- Build a reproducible machine learning workflow.
- Tune classification models to predict employee attrition.
- Track experiments and results.
- Version the training pipeline using DVC.
- Serve predictions through an interactive Streamlit app.
- Run the app in Docker and deploy it to a cloud app platform.
- Develop data drift checks for monitoring changes in incoming data.

## 📌 Project Status

| Component | Status |
|---|---|
| Data preparation and preprocessing | Completed |
| Model training and tuning | Completed |
| Model evaluation and artifact saving | Completed |
| MLflow tracking | Implemented in training workflow |
| DVC pipeline | Completed |
| Streamlit prediction app | Implemented |
| Docker build and local container run | Completed |
| Streamlit Community Cloud deployment | Deployment setup / troubleshooting in progress |
| Data drift monitoring | In progress |

## 👩‍💻 Author

**Employee Attrition Prediction – MLOps Project**
