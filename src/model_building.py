
import optuna
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import make_scorer, recall_score

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


POSITIVE_CLASS = "Left"


def tune_models(
    X_train,
    y_train,
    make_preprocessor,
    numeric_features,
    categorical_features,
    n_trials=5,
    cv_splits=5
):

    cv = StratifiedKFold(
        n_splits=cv_splits,
        shuffle=True,
        random_state=42
    )

    recall_scorer = make_scorer(
        recall_score,
        pos_label=POSITIVE_CLASS
    )

    def evaluate(model, scaler_type):
        pipeline = Pipeline([
            ("preprocessor", make_preprocessor(
                numeric_features,
                categorical_features,
                scaler_type
            )),
            ("model", model)
        ])

        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            scoring=recall_scorer,
            cv=cv,
            n_jobs=-1
        )

        return scores.mean()

    def objective_knn(trial):
        scaler = trial.suggest_categorical(
            "scaler_type", ["standard", "minmax"]
        )

        model = KNeighborsClassifier(
            n_neighbors=trial.suggest_int("n_neighbors", 3, 21, step=2),
            weights=trial.suggest_categorical(
                "weights", ["uniform", "distance"]
            ),
            p=trial.suggest_int("p", 1, 2)
        )

        return evaluate(model, scaler)

    def objective_logistic(trial):
        scaler = trial.suggest_categorical(
            "scaler_type", ["standard", "minmax"]
        )

        model = LogisticRegression(
            C=trial.suggest_float("C", 1e-3, 100, log=True),
            solver=trial.suggest_categorical(
                "solver", ["liblinear", "lbfgs"]
            ),
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        )

        return evaluate(model, scaler)

    def objective_dt(trial):
        scaler = trial.suggest_categorical(
            "scaler_type", ["standard", "minmax"]
        )

        model = DecisionTreeClassifier(
            criterion=trial.suggest_categorical(
                "criterion", ["gini", "entropy", "log_loss"]
            ),
            max_depth=trial.suggest_int("max_depth", 2, 30),
            min_samples_split=trial.suggest_int(
                "min_samples_split", 2, 20
            ),
            min_samples_leaf=trial.suggest_int(
                "min_samples_leaf", 1, 20
            ),
            class_weight="balanced",
            random_state=42
        )

        return evaluate(model, scaler)

    def objective_svm(trial):
        scaler = trial.suggest_categorical(
            "scaler_type", ["standard", "minmax"]
        )

        kernel = trial.suggest_categorical(
            "kernel", ["linear", "rbf", "poly"]
        )

        params = {
            "C": trial.suggest_float("C", 1e-3, 100, log=True),
            "kernel": kernel,
            "class_weight": "balanced"
        }

        if kernel in ["rbf", "poly"]:
            params["gamma"] = trial.suggest_float(
                "gamma", 1e-4, 1e-1, log=True
            )

        if kernel == "poly":
            params["degree"] = trial.suggest_int("degree", 2, 5)

        return evaluate(SVC(**params), scaler)

    def objective_gnb(trial):
        scaler = trial.suggest_categorical(
            "scaler_type", ["standard", "minmax"]
        )

        model = GaussianNB(
            var_smoothing=trial.suggest_float(
                "var_smoothing", 1e-11, 1e-7, log=True
            )
        )

        return evaluate(model, scaler)

    def objective_rf(trial):
        scaler = trial.suggest_categorical(
            "scaler_type", ["standard", "minmax"]
        )

        model = RandomForestClassifier(
            n_estimators=trial.suggest_int(
                "n_estimators", 100, 500, step=50
            ),
            criterion=trial.suggest_categorical(
                "criterion", ["gini", "entropy", "log_loss"]
            ),
            max_depth=trial.suggest_categorical(
                "max_depth", [5, 10, 20, None]
            ),
            min_samples_split=trial.suggest_int(
                "min_samples_split", 2, 20
            ),
            min_samples_leaf=trial.suggest_int(
                "min_samples_leaf", 1, 10
            ),
            max_features=trial.suggest_categorical(
                "max_features", ["sqrt", "log2", None]
            ),
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )

        return evaluate(model, scaler)

    def objective_gb(trial):
        scaler = trial.suggest_categorical(
            "scaler_type", ["standard", "minmax"]
        )

        model = GradientBoostingClassifier(
            n_estimators=trial.suggest_int(
                "n_estimators", 100, 400, step=50
            ),
            learning_rate=trial.suggest_float(
                "learning_rate", 0.01, 0.3, log=True
            ),
            max_depth=trial.suggest_int("max_depth", 2, 8),
            min_samples_split=trial.suggest_int(
                "min_samples_split", 2, 20
            ),
            min_samples_leaf=trial.suggest_int(
                "min_samples_leaf", 1, 10
            ),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            random_state=42
        )

        return evaluate(model, scaler)

    objectives = {
        "KNN": objective_knn,
        "LogisticRegression": objective_logistic,
        "DecisionTree": objective_dt,
        "SVM": objective_svm,
        "GaussianNB": objective_gnb,
        "RandomForest": objective_rf,
        "GradientBoosting": objective_gb
    }

    best_params = {}
    best_scores = {}

    for name, objective in objectives.items():

        print(f"\n----- Optimizing {name} -----")

        study = optuna.create_study(
            direction="maximize",
            study_name=f"Attrition_{name}"
        )

        study.optimize(objective, n_trials=n_trials)

        best_params[name] = study.best_params
        best_scores[name] = study.best_value

        print("Best parameters:", study.best_params)
        print(f"Best CV recall for Left: {study.best_value:.4f}")

    return best_params, best_scores


def build_best_model(model_name, params):
    """Build a model using the best Optuna parameters."""

    if model_name == "KNN":
        return KNeighborsClassifier(
            n_neighbors=params["n_neighbors"],
            weights=params["weights"],
            p=params["p"]
        )

    elif model_name == "LogisticRegression":
        return LogisticRegression(
            C=params["C"],
            solver=params["solver"],
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        )

    elif model_name == "DecisionTree":
        return DecisionTreeClassifier(
            criterion=params["criterion"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            min_samples_leaf=params["min_samples_leaf"],
            class_weight="balanced",
            random_state=42
        )

    elif model_name == "SVM":
        svm_params = {
            "C": params["C"],
            "kernel": params["kernel"],
            "class_weight": "balanced"
        }

        if params["kernel"] in ["rbf", "poly"]:
            svm_params["gamma"] = params["gamma"]

        if params["kernel"] == "poly":
            svm_params["degree"] = params["degree"]

        return SVC(**svm_params)

    elif model_name == "GaussianNB":
        return GaussianNB(
            var_smoothing=params["var_smoothing"]
        )

    elif model_name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=params["n_estimators"],
            criterion=params["criterion"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"],
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )

    elif model_name == "GradientBoosting":
        return GradientBoostingClassifier(
            n_estimators=params["n_estimators"],
            learning_rate=params["learning_rate"],
            max_depth=params["max_depth"],
            min_samples_split=params["min_samples_split"],
            min_samples_leaf=params["min_samples_leaf"],
            subsample=params["subsample"],
            random_state=42
        )

    else:
        raise ValueError(f"Unknown model name: {model_name}")
