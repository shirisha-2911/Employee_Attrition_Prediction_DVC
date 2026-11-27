
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def evaluate_model(model, X_train, X_test, y_train, y_test):
    """Train the best pipeline and evaluate its performance."""

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    train_accuracy = model.score(X_train, y_train)
    test_accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, pos_label="Left", zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, pos_label="Left", zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, pos_label="Left", zero_division=0
    )

    cm = confusion_matrix(y_test, y_pred)

    print("\nTrain accuracy:", round(train_accuracy, 4))
    print("Test accuracy:", round(test_accuracy, 4))
    print("Precision (Left):", round(precision, 4))
    print("Recall (Left):", round(recall, 4))
    print("F1-score (Left):", round(f1, 4))
    print("Confusion matrix:\n", cm)

    return {
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "precision_left": precision,
        "recall_left": recall,
        "f1_left": f1,
        "confusion_matrix": cm,
        "y_pred": y_pred
    }


def print_classification_report(y_test, y_pred):
    """Display classification report."""

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
