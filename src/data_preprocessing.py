
def preprocess_data(df):
    """Separate features and target."""
    target = "Attrition"

    X = df.drop(
        columns=[target, "Attrition_binary", "Employee ID"],
        errors="ignore"
    )

    y = df[target]

    print("Preprocessing completed!")
    print("Features shape:", X.shape)
    print("Target shape:", y.shape)

    return X, y
