
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder


def make_preprocessor(numeric_features, categorical_features, scaler_type="standard"):
    """Create a preprocessing transformer."""

    scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()

    transformer = ColumnTransformer(
        transformers=[
            ("num", scaler, numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features
            )
        ],
        remainder="drop"
    )

    return transformer
