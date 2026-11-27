
import pandas as pd

def load_data(file_path):
    """Load the employee attrition dataset."""
    try:
        df = pd.read_csv(file_path)
        print("Dataset loaded successfully!")
        print("Dataset shape:", df.shape)
        return df

    except Exception as e:
        print("Error loading dataset:", e)
        return None


def clean_data(df):
    """Remove duplicate rows and missing target values."""
    df = df.drop_duplicates().copy()
    df = df.dropna(subset=["Attrition"])

    print("Data cleaning completed!")
    print("Cleaned dataset shape:", df.shape)

    return df
