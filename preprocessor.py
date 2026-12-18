"""
preprocessor.py
Reusable ColumnTransformer pipeline for Heart Disease Classification.
"""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

NUMERIC_COLS = ["age", "resting bp s", "cholesterol", "max heart rate", "oldpeak"]
NOMINAL_COLS = ["chest pain type", "resting ecg", "ST slope"]
BINARY_COLS = ["sex", "fasting blood sugar", "exercise angina"]


def build_preprocessor() -> ColumnTransformer:
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    binary_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, NUMERIC_COLS),
            ("cat", categorical_pipeline, NOMINAL_COLS),
            ("bin", binary_pipeline, BINARY_COLS),
        ],
        remainder="drop",
    )
