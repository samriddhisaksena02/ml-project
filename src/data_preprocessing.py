"""
Data Preprocessing Module
Diabetes Prediction System Using Machine Learning

This module handles:
1. Loading the dataset from CSV with verification.
2. Checking for missing values, duplicates, and data schema integrity.
3. Identifying medically implausible zero values in physiological features
   (Glucose, BloodPressure, SkinThickness, Insulin, BMI) and marking them as NaN.
4. Leaving valid zeros in features where zero is normal (Pregnancies, Outcome).
5. Performing stratified train-test splitting (80/20) to maintain class ratio.
6. Building a Scikit-learn Pipeline with median imputation and standard scaling,
   ensuring that all statistics are fit on training data ONLY to prevent data leakage.
"""

import os
import logging
from typing import Tuple, Dict, Any, List
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# Set up logging for academic clarity and traceability
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Expected dataset column schema
EXPECTED_COLUMNS: List[str] = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome"
]

# The 8 input features used for model training and prediction
FEATURE_COLUMNS: List[str] = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age"
]

TARGET_COLUMN: str = "Outcome"

# Medically implausible zero columns:
# In living humans, glucose, blood pressure, skinfold thickness, serum insulin,
# and BMI cannot be zero. In the Pima Indians dataset, missing values were recorded as 0.
IMPLAUSIBLE_ZERO_COLUMNS: List[str] = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

# Plausible clinical input ranges for web form validation
# Note: These ranges serve as input sanity checks, not diagnostic thresholds.
VALIDATION_RANGES: Dict[str, Dict[str, Any]] = {
    "Pregnancies": {"min": 0, "max": 25, "type": int, "label": "Pregnancies (count)"},
    "Glucose": {"min": 40.0, "max": 300.0, "type": float, "label": "Plasma Glucose (mg/dL)"},
    "BloodPressure": {"min": 30.0, "max": 200.0, "type": float, "label": "Diastolic Blood Pressure (mm Hg)"},
    "SkinThickness": {"min": 5.0, "max": 100.0, "type": float, "label": "Triceps Skinfold Thickness (mm)"},
    "Insulin": {"min": 10.0, "max": 900.0, "type": float, "label": "2-Hour Serum Insulin (mu U/ml)"},
    "BMI": {"min": 10.0, "max": 75.0, "type": float, "label": "Body Mass Index (weight in kg/(height in m)^2)"},
    "DiabetesPedigreeFunction": {"min": 0.05, "max": 3.0, "type": float, "label": "Diabetes Pedigree Function"},
    "Age": {"min": 10, "max": 125, "type": int, "label": "Age (years)"}
}


def load_dataset(filepath: str = "data/diabetes.csv") -> pd.DataFrame:
    """
    Load and validate the diabetes dataset CSV file.

    Parameters:
        filepath: Path to the diabetes CSV file.

    Returns:
        pd.DataFrame: Loaded dataset.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If file is empty or missing required columns.
    """
    if not os.path.exists(filepath):
        error_msg = (
            f"Dataset file not found at '{filepath}'.\n"
            f"Please ensure 'diabetes.csv' is placed inside the 'data/' folder."
        )
        logger.error(error_msg)
        raise FileNotFoundError(error_msg)

    if os.path.getsize(filepath) == 0:
        error_msg = f"The dataset file at '{filepath}' is empty."
        logger.error(error_msg)
        raise ValueError(error_msg)

    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        error_msg = f"Failed to parse CSV at '{filepath}': {str(e)}"
        logger.error(error_msg)
        raise ValueError(error_msg)

    # Check for missing required columns
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        error_msg = (
            f"Dataset is missing required columns: {missing_cols}.\n"
            f"Found columns: {df.columns.tolist()}"
        )
        logger.error(error_msg)
        raise ValueError(error_msg)

    logger.info(f"Successfully loaded dataset with shape {df.shape}")
    return df


def inspect_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute exploratory statistics on the raw dataset.

    Returns a summary dictionary containing:
    - Dimensions (rows, cols)
    - Null counts
    - Duplicate row counts
    - Medically implausible zero counts per feature
    - Target class distribution
    """
    duplicates = int(df.duplicated().sum())
    nulls = df.isnull().sum().to_dict()
    zero_counts = {col: int((df[col] == 0).sum()) for col in df.columns}
    target_counts = df[TARGET_COLUMN].value_counts().to_dict()

    summary = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": df.columns.tolist(),
        "duplicates": duplicates,
        "null_counts": nulls,
        "zero_counts": zero_counts,
        "target_distribution": target_counts,
        "positive_ratio": float(target_counts.get(1, 0) / len(df))
    }

    logger.info("Dataset inspection summary:")
    logger.info(f"  Rows: {summary['rows']}, Columns: {summary['columns']}")
    logger.info(f"  Duplicates: {summary['duplicates']}")
    logger.info(f"  Medically implausible zeros in Glucose: {zero_counts.get('Glucose', 0)}")
    logger.info(f"  Medically implausible zeros in Insulin: {zero_counts.get('Insulin', 0)}")
    logger.info(f"  Target distribution: {target_counts}")

    return summary


def clean_and_prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separate features and target, and replace medically implausible zero values with NaN.

    Why this step is critical (Viva Explanation):
    In medical science, a living person cannot have a blood glucose of 0 or diastolic BP of 0.
    In the Pima Indians dataset, 0 was used as an encoding for unmeasured values.
    If we leave these as 0, standard scaling and linear models will treat them as real values,
    severely skewing weights. By converting 0 to NaN, Scikit-learn's SimpleImputer
    can compute the true median from valid physiological readings.
    Crucially, Pregnancies=0 and Outcome=0 are left unchanged because 0 is a completely
    valid count of pregnancies and negative diabetes status.

    Parameters:
        df: Raw dataset DataFrame.

    Returns:
        X (pd.DataFrame): Cleaned feature matrix with NaNs for implausible zeros.
        y (pd.Series): Target vector (Outcome).
    """
    df_clean = df.copy()

    # Drop duplicate records if any exist
    if df_clean.duplicated().sum() > 0:
        logger.info(f"Dropping {df_clean.duplicated().sum()} duplicate rows.")
        df_clean = df_clean.drop_duplicates()

    # Separate X and y
    X = df_clean[FEATURE_COLUMNS].copy()
    y = df_clean[TARGET_COLUMN].copy()

    # Replace 0 with NaN only in the medically implausible columns
    X[IMPLAUSIBLE_ZERO_COLUMNS] = X[IMPLAUSIBLE_ZERO_COLUMNS].replace(0, np.nan)

    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split the dataset into training and testing sets with target stratification.

    Why stratification is essential:
    The dataset has an imbalanced outcome (~65% negative, ~35% positive).
    Stratification ensures that both training and testing sets maintain the exact
    same positive-to-negative ratio, preventing sample bias.

    Returns:
        X_train, X_test, y_train, y_test
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )
    logger.info(
        f"Split dataset: {len(X_train)} train samples ({(y_train==1).sum()} pos), "
        f"{len(X_test)} test samples ({(y_test==1).sum()} pos)"
    )
    return X_train, X_test, y_train, y_test


def build_preprocessing_pipeline() -> Pipeline:
    """
    Construct the Scikit-learn preprocessing pipeline.

    Steps:
    1. SimpleImputer(strategy='median'): Imputes missing values (NaNs) with the column median.
       Using the median is robust to extreme outliers (e.g. very high insulin levels).
    2. StandardScaler(): Scales features to zero mean and unit variance.
       Prevents features with large magnitudes (e.g., Insulin 0-800) from dominating
       features with small magnitudes (e.g., DiabetesPedigreeFunction 0.08-2.4).

    Data Leakage Prevention:
    This pipeline is fit on X_train ONLY during training.
    The fitted medians and standard deviations are saved and reused for X_test
    and incoming web predictions.
    """
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
