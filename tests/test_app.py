"""
Automated Test Suite for Diabetes Prediction System
Using pytest and Flask test client.

Covers:
- Home, Predict, About, and Performance GET routes
- Valid prediction form submissions (low-risk and high-risk)
- Form validation edge cases (missing fields, negative values, text, NaN, Inf, out-of-range)
- Missing model file graceful degradation
- Preprocessing and leakage-free pipeline integrity
"""

import os
import pytest
import numpy as np
import pandas as pd
from app import app, validate_prediction_input, get_pipeline
from src.data_preprocessing import (
    clean_and_prepare_features,
    split_data,
    build_preprocessing_pipeline,
    FEATURE_COLUMNS,
    VALIDATION_RANGES
)


@pytest.fixture
def client():
    """Create Flask test client."""
    app.config["TESTING"] = True
    app.config["WTF_CSRF_ENABLED"] = False
    with app.test_client() as client:
        yield client


@pytest.fixture
def valid_low_risk_data():
    return {
        "Pregnancies": "1",
        "Glucose": "85",
        "BloodPressure": "66",
        "SkinThickness": "29",
        "Insulin": "90",
        "BMI": "24.2",
        "DiabetesPedigreeFunction": "0.25",
        "Age": "25"
    }


@pytest.fixture
def valid_high_risk_data():
    return {
        "Pregnancies": "6",
        "Glucose": "175",
        "BloodPressure": "88",
        "SkinThickness": "34",
        "Insulin": "220",
        "BMI": "36.5",
        "DiabetesPedigreeFunction": "0.78",
        "Age": "51"
    }


# ==========================================
# 1. Route Responses (GET requests)
# ==========================================

def test_home_page_response(client):
    """GET / should return 200 and contain project title."""
    response = client.get("/")
    assert response.status_code == 200
    assert b"Diabetes Prediction System" in response.data
    assert b"Start Prediction" in response.data


def test_predict_page_response(client):
    """GET /predict should return 200 and render the 8 input fields."""
    response = client.get("/predict")
    assert response.status_code == 200
    for feature in FEATURE_COLUMNS:
        assert f'name="{feature}"'.encode() in response.data


def test_about_page_response(client):
    """GET /about should return 200 and contain machine learning concepts."""
    response = client.get("/about")
    assert response.status_code == 200
    assert b"Logistic Regression" in response.data
    assert b"Recall" in response.data


def test_performance_page_response(client):
    """GET /performance should return 200 and display the dashboard."""
    response = client.get("/performance")
    assert response.status_code == 200
    assert b"Model Performance Dashboard" in response.data


# ==========================================
# 2. Form Input Validation Edge Cases
# ==========================================

def test_valid_input_validation(valid_low_risk_data):
    """Test validator with valid clinical numbers."""
    validated, errors = validate_prediction_input(valid_low_risk_data)
    assert errors == {}
    assert validated is not None
    assert validated["Glucose"] == 85.0
    assert validated["Pregnancies"] == 1


def test_missing_form_fields(client):
    """POST /predict with missing fields should be rejected with 400."""
    incomplete_data = {
        "Pregnancies": "1",
        "Glucose": "100"
        # Remaining 6 fields missing
    }
    response = client.post("/predict", data=incomplete_data)
    assert response.status_code == 400
    assert b"Blood Pressure is required" in response.data or b"required" in response.data


def test_empty_form_submission(client):
    """POST /predict with completely empty form should return 400."""
    response = client.post("/predict", data={})
    assert response.status_code == 400
    assert b"is required" in response.data


def test_text_instead_of_number(client, valid_low_risk_data):
    """POST /predict with alphabetical text should return 400."""
    bad_data = valid_low_risk_data.copy()
    bad_data["Glucose"] = "high"
    response = client.post("/predict", data=bad_data)
    assert response.status_code == 400
    assert b"must be a valid numeric value" in response.data


def test_negative_values_rejected(client, valid_low_risk_data):
    """POST /predict with negative values should be rejected with 400."""
    bad_data = valid_low_risk_data.copy()
    bad_data["Glucose"] = "-50"
    response = client.post("/predict", data=bad_data)
    assert response.status_code == 400
    assert b"must be between" in response.data


def test_nan_and_infinity_strings_rejected(client, valid_low_risk_data):
    """POST /predict with 'NaN', 'inf', '-inf' strings should be safely rejected."""
    for bad_val in ["NaN", "nan", "inf", "-inf", "Infinity"]:
        bad_data = valid_low_risk_data.copy()
        bad_data["BMI"] = bad_val
        response = client.post("/predict", data=bad_data)
        assert response.status_code == 400
        assert b"must be a valid finite number" in response.data


def test_out_of_range_values_rejected(client, valid_low_risk_data):
    """POST /predict with values beyond reasonable range should return 400."""
    bad_data = valid_low_risk_data.copy()
    bad_data["Age"] = "250"  # Plausible age max is 125
    response = client.post("/predict", data=bad_data)
    assert response.status_code == 400
    assert b"must be between" in response.data


# ==========================================
# 3. Successful Predictions
# ==========================================

def test_successful_low_risk_prediction(client, valid_low_risk_data):
    """POST /predict with low-risk profile should return 200 and result card."""
    response = client.post("/predict", data=valid_low_risk_data)
    assert response.status_code == 200
    assert b"Prediction Result" in response.data
    assert b"Lower Predicted Likelihood" in response.data
    assert b"educational machine learning project" in response.data


def test_successful_high_risk_prediction(client, valid_high_risk_data):
    """POST /predict with high-risk profile should return 200 and result card."""
    response = client.post("/predict", data=valid_high_risk_data)
    assert response.status_code == 200
    assert b"Prediction Result" in response.data
    assert b"Higher Predicted Likelihood" in response.data


# ==========================================
# 4. Graceful Missing Model Handling
# ==========================================

def test_missing_model_graceful_handling(client, valid_low_risk_data, monkeypatch):
    """When pipeline is None, POST /predict should flash warning without 500 error."""
    import app as flask_app
    monkeypatch.setattr(flask_app, "get_pipeline", lambda: None)

    response = client.post("/predict", data=valid_low_risk_data)
    assert response.status_code == 200  # Re-renders predict form with flash warning
    assert b"not been trained yet" in response.data


# ==========================================
# 5. Data Preprocessing & Pipeline Logic
# ==========================================

def test_data_preprocessing_implausible_zeros():
    """Verify that implausible zeros are converted to NaN, while pregnancies zero is preserved."""
    sample_df = pd.DataFrame([{
        "Pregnancies": 0,       # Valid 0
        "Glucose": 0,           # Implausible 0 -> should become NaN
        "BloodPressure": 0,     # Implausible 0 -> should become NaN
        "SkinThickness": 0,     # Implausible 0 -> should become NaN
        "Insulin": 0,           # Implausible 0 -> should become NaN
        "BMI": 0.0,             # Implausible 0 -> should become NaN
        "DiabetesPedigreeFunction": 0.5,
        "Age": 25,
        "Outcome": 0            # Valid 0
    }])

    X, y = clean_and_prepare_features(sample_df)
    assert X.loc[0, "Pregnancies"] == 0
    assert pd.isna(X.loc[0, "Glucose"])
    assert pd.isna(X.loc[0, "BloodPressure"])
    assert pd.isna(X.loc[0, "SkinThickness"])
    assert pd.isna(X.loc[0, "Insulin"])
    assert pd.isna(X.loc[0, "BMI"])
    assert y.loc[0] == 0


def test_preprocessing_pipeline_fit_and_transform():
    """Verify that preprocessing pipeline imputes and standardizes without errors."""
    pipeline = build_preprocessing_pipeline()
    X_sample = pd.DataFrame([
        [0, 120, 70, 20, 80, 25.0, 0.3, 25],
        [3, np.nan, 80, np.nan, np.nan, 30.0, 0.5, 45],
        [1, 140, 75, 25, 100, 28.0, 0.4, 35]
    ], columns=FEATURE_COLUMNS)

    Xt = pipeline.fit_transform(X_sample)
    assert Xt.shape == (3, 8)
    assert not np.isnan(Xt).any()
