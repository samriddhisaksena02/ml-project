"""
Flask Web Application Backend
Diabetes Prediction System Using Machine Learning

Second-Year B.Tech CSE / AIML Academic Project.

Routes:
- GET  /             : Home / Landing Page
- GET  /predict      : Prediction Input Form
- POST /predict      : Validates Inputs & Executes ML Pipeline Prediction
- GET  /about        : Machine Learning Theory, Architecture, and Concepts
- GET  /performance  : Model Evaluation Dashboard (Metrics & Visualizations)
- GET  /outputs/<f>  : Serves Evaluation Chart Artifacts
"""

import os
import json
import logging
from typing import Dict, Any, Tuple, Optional
import joblib
import pandas as pd
import numpy as np
from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    send_from_directory,
    abort
)

from src.data_preprocessing import (
    FEATURE_COLUMNS,
    VALIDATION_RANGES,
    clean_and_prepare_features
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
# Secret key for flash messaging and session security in development
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "academic-diabetes-ml-project-key-2026")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "diabetes_pipeline.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "outputs", "metrics.json")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

# Global pipeline instance (cached in memory)
_pipeline = None


def get_pipeline():
    """
    Lazy-load and cache the trained Scikit-learn pipeline.
    Avoids reloading from disk on every request.
    """
    global _pipeline
    if _pipeline is None:
        if os.path.exists(MODEL_PATH):
            try:
                _pipeline = joblib.load(MODEL_PATH)
                logger.info("Successfully loaded machine learning pipeline from disk.")
            except Exception as e:
                logger.error(f"Error deserializing model pipeline: {e}")
                _pipeline = None
        else:
            logger.warning(f"Model pipeline not found at {MODEL_PATH}")
            _pipeline = None
    return _pipeline


def load_metrics_data() -> Optional[Dict[str, Any]]:
    """
    Safely load model performance metrics from outputs/metrics.json.
    """
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error reading metrics JSON: {e}")
            return None
    return None


def validate_prediction_input(form_data: Dict[str, Any]) -> Tuple[Optional[Dict[str, float]], Dict[str, str]]:
    """
    Strict server-side validation for all 8 patient features.
    
    Checks:
    - Missing or empty fields
    - Non-numeric or malformed data (rejects NaN, Inf, strings)
    - Value bounds against plausible physiological ranges
    
    Returns:
        (validated_data, errors_dict)
    """
    errors: Dict[str, str] = {}
    validated_values: Dict[str, float] = {}

    for feature in FEATURE_COLUMNS:
        raw_val = form_data.get(feature, "").strip()
        spec = VALIDATION_RANGES[feature]
        label = spec["label"]
        min_v = spec["min"]
        max_v = spec["max"]

        if not raw_val:
            errors[feature] = f"{label} is required."
            continue

        # Prevent special non-finite float strings like 'NaN', 'Infinity', '-inf'
        if raw_val.lower() in ("nan", "inf", "-inf", "+inf", "infinity", "-infinity"):
            errors[feature] = f"{label} must be a valid finite number."
            continue

        try:
            val = float(raw_val)
        except (ValueError, TypeError):
            errors[feature] = f"{label} must be a valid numeric value."
            continue

        if not np.isfinite(val):
            errors[feature] = f"{label} must be a finite number."
            continue

        if spec["type"] is int:
            if not val.is_integer():
                errors[feature] = f"{label} must be a whole number (integer)."
                continue
            val = int(val)

        if val < min_v or val > max_v:
            errors[feature] = f"{label} must be between {min_v} and {max_v}."
            continue

        validated_values[feature] = val

    if errors:
        return None, errors
    return validated_values, {}


@app.route("/")
def index():
    """Home / Landing page."""
    model_loaded = os.path.exists(MODEL_PATH)
    metrics = load_metrics_data()
    return render_template("index.html", model_loaded=model_loaded, metrics=metrics)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    """
    Prediction Form (GET) and Inference Processor (POST).
    """
    pipeline = get_pipeline()
    model_available = pipeline is not None

    if request.method == "GET":
        return render_template(
            "predict.html",
            ranges=VALIDATION_RANGES,
            features=FEATURE_COLUMNS,
            model_available=model_available,
            form_data={},
            errors={}
        )

    # Handle POST
    if not model_available:
        flash(
            "The machine learning model pipeline has not been trained yet. "
            "Please run 'python -m src.train_model' in your terminal before predicting.",
            "danger"
        )
        return render_template(
            "predict.html",
            ranges=VALIDATION_RANGES,
            features=FEATURE_COLUMNS,
            model_available=False,
            form_data=request.form.to_dict(),
            errors={}
        )

    validated_values, errors = validate_prediction_input(request.form)

    if errors:
        flash("Please correct the errors in the highlighted fields.", "warning")
        return render_template(
            "predict.html",
            ranges=VALIDATION_RANGES,
            features=FEATURE_COLUMNS,
            model_available=True,
            form_data=request.form.to_dict(),
            errors=errors
        ), 400

    try:
        # Prepare single-row DataFrame with exact feature columns
        input_df = pd.DataFrame([validated_values], columns=FEATURE_COLUMNS)

        # Generate prediction using saved pipeline
        raw_pred = int(pipeline.predict(input_df)[0])

        # Generate estimated class probability
        if hasattr(pipeline, "predict_proba"):
            probabilities = pipeline.predict_proba(input_df)[0]
            prob_negative = round(float(probabilities[0]) * 100, 1)
            prob_positive = round(float(probabilities[1]) * 100, 1)
        else:
            prob_negative = None
            prob_positive = None

        result_label = "Higher Predicted Likelihood" if raw_pred == 1 else "Lower Predicted Likelihood"
        badge_class = "danger" if raw_pred == 1 else "success"

        return render_template(
            "result.html",
            prediction=raw_pred,
            result_label=result_label,
            badge_class=badge_class,
            prob_positive=prob_positive,
            prob_negative=prob_negative,
            input_values=validated_values,
            model_name="Logistic Regression Pipeline (with Standard Scaling & Median Imputation)",
            ranges=VALIDATION_RANGES
        )

    except Exception as e:
        logger.error(f"Inference error during prediction: {e}", exc_info=True)
        flash("An unexpected error occurred while processing the prediction. Please try again.", "danger")
        return render_template(
            "predict.html",
            ranges=VALIDATION_RANGES,
            features=FEATURE_COLUMNS,
            model_available=True,
            form_data=request.form.to_dict(),
            errors={"general": "Internal prediction pipeline execution failed."}
        ), 500


@app.route("/about")
def about():
    """
    Project Information, Machine Learning Concepts, and Model Details.
    """
    metrics = load_metrics_data()
    return render_template("about.html", metrics=metrics, ranges=VALIDATION_RANGES)


@app.route("/performance")
def performance():
    """
    Model Evaluation Dashboard: Live metrics, charts, and confusion matrix.
    """
    metrics = load_metrics_data()
    model_trained = metrics is not None
    return render_template(
        "performance.html",
        model_trained=model_trained,
        metrics=metrics
    )


@app.route("/outputs/<path:filename>")
def serve_output(filename):
    """
    Safely serve generated evaluation chart artifacts from the outputs directory.
    """
    allowed_files = {"confusion_matrix.png", "model_comparison.png", "feature_importance.png", "metrics.json"}
    if filename not in allowed_files:
        abort(404)
    return send_from_directory(OUTPUTS_DIR, filename)


@app.errorhandler(404)
def page_not_found(e):
    return render_template("base.html", error_title="404 - Page Not Found", error_message="The requested page does not exist."), 404


@app.errorhandler(500)
def server_error(e):
    return render_template("base.html", error_title="500 - Server Error", error_message="An internal server error occurred."), 500


if __name__ == "__main__":
    # College mini-project development server
    port = int(os.environ.get("PORT", 5000))
    logger.info(f"Starting Diabetes Prediction Flask Server on http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=True)
