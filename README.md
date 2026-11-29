# Diabetes Prediction System Using Machine Learning

An end-to-end, academic-grade Machine Learning and Web Application project developed for second-year B.Tech Computer Science and Engineering (CSE) / Artificial Intelligence and Machine Learning (AIML) coursework and laboratory viva demonstrations.

---

## 1. Problem Statement

Diabetes mellitus is one of the leading global causes of morbidity and mortality. Early detection of diabetes risk allows for timely lifestyle modifications and medical intervention, which can prevent or delay complications such as cardiovascular disease, kidney failure, neuropathy, and retinopathy. 

Traditional clinical screening relies heavily on in-person diagnostic laboratories and specialized equipment. Developing an automated, data-driven machine learning system enables students and researchers to explore how non-invasive and routine clinical measurements can assist in preliminary risk stratification.

---

## 2. Project Objectives

1. **End-to-End Machine Learning Pipeline:** Implement a complete workflow spanning data ingestion, exploratory data analysis (EDA), leakage-free preprocessing, model training, evaluation, and serialization.
2. **Clinical Implausible Zero Handling:** Identify and treat biologically impossible zero values (in glucose, blood pressure, insulin, skin thickness, and BMI) as missing data, imputing them using median statistics fit strictly on training splits.
3. **Model Comparison & Clinical Selection:** Train and compare Logistic Regression, Decision Tree, and Random Forest classifiers on identical stratified test holdouts (20%), prioritizing **Recall (Sensitivity)** and **ROC-AUC** over raw accuracy to minimize dangerous False Negatives.
4. **Interactive Healthcare Web Application:** Provide an intuitive, responsive web dashboard built with Flask and Bootstrap 5 featuring client-side and server-side validation, demo sample buttons for viva presentation, and clear educational disclaimers.

---

## 3. Dataset Source & Description

- **Dataset Name:** Pima Indians Diabetes Database
- **Source:** National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK), hosted on [Kaggle](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database).
- **Target Population:** Females aged 21 years and older of Pima Indian heritage living near Phoenix, Arizona.
- **Dimensions:** 768 patient records &times; 9 columns (8 input features + 1 target).
- **File Location:** `data/diabetes.csv`

### Feature Schema

| # | Feature Name | Description | Clinical Units | Implausible Zero? |
|---|--------------|-------------|----------------|-------------------|
| 1 | `Pregnancies` | Number of times pregnant | Count (0 - 25) | No (0 is valid) |
| 2 | `Glucose` | Plasma glucose concentration at 2h in OGTT | mg/dL (40 - 300) | **Yes (5 zeros)** |
| 3 | `BloodPressure` | Diastolic blood pressure | mm Hg (30 - 200) | **Yes (35 zeros)** |
| 4 | `SkinThickness` | Triceps skinfold thickness | mm (5 - 100) | **Yes (227 zeros)** |
| 5 | `Insulin` | 2-Hour serum insulin | μU/mL (10 - 900) | **Yes (374 zeros)** |
| 6 | `BMI` | Body Mass Index (weight in kg / height in m²) | kg/m² (10.0 - 75.0) | **Yes (11 zeros)** |
| 7 | `DiabetesPedigreeFunction` | Genetic diabetes family history score | Ratio (0.05 - 3.00) | No |
| 8 | `Age` | Patient age | Years (10 - 125) | No |
| 9 | `Outcome` | Target label: `0 = Non-Diabetic`, `1 = Diabetic` | Binary `{0, 1}` | **Target (Not an input)** |

---

## 4. Technology Stack & Requirements

### Software Requirements
- **Python:** 3.10, 3.11, 3.12, or 3.13
- **Scikit-Learn (≥ 1.3.0):** Machine learning estimators, ColumnTransformer, SimpleImputer, StandardScaler, Pipeline.
- **Flask (≥ 2.3.0):** WSGI web framework, Jinja2 templating, session flash alerts.
- **Pandas (≥ 2.0.0) & NumPy (≥ 1.24.0):** Data manipulation, schema validation, array operations.
- **Matplotlib (≥ 3.7.0) & Seaborn (≥ 0.12.0):** Non-interactive chart and heatmap generation (`Agg` backend).
- **Pytest (≥ 7.4.0):** Automated test suite.
- **Joblib (≥ 1.3.0):** Pipeline serialization.
- **Bootstrap 5 & Bootstrap Icons:** Responsive front-end UI framework.

### Hardware Requirements
- Any standard computer (macOS, Windows, or Linux) with at least 2 GB RAM and 200 MB free disk space.

---

## 5. Project Directory Structure

```
mlproject/
│
├── app.py                      # Flask web application backend and routing
├── requirements.txt            # Python dependencies
├── README.md                   # Comprehensive project setup and user guide
├── PROJECT_REPORT.md           # Academic project report for B.Tech submission
├── VIVA_QUESTIONS.md           # 25+ viva voce questions with beginner-friendly answers
├── .gitignore                  # Git exclusions for environments, models, and cache
│
├── data/
│   └── diabetes.csv            # Kaggle Pima Indians Diabetes CSV
│
├── models/
│   └── diabetes_pipeline.joblib# Frozen Scikit-Learn pipeline (imputer + scaler + model)
│
├── notebooks/
│   └── diabetes_analysis.ipynb # Jupyter notebook for Exploratory Data Analysis
│
├── src/
│   ├── __init__.py             # Package initializer
│   ├── data_preprocessing.py   # Dataset loading, cleaning, zero handling, splitting
│   ├── train_model.py          # Multi-model training, pipeline assembly, joblib export
│   └── evaluate_model.py       # Evaluation metrics, confusion matrix, chart generators
│
├── outputs/
│   ├── confusion_matrix.png    # Test set confusion matrix heatmap
│   ├── model_comparison.png    # Grouped bar chart comparing all 3 classifiers
│   ├── feature_importance.png  # Standardized coefficients / feature weight chart
│   └── metrics.json            # Machine-readable evaluation metrics for Flask dashboard
│
├── templates/
│   ├── base.html               # Shared layout, navbar, flash container, footer
│   ├── index.html              # Landing page (hero, how it works, tech stack)
│   ├── predict.html            # 8-field clinical prediction input form
│   ├── result.html             # Prediction result card with estimated probabilities
│   ├── about.html              # Academic concepts, algorithms, and theory
│   └── performance.html        # Dynamic model performance analytics dashboard
│
├── static/
│   ├── css/
│   │   └── style.css           # Clean healthcare dashboard theme
│   ├── js/
│   │   └── script.js           # Demo sample loaders, validation, and spinner
│   └── images/
│
└── tests/
    ├── conftest.py             # Pytest root configuration
    └── test_app.py             # 16 automated tests covering edge cases & routes
```

---

## 6. Installation & Setup Instructions

Follow these step-by-step terminal instructions to run the project locally.

### Step 1: Open Your Terminal or Command Prompt
Navigate to the root directory where the project is saved:
```bash
cd mlproject
```

### Step 2: Create a Virtual Environment

**On macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**On Windows (Command Prompt):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**On Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Step 3: Install Required Dependencies
```bash
pip install -r requirements.txt
```

---

## 7. How to Place or Verify the Dataset

The application expects the CSV file to be located at `data/diabetes.csv`.
If the dataset is already present, verify it by checking the first few rows:
```bash
head -n 5 data/diabetes.csv
```

### Manual Kaggle Download Instructions (If Missing)
1. Visit the Kaggle dataset page: [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database).
2. Click **Download** (requires a free Kaggle account).
3. Unzip the downloaded archive `archive.zip`.
4. Rename the extracted file to `diabetes.csv` (if named differently) and move it inside the `data/` folder:
   ```bash
   mkdir -p data
   cp /path/to/downloaded/diabetes.csv data/diabetes.csv
   ```

---

## 8. Training and Evaluating the Machine Learning Pipeline

Before launching the web application for the first time, train the models and generate evaluation metrics:

```bash
python -m src.train_model
```

### What This Command Does:
1. Loads `data/diabetes.csv` and inspects column types and zero distributions.
2. Converts implausible zeros in Glucose, BP, Skinfold, Insulin, and BMI to `NaN`.
3. Performs an **80/20 Stratified Train-Test Split** (`stratify=y`, `random_state=42`).
4. Trains three Scikit-learn Pipelines:
   - **Logistic Regression (Primary)** with `class_weight='balanced'`
   - **Decision Tree Classifier (Comparison)** with `max_depth=5`
   - **Random Forest Classifier (Comparison)** with 100 estimators
5. Evaluates all three models on the exact same 154-sample test split.
6. Serializes the primary pipeline into `models/diabetes_pipeline.joblib`.
7. Exports visual plots and `metrics.json` into `outputs/`.

---

## 9. Running Automated Tests

Run the automated test suite with pytest to verify routes, validation limits, edge cases, and pipeline integrity:

```bash
pytest -v
```

*Expected output:* `16 passed in ~3.5s`

---

## 10. Launching the Flask Web Application

Start the local Flask development server:

```bash
python app.py
```

Open your web browser and navigate to:
```
http://127.0.0.1:5000
```

---

## 11. Navigating the Application

1. **Home (`/`):** View project overview, architectural summary, live model readiness status, and educational disclaimers.
2. **Predict (`/predict`):**
   - Click **"Load Low-Risk Sample"** or **"Load High-Risk Sample"** to instantly test representative cases during viva demonstrations.
   - Enter custom clinical measurements within the validated physiological ranges.
   - Click **"Generate Prediction"** to observe real-time inference.
3. **Result (`/predict` POST):**
   - View outcome badge (`Higher Predicted Likelihood` or `Lower Predicted Likelihood`).
   - Review model-estimated probabilities and submitted values echo.
4. **Performance (`/performance`):**
   - Inspect live test metrics (Test Accuracy: **73.4%**, Recall: **70.4%**, ROC-AUC: **0.813**).
   - View the Confusion Matrix heatmap, Feature Coefficients chart, and Multi-Model Comparison chart.
5. **About (`/about`):**
   - Read theoretical explanations of supervised learning, logistic regression mathematics, sigmoid function, data leakage prevention, and metrics.

---

## 12. Troubleshooting Common Issues

| Issue | Cause | Solution |
|---|---|---|
| `ModuleNotFoundError: No module named 'flask'` | Active virtualenv not detected | Run `source .venv/bin/activate` (macOS/Linux) or `.venv\Scripts\activate` (Windows) before running scripts. |
| `FileNotFoundError: Dataset file not found at 'data/diabetes.csv'` | CSV not in `data/` folder | Download the dataset from Kaggle and place it at `data/diabetes.csv`. |
| Prediction page shows `"Model Pipeline Not Available"` | Pipeline not trained | Run `python -m src.train_model` to train and serialize the model. |
| `Address already in use` error on port 5000 | Another process running on port 5000 | Run on a different port: `PORT=5001 python app.py` (macOS/Linux) or change port in `app.py`. |

---

## 13. Limitations & Future Scope

### Limitations
- **Demographic Specificity:** The Pima Indians dataset represents a specific demographic group (Pima Indian women ≥ 21 years old). Risk coefficients may vary in broader multi-ethnic cohorts.
- **Dataset Scale:** 768 total records is modest; larger datasets with longitudinal patient histories would enhance stability.
- **Missing Insulin Records:** 48.7% of insulin values were missing in the original dataset and imputed using training medians.

### Future Scope
- Integration with electronic health record (EHR) standards (e.g., HL7 / FHIR).
- Implementing Explainable AI (XAI) libraries such as SHAP (SHapley Additive exPlanations) or LIME for patient-specific feature attribution.
- Adding automated email alerts for follow-up testing recommendations.
- Deploying using production-grade WSGI servers (Gunicorn / Nginx) and containerization via Docker.

---

## 14. Academic Integrity & Medical Disclaimer

> **IMPORTANT DISCLAIMER:**
> This software is an educational machine learning project created for academic B.Tech CSE / AIML demonstration purposes only. It is **not** a certified medical diagnostic device. Predictions are statistical estimates and may be incorrect. Never make healthcare decisions based on this tool. Always consult a qualified medical professional for health evaluations.
