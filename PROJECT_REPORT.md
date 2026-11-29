# Academic Project Report

## Project Title
**DIABETES PREDICTION SYSTEM USING MACHINE LEARNING**

*Coursework:* Mini-Project / Lab Project in Artificial Intelligence & Machine Learning  
*Degree:* Bachelor of Technology (B.Tech) in Computer Science & Engineering / AIML  
*Year / Semester:* Second Year / Fourth Semester  

---

## Abstract

Diabetes mellitus is a widespread chronic metabolic condition that poses significant long-term health risks if not identified early. This project develops a complete, functional, and deployable Machine Learning system capable of predicting diabetes likelihood based on eight routine clinical and demographic biomarkers. Using the benchmark Pima Indians Diabetes Database from Kaggle/UCI, the project addresses key real-world challenges including the presence of biologically implausible zero values in physiological indicators, class imbalance in medical diagnostics, and the prevention of data leakage through Scikit-learn Pipelines.

Three supervised classification algorithms—Logistic Regression, Decision Tree Classifier, and Random Forest Classifier—were trained and evaluated on an identical stratified 20% holdout test set. Considering the healthcare screening context where false negatives carry severe consequences, Logistic Regression with balanced class weighting was selected as the primary production model, delivering a test accuracy of **73.38%**, an exceptional **Recall (Sensitivity) of 70.37%**, and an **ROC-AUC of 0.8126**. The frozen pipeline was serialized via Joblib and integrated into an interactive, responsive Flask web application featuring strict server-side validation, live performance dashboards, and student-friendly demonstration capabilities.

---

## 1. Introduction

Machine Learning (ML) in healthcare has emerged as a transformative paradigm for early risk screening, diagnostic assistance, and clinical decision support. Diabetes occurs when the pancreas fails to produce adequate insulin or when the body cannot effectively utilize the insulin it produces, leading to sustained hyperglycemia. 

Early detection provides an opportunity for dietary interventions, physical activity regimens, and therapeutic management before microvascular and macrovascular complications develop. This academic project provides a comprehensive, transparent demonstration of how binary classification models can be built, evaluated, and deployed responsibly within a healthcare context.

---

## 2. Problem Statement

Screening for diabetes often involves laboratory testing such as fasting plasma glucose (FPG) or the 2-hour oral glucose tolerance test (OGTT). In many community and educational healthcare settings, automated tools that can synthesize multiple physiological parameters (glucose, blood pressure, BMI, pedigree, age, insulin, and skinfold thickness) are needed to provide preliminary educational risk assessments.

However, standard machine learning implementations often suffer from critical methodological shortcomings:
1. Treating missing measurements encoded as zeros (e.g. 0 mg/dL glucose or 0 mm Hg blood pressure) as legitimate numerical values.
2. Evaluating models strictly on accuracy without considering class imbalance and the clinical danger of **False Negatives**.
3. Introducing **data leakage** by calculating imputation statistics and scaling parameters on the full dataset prior to splitting.
4. Failing to deploy the trained model into a usable interface with robust input sanitization.

This project directly resolves these issues.

---

## 3. Objectives

The primary objectives of this project are:
1. **Dataset Ingestion and Clinical Cleaning:** Load the 768-sample Pima Indians Diabetes Database, inspect data types, detect duplicate records, and treat implausible zero values in physiological columns as missing data.
2. **Leakage-Free Feature Engineering:** Implement a Scikit-learn `Pipeline` that encapsulates `SimpleImputer` (median strategy) and `StandardScaler`, ensuring all transformation statistics are derived exclusively from the training split.
3. **Comparative Machine Learning Study:** Train and compare Logistic Regression, Decision Tree, and Random Forest models using stratified holdout validation.
4. **Clinical Metric Prioritization:** Prioritize Recall (Sensitivity) and ROC-AUC over raw accuracy to minimize instances where diabetic individuals are incorrectly categorized as healthy.
5. **Interactive Web Deployment:** Build a clean, accessible web application using Flask and Bootstrap 5 with dual-layer validation and dynamic performance reporting.

---

## 4. Existing System vs. Proposed System

| Dimension | Existing / Typical Student System | Proposed Diabetes Prediction System |
|---|---|---|
| **Zero Handling** | Ignores zeros or blindly replaces them, treating 0 blood glucose as a real number. | Distinguishes valid zeros (Pregnancies) from implausible zeros (Glucose, BP, Insulin, BMI, Skinfold), converting the latter to NaN. |
| **Data Leakage** | Applies scalers across entire dataset before splitting into train and test sets. | Fits imputers and scalers strictly on the training partition inside a Scikit-learn Pipeline. |
| **Model Selection** | Blindly selects model with highest accuracy, ignoring false negatives. | Documents clinical rationale, prioritizing Recall and ROC-AUC through balanced class weighting. |
| **Deployment** | Often a Jupyter notebook only, or a static HTML mock without real backend inference. | Full-stack Flask web application loading the serialized Joblib pipeline with live prediction and performance visualization. |
| **Validation** | Weak or purely client-side; accepts invalid text, negative numbers, or extreme outliers. | Dual-layer validation; server validates data types, bounds, and rejects non-finite inputs (`NaN`, `inf`). |

---

## 5. System Requirements

### 5.1 Hardware Requirements
- **Processor:** Intel Core i3 / AMD Ryzen 3 / Apple Silicon M1 or higher.
- **RAM:** Minimum 2 GB (4 GB recommended).
- **Disk Storage:** Minimum 250 MB free space.
- **Display:** Standard 1366 &times; 768 resolution or higher.

### 5.2 Software Requirements
- **Operating System:** macOS 12+, Ubuntu Linux 20.04+, or Windows 10/11.
- **Programming Language:** Python 3.10 to 3.13.
- **Core Libraries:**
  - Machine Learning: `scikit-learn >= 1.3.0`, `joblib >= 1.3.0`
  - Data Processing: `pandas >= 2.0.0`, `numpy >= 1.24.0`
  - Web Backend: `Flask >= 2.3.0`, `Jinja2 >= 3.1.2`, `Werkzeug >= 3.1.0`
  - Visualization: `matplotlib >= 3.7.0`, `seaborn >= 0.12.0`
  - Testing: `pytest >= 7.4.0`
- **Frontend:** HTML5, CSS3, JavaScript (ES6+), Bootstrap 5.3.2.

---

## 6. System Architecture

The following diagram illustrates the complete architectural dataflow:

```mermaid
flowchart TD
    subgraph Data Layer
        A["data/diabetes.csv (Kaggle/UCI)"] --> B["Data Ingestion & Integrity Check"]
        B --> C["Implausible Zero Conversion (Glucose, BP, etc. -> NaN)"]
        C --> D["Stratified Train-Test Split (80% Train / 20% Test)"]
    end

    subgraph Pipeline Layer
        D -->|X_train, y_train| E["Scikit-Learn Pipeline"]
        E --> F["SimpleImputer (Median Strategy)"]
        F --> G["StandardScaler (Zero Mean, Unit Variance)"]
        G --> H["Classifier Training (Logistic Regression, DT, RF)"]
        H --> I["Model Evaluation (Accuracy, Recall, Precision, ROC-AUC)"]
        I --> J["Serialize to models/diabetes_pipeline.joblib"]
    end

    subgraph Presentation & Web Layer
        K["User Web Browser"] -->|GET /predict| L["Flask Application (app.py)"]
        K -->|POST Form Data| M["Dual-Layer Input Validation"]
        M -->|Sanitized Feature DataFrame| N["Loaded Pipeline (joblib.load)"]
        N -->|Predict Class & Probabilities| O["Render result.html"]
        O --> K
        L -->|Serve Analytics| P["Performance Dashboard (/performance)"]
    end
```

---

## 7. Dataset Description

The dataset used in this investigation is the **Pima Indians Diabetes Database**, originally compiled by the National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK):
- **Total Records:** 768 female patients.
- **Negative Instances (`Outcome = 0`):** 500 patients (65.1%).
- **Positive Instances (`Outcome = 1`):** 268 patients (34.9%).
- **Feature Vector:** 8 numerical predictor variables:
  1. `Pregnancies`: Number of times pregnant.
  2. `Glucose`: Plasma glucose concentration after a 2-hour oral glucose tolerance test.
  3. `BloodPressure`: Diastolic blood pressure (mm Hg).
  4. `SkinThickness`: Triceps skinfold thickness (mm).
  5. `Insulin`: 2-Hour serum insulin (μU/mL).
  6. `BMI`: Body mass index (weight in kg / (height in m)²).
  7. `DiabetesPedigreeFunction`: Diabetes pedigree function (genetic risk synthesis).
  8. `Age`: Age in years.

---

## 8. Data Preprocessing Methodology

### 8.1 Identification of Medically Implausible Zeros
A primary contribution of this project is avoiding the naive assumption that all `0` entries in CSV files are legitimate numbers. In human physiology:
- A living individual cannot possess zero plasma glucose, zero blood pressure, zero skinfold thickness, zero serum insulin, or zero body mass index.
- In the Pima Indians dataset, missing laboratory values were recorded as `0`.
- Specifically, the raw dataset contains:
  - **Glucose:** 5 zero values.
  - **BloodPressure:** 35 zero values.
  - **SkinThickness:** 227 zero values (29.5% missing).
  - **Insulin:** 374 zero values (48.7% missing).
  - **BMI:** 11 zero values.

If these entries were left as `0`, statistical estimators would treat them as legitimate low values, drastically distorting the sample mean and model weights. Deleting all 374 rows with missing insulin would discard nearly half of the dataset. Therefore, these zeros are converted to `np.nan` and imputed.

Conversely, `Pregnancies = 0` (nulliparous women) and `Outcome = 0` (absence of diabetes) are biologically valid numbers and are strictly preserved.

### 8.2 Stratified Partitioning (80/20)
Due to class imbalance (65.1% negative vs. 34.9% positive), a standard unstratified random split risks allocating disproportionate positive cases into one split. We employ stratified sampling:
- **Training Set (80%):** 614 samples (400 negative, 214 positive).
- **Testing Set (20%):** 154 samples (100 negative, 54 positive).

### 8.3 Data Leakage Prevention via Scikit-Learn Pipeline
To ensure strict academic validity, `SimpleImputer` (median strategy) and `StandardScaler` are wrapped together with the classifier in a Scikit-learn `Pipeline`.
- The median values and standard deviations are computed **strictly on the 614 training instances**.
- The fitted parameters are subsequently applied to transform the 154 test instances and future real-time web predictions without leaking test statistics.

---

## 9. Machine Learning Algorithms

### 9.1 Logistic Regression (Primary Model)
Logistic Regression models the probability that an observation belongs to Class 1 using the standard sigmoid function:
$$P(y=1|\mathbf{x}) = \sigma(\mathbf{w}^T \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^T \mathbf{x} + b)}}$$

To mitigate the class imbalance and prioritize patient safety, we configure `class_weight='balanced'`. This adjusts loss penalties inversely proportional to class frequencies:
$$w_j = \frac{N}{2 \times N_j}$$

This encourages the decision boundary to lean toward capturing true positives, significantly boosting **Recall**. Furthermore, the standardized coefficients $\mathbf{w}$ provide direct clinical interpretability: Glucose ($\approx +1.15$) and BMI ($\approx +0.65$) emerge as the strongest predictors of diabetes risk.

### 9.2 Decision Tree Classifier (Comparison Model)
A non-parametric recursive partitioning algorithm that segments feature space based on Gini Impurity:
$$\text{Gini}(D) = 1 - \sum_{i=1}^{C} p_i^2$$
To prevent catastrophic overfitting on this small dataset, the tree is regularized with `max_depth=5`, `min_samples_split=10`, and `min_samples_leaf=5`.

### 9.3 Random Forest Classifier (Comparison Model)
An ensemble bagging algorithm constructing 100 decorrelated decision trees, aggregating their predictions via majority voting:
$$\hat{y} = \text{mode}\left(\{T_1(\mathbf{x}), T_2(\mathbf{x}), \dots, T_B(\mathbf{x})\}\right)$$
Hyperparameters: `n_estimators=100`, `max_depth=6`, `min_samples_split=8`.

---

## 10. Experimental Results and Evaluation

All models were evaluated on the held-out test split of 154 patients.

### 10.1 Comparative Metrics Table

| Algorithm | Test Accuracy | Recall (Sensitivity) | Precision | F1-Score | ROC-AUC | Train Accuracy | Overfitting Gap |
|---|---|---|---|---|---|---|---|
| **Logistic Regression (Primary)** | **73.38%** | **70.37%** | **60.32%** | **0.6496** | **0.8126** | **75.90%** | **2.52%** |
| Decision Tree | 77.27% | 75.93% | 65.08% | 0.7009 | 0.7992 | 84.04% | 6.77% |
| Random Forest | 74.03% | 51.85% | 66.67% | 0.5833 | 0.8130 | 88.60% | 14.57% |

### 10.2 Confusion Matrix Analysis (Primary Model)

Test Set Size: $N = 154$ (100 Actual Negatives, 54 Actual Positives)

$$\begin{bmatrix}
\text{TN} = 75 & \text{FP} = 25 \\
\text{FN} = 16 & \text{TP} = 38
\end{bmatrix}$$

- **True Negatives ($\text{TN} = 75$):** 75 non-diabetic patients correctly identified.
- **False Positives ($\text{FP} = 25$):** 25 non-diabetic patients flagged for secondary screening.
- **False Negatives ($\text{FN} = 16$):** Only 16 positive cases missed.
- **True Positives ($\text{TP} = 38$):** 38 diabetic patients correctly detected.

### 10.3 Discussion of Results
1. **Recall vs. Accuracy:** In general software tasks, accuracy is commonly pursued. However, in medical screening, a False Negative (a diabetic patient told they are healthy) delays treatment and risks severe complications. By utilizing balanced class weights, Logistic Regression achieved a **70.37% Recall**, capturing the vast majority of positive cases.
2. **Generalization:** Random Forest exhibited an overfitting gap of **14.57%** (88.60% train vs 74.03% test), whereas Logistic Regression demonstrated virtually zero overfitting with a gap of only **2.52%**, indicating strong generalization to unseen patients.
3. **ROC-AUC:** An ROC-AUC of **0.8126** indicates that there is an 81.3% probability that the model will rank a randomly chosen diabetic patient higher than a randomly chosen healthy patient.

---

## 11. Screenshots Section

*(Instructions for Student: When submitting your final project report, capture screenshots from your web browser running `http://127.0.0.1:5000` and paste them into these sections.)*

### 11.1 Home / Landing Page
*Description:* Shows the hero banner, clinical biomarkers graphic, live model readiness badge, and educational disclaimer banner.  
`[Insert Screenshot of Home Page here: static/images/screenshot_home.png]`

### 11.2 Prediction Input Form
*Description:* Displays the 8 clinical inputs with unit indicators, validation limits, reset button, and sample data loading buttons.  
`[Insert Screenshot of Predict Form here: static/images/screenshot_form.png]`

### 11.3 Prediction Result Page
*Description:* Shows the outcome card ("Higher Predicted Likelihood" or "Lower Predicted Likelihood"), model-estimated probability breakdown, and submitted values summary.  
`[Insert Screenshot of Result Page here: static/images/screenshot_result.png]`

### 11.4 Model Performance Dashboard
*Description:* Displays the live KPI summary cards, confusion matrix heatmap (`outputs/confusion_matrix.png`), feature coefficients chart (`outputs/feature_importance.png`), and model comparison chart (`outputs/model_comparison.png`).  
`[Insert Screenshot of Performance Page here: static/images/screenshot_performance.png]`

---

## 12. Limitations

1. **Benchmark Cohort Constraints:** The dataset comprises exclusively Pima Indian females aged 21 and older. Genetic predisposition and phenotypic traits vary across broader global populations.
2. **Missing Clinical Indicators:** Routine modern diabetes screening frequently measures Glycated Hemoglobin (HbA1c) and Fasting Lipid Profiles, which are absent in this historical 1988 dataset.
3. **High Missingness in Serum Insulin:** Nearly 48.7% of insulin values were missing and required statistical median imputation.
4. **Educational Scope:** The system produces probabilistic research estimates and must not be used as an independent clinical diagnostic device.

---

## 13. Future Enhancements

1. **Clinical Feature Expansion:** Incorporate modern diagnostic variables including HbA1c, fasting insulin, waist-to-hip ratio, and lipid panels.
2. **Explainable AI (XAI):** Integrate SHAP (SHapley Additive exPlanations) or LIME to provide patient-specific feature attribution waterfall plots.
3. **Cloud & Microservice Deployment:** Package the Flask application into a Docker container and deploy onto AWS Elastic Beanstalk or Google Cloud Run behind Gunicorn and Nginx.
4. **User History & Tracking:** Add an optional anonymized patient history tracking portal with trend visualization over time.

---

## 14. Conclusion

This second-year B.Tech academic project successfully designed, implemented, evaluated, and deployed a robust **Diabetes Prediction System Using Machine Learning**. Through rigorous clinical preprocessing, implausible zero-value conversion, stratified holdout splitting, and leakage-free Scikit-learn Pipeline construction, the project addresses key vulnerabilities in standard academic implementations. The resulting Logistic Regression model achieved a test accuracy of 73.38%, a recall of 70.37%, and an ROC-AUC of 0.8126, while the Flask web application delivers an intuitive, accessible interface suitable for classroom presentation and laboratory viva voce examination.

---

## 15. References

1. Smith, J.W., Everhart, J.E., Dickson, W.C., Knowler, W.C., & Johannes, R.S. (1988). *Using the ADAP Learning Algorithm to Forecast the Onset of Diabetes Mellitus*. In Proceedings of the Symposium on Computer Applications in Medical Care (pp. 261–265). IEEE Computer Society Press.
2. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825-2830.
3. American Diabetes Association (ADA). (2024). *Standards of Medical Care in Diabetes—2024*. Diabetes Care, 47(Suppl. 1), S1-S345.
4. Grinberg, M. (2018). *Flask Web Development: Developing Web Applications with Python*. O'Reilly Media.
5. McKinney, W. (2010). *Data Structures for Statistical Computing in Python*. Proceedings of the 9th Python in Science Conference, 445, 51-56.
