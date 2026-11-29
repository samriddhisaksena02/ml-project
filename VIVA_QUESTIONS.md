# College Viva Voce Questions & Answers
## Diabetes Prediction System Using Machine Learning

*Target Audience:* Second-Year B.Tech CSE / AIML Students  
*Subject Area:* Machine Learning, Healthcare Informatics & Web Deployment  

---

### Question 1: What is the primary objective of this project?
**Answer:**  
The objective is to build an end-to-end Machine Learning web application that predicts whether a patient is at a higher or lower likelihood of having diabetes based on 8 routine clinical and physiological measurements (such as glucose, blood pressure, BMI, and age). The project showcases the full data science lifecycle—from dataset cleaning and leakage-free Scikit-learn Pipelines to model evaluation and deployment using Flask.

---

### Question 2: Which dataset was used, and where does it originate from?
**Answer:**  
We used the **Pima Indians Diabetes Database**, originally compiled by the National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK) and widely available on Kaggle. It consists of 768 patient records with 8 predictor features and 1 binary target (`Outcome`). All records are from female patients aged 21 and older of Pima Indian heritage.

---

### Question 3: What is the target variable, and what do its values represent?
**Answer:**  
The target variable is the column named **`Outcome`**:
- `0`: Represents a patient diagnosed as **Non-Diabetic** (Negative class).
- `1`: Represents a patient diagnosed as **Diabetic** (Positive class).
In our dataset of 768 records, 500 instances (65.1%) are `0` and 268 instances (34.9%) are `1`.

---

### Question 4: Is this a supervised or unsupervised machine learning problem? Why?
**Answer:**  
It is a **Supervised Learning** task because our training data includes both input features ($X$) and the known ground-truth outcome label ($y$). The model learns an underlying mapping function $f(X) \approx y$ by minimizing the prediction error on labeled historical cases.

---

### Question 5: Why is this task formulated as classification rather than regression?
**Answer:**  
Classification is used when the target variable is **categorical or discrete**. Here, the target variable is binary ($\{0, 1\}$). If we were predicting a continuous real numerical quantity (such as the exact fasting blood glucose level in mg/dL), it would be a regression problem.

---

### Question 6: What was the critical issue discovered regarding zero values in the dataset?
**Answer:**  
In living human physiology, measurements such as **Glucose**, **BloodPressure**, **SkinThickness**, **Insulin**, and **BMI** cannot be zero. In the Kaggle dataset, missing laboratory readings were recorded as `0`. 
Specifically, there are:
- 5 zeros in Glucose
- 35 zeros in BloodPressure
- 227 zeros in SkinThickness
- 374 zeros in Insulin (nearly 48.7% of the dataset)
- 11 zeros in BMI

Treating these as true zeros would severely skew the model. We convert these implausible zeros into `NaN` so they can be properly imputed.

---

### Question 7: Why were zeros in the `Pregnancies` column left untouched?
**Answer:**  
Because having 0 pregnancies is completely biologically valid (it represents a woman who has never been pregnant). Therefore, `Pregnancies = 0` was preserved as legitimate data, while zeros in Glucose or Blood Pressure were treated as missing.

---

### Question 8: Why didn't you just delete the rows with missing/zero values?
**Answer:**  
If we dropped every row containing a zero in Insulin or Skinfold Thickness, we would have discarded nearly **half of our dataset** (374 out of 768 rows). Dropping that much data leads to severe sample size reduction, loss of statistical power, and potential survivorship bias. Imputation using the **median** preserves the full sample size without introducing extreme outliers.

---

### Question 9: Why did you use median imputation instead of mean imputation?
**Answer:**  
The **mean** is sensitive to extreme clinical outliers (e.g., a few patients with very high insulin readings of 800 μU/mL pull the mean upwards). The **median** represents the 50th percentile and is robust against skewed distributions and outliers, making it a safer clinical imputation statistic.

---

### Question 10: What is Data Leakage, and how did your project prevent it?
**Answer:**  
Data leakage occurs when information from outside the training dataset (such as test set statistics) is inadvertently used to train the model, resulting in overly optimistic evaluation scores that fail in production.  
**How we prevented it:**  
We used a **Scikit-learn `Pipeline`**. The `SimpleImputer` and `StandardScaler` are fitted **only on `X_train`**. The test data `X_test` is transformed using the training medians and training standard deviations, guaranteeing that no test knowledge leaks into the training process.

---

### Question 11: Why is Feature Scaling necessary, and which scaler did you use?
**Answer:**  
We used `StandardScaler`, which standardizes features to have zero mean and unit variance ($z = (x - \mu) / \sigma$).  
**Why it is needed:**  
In our dataset, `Insulin` ranges from 15 to 846, while `DiabetesPedigreeFunction` ranges from 0.08 to 2.4. Without scaling, distance-based and gradient-based algorithms (like Logistic Regression) would assign artificially large weights to features with large numerical magnitudes simply because of their measurement scale.

---

### Question 12: What is a Train-Test Split, and why did you use 80/20?
**Answer:**  
A train-test split separates the dataset into two disjoint sets:
- **Training Set (80% / 614 rows):** Used to fit model parameters and learn patterns.
- **Testing Set (20% / 154 rows):** Held out as completely unseen data to evaluate real-world generalization performance.
An 80/20 split is an industry and academic standard that balances having sufficient data to train effectively while keeping enough test cases for statistically reliable evaluation.

---

### Question 13: What is Stratification (`stratify=y`), and why is it essential here?
**Answer:**  
Stratification ensures that the train and test subsets contain the **exact same percentage of positive and negative classes** as the original dataset. Since our original dataset is imbalanced (65.1% Class 0 and 34.9% Class 1), random splitting might accidentally place too few positive cases in the test set. Stratification guarantees that exactly 34.9% of both the training set (214/614) and the test set (54/154) are diabetic.

---

### Question 14: How does Logistic Regression work?
**Answer:**  
Logistic Regression computes a weighted linear combination of input features:
$$z = w_0 + w_1 x_1 + w_2 x_2 + \dots + w_n x_n$$
It then passes $z$ through the non-linear **Sigmoid function**:
$$\sigma(z) = \frac{1}{1 + e^{-z}}$$
This squashes the output into an estimated probability between 0 and 1. If $P \ge 0.5$, the model predicts Class 1; otherwise, it predicts Class 0.

---

### Question 15: How do Decision Trees make predictions?
**Answer:**  
A Decision Tree splits data recursively into subsets based on feature threshold questions (e.g., *Is Glucose > 127.5?*). At each node, it selects the feature and threshold that maximizes the reduction in **Gini Impurity** or Entropy. To prevent overfitting on small datasets, we regularized the tree by capping its maximum depth (`max_depth=5`).

---

### Question 16: What is Random Forest, and why is it called an ensemble method?
**Answer:**  
Random Forest is a **bagging ensemble method** that trains multiple independent decision trees (100 trees in our project) on random bootstrap samples of the data with random feature subsets. The final prediction is determined by a **majority vote** across all individual trees. Ensembling reduces variance and lowers the risk of overfitting compared to a single unconstrained decision tree.

---

### Question 17: Which model was selected as the primary model, and why?
**Answer:**  
We selected **Logistic Regression with balanced class weighting** as the primary model.  
**Viva Justification:**  
1. **High Recall (70.37%):** Minimizes dangerous False Negatives in medical screening.
2. **Strong ROC-AUC (0.8126):** Excellent discriminatory ability across probability thresholds.
3. **Low Overfitting Gap (2.52%):** Train accuracy is 75.90% and test accuracy is 73.38%, proving excellent generalization.
4. **Interpretability:** Its standardized coefficients clearly explain which features (Glucose and BMI) drive the prediction, which is essential for medical trust.

---

### Question 18: What is Overfitting, and how can an examiner spot it?
**Answer:**  
Overfitting occurs when a model memorizes the noise and specifics of the training data instead of learning generalizable patterns.  
**How to spot it:**  
Look at the **gap between training accuracy and test accuracy**. If a model gets 98% training accuracy but only 70% test accuracy (a large gap), it is severely overfitting. In our project, Logistic Regression had a tiny gap of 2.52%, proving high stability.

---

### Question 19: Explain the Confusion Matrix components in this project.
**Answer:**  
On our 154-patient test set:
- **True Negative (TN = 75):** Non-diabetic patients correctly predicted as non-diabetic.
- **False Positive (FP = 25):** Non-diabetic patients incorrectly flagged as diabetic (Type I Error).
- **False Negative (FN = 16):** Diabetic patients incorrectly predicted as non-diabetic (Type II Error).
- **True Positive (TP = 38):** Diabetic patients correctly identified as diabetic.

---

### Question 20: Why is Recall more important than Accuracy in diabetes prediction?
**Answer:**  
In medical screening, the cost of errors is asymmetric:
- A **False Positive (FP)** means a healthy person is recommended for a secondary laboratory checkup (inconvenient, but harmless).
- A **False Negative (FN)** means a person with diabetes is told they are healthy. They will not seek treatment, potentially leading to irreversible kidney damage, vision loss, or cardiovascular crisis.  
**Recall** measures $\frac{\text{TP}}{\text{TP} + \text{FN}}$. Maximizing recall directly minimizes dangerous False Negatives.

---

### Question 21: What is Precision, and how does it differ from Recall?
**Answer:**  
- **Precision:** $\frac{\text{TP}}{\text{TP} + \text{FP}}$ — Out of all patients the model *claimed* were diabetic, what percentage actually had diabetes? (Measures trust in positive alerts).
- **Recall:** $\frac{\text{TP}}{\text{TP} + \text{FN}}$ — Out of all patients who *actually had* diabetes, what percentage did the model catch? (Measures coverage).

---

### Question 22: What is the F1-Score?
**Answer:**  
The F1-Score is the **harmonic mean of Precision and Recall**:
$$\text{F1} = 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$
We use the harmonic mean rather than arithmetic mean because if either precision or recall is very low, the F1-score drops sharply. It provides a single balanced metric under class imbalance. In our model, F1 is **0.6496**.

---

### Question 23: What is the ROC curve and ROC-AUC score?
**Answer:**  
- **ROC (Receiver Operating Characteristic):** A plot of True Positive Rate (Recall) vs. False Positive Rate ($1 - \text{Specificity}$) across all classification thresholds from 0.0 to 1.0.
- **ROC-AUC (Area Under the Curve):** Measures the aggregate discriminatory ability. An AUC of 0.5 represents random guessing, while 1.0 represents perfect separation. Our model achieved **0.8126**, indicating that in 81.3% of random pairs, the diabetic patient receives a higher estimated probability than the healthy patient.

---

### Question 24: How is the model saved and loaded in Flask?
**Answer:**  
We serialize the entire fitted Scikit-learn Pipeline (including imputer, scaler, and model) into a single binary file `models/diabetes_pipeline.joblib` using the `joblib.dump()` function.  
In `app.py`, we load it into memory using `joblib.load()` once when the application starts. When a user submits the web form, the input is converted into a Pandas DataFrame and passed directly to `pipeline.predict()`, ensuring the exact same scaling and imputation parameters are applied.

---

### Question 25: What web framework is used, and what are its key components?
**Answer:**  
We used **Flask**, a lightweight Python WSGI web microframework.  
Key components:
1. **Routing (`@app.route`):** Handles HTTP GET and POST requests for `/`, `/predict`, `/about`, and `/performance`.
2. **Jinja2 Templates:** Dynamic HTML rendering using template inheritance (`base.html`).
3. **Session Flashes:** Displays temporary feedback and validation alerts.
4. **Static Directory:** Delivers custom CSS stylesheets and client-side JavaScript.

---

### Question 26: How does the application handle invalid or malicious inputs?
**Answer:**  
We implement strict **dual-layer input validation**:
- **Client-Side (HTML5 & JS):** Prevents empty submissions and checks basic bounds before sending.
- **Server-Side (`app.py`):** Never trusts the client alone. It validates that all 8 fields are present, verifies they can be cast to finite numbers, explicitly rejects non-finite strings like `'NaN'` or `'Infinity'`, and enforces physiological boundaries (e.g., Glucose between 40 and 300 mg/dL). If validation fails, it returns an HTTP 400 with field-specific guidance and preserves entered values.

---

### Question 27: What are the main limitations of this academic system?
**Answer:**  
1. **Demographic Bias:** The dataset is restricted to adult Pima Indian females; risk patterns might differ in diverse ethnic groups, males, or children.
2. **Lack of Key Modern Markers:** Modern clinical diagnostics rely on **HbA1c** (glycated hemoglobin), which is not present in this historical dataset.
3. **Dataset Size:** 768 samples is relatively small for deep learning or high-capacity models.
4. **Not a Diagnostic Tool:** The project is an academic educational model and is explicitly disclaimed as not being a certified medical device.

---

### Question 28: If you had 6 more months, how would you enhance this project?
**Answer:**  
1. **Explainable AI (XAI):** Integrate SHAP (SHapley Additive exPlanations) to show each patient exactly which biomarkers increased or decreased their individual risk.
2. **Modern Clinical Data:** Collect or augment with multi-hospital datasets containing HbA1c, lipid profiles, and lifestyle factors.
3. **Microservice Deployment:** Containerize the app with Docker and deploy to AWS / GCP using Gunicorn and Nginx for production scalability.
4. **User Tracking:** Add optional patient profile history to monitor glucose and BMI trends over time.
