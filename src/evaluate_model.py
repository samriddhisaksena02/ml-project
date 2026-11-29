"""
Model Evaluation and Metrics Module
Diabetes Prediction System Using Machine Learning

Calculates comprehensive evaluation metrics:
- Accuracy, Precision, Recall, F1-Score, ROC-AUC
- Confusion Matrix with True Negatives, False Positives, False Negatives, True Positives
- Plots and saves:
  1. Confusion Matrix Heatmap (outputs/confusion_matrix.png)
  2. Multi-Model Comparison Bar Chart (outputs/model_comparison.png)
  3. Feature Importance / Coefficients Bar Chart (outputs/feature_importance.png)
- Exports metrics to JSON (outputs/metrics.json) for the Flask performance dashboard.
"""

import os
import json
import logging
from typing import Dict, Any, List
import numpy as np
import pandas as pd
import matplotlib
# Use Agg backend for headless / server image generation
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def compute_metrics(
    model_name: str,
    pipeline: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> Dict[str, Any]:
    """
    Compute rigorous classification metrics for a trained pipeline.

    Calculates:
    - Test Accuracy, Precision, Recall, F1-Score, ROC-AUC
    - Train Accuracy (to evaluate overfitting / variance)
    - Confusion Matrix values: TN, FP, FN, TP
    - Full classification report text
    """
    # Predict on test set
    y_pred = pipeline.predict(X_test)
    if hasattr(pipeline, "predict_proba"):
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        roc_auc = float(roc_auc_score(y_test, y_proba))
    else:
        y_proba = None
        roc_auc = None

    # Predict on train set for overfitting diagnosis
    y_train_pred = pipeline.predict(X_train)
    train_acc = float(accuracy_score(y_train, y_train_pred))
    test_acc = float(accuracy_score(y_test, y_pred))

    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    report = classification_report(
        y_test,
        y_pred,
        target_names=["Non-Diabetic (0)", "Diabetic (1)"],
        output_dict=True
    )

    metrics = {
        "model_name": model_name,
        "train_accuracy": round(train_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "matrix": cm.tolist()
        },
        "overfitting_gap": round(train_acc - test_acc, 4),
        "classification_report": report
    }

    logger.info(
        f"[{model_name}] Test Acc: {test_acc:.4f} | Recall: {rec:.4f} | "
        f"Precision: {prec:.4f} | F1: {f1:.4f} | ROC-AUC: {roc_auc:.4f}"
    )
    return metrics


def plot_confusion_matrix(
    cm: List[List[int]],
    model_name: str,
    output_path: str = "outputs/confusion_matrix.png"
) -> None:
    """
    Generate and save a publication-quality confusion matrix heatmap.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cm_array = np.array(cm)

    plt.figure(figsize=(6, 5))
    sns.set_theme(style="white")

    # Annotate with both count and meaning
    group_names = ["True Neg (TN)", "False Pos (FP)", "False Neg (FN)", "True Pos (TP)"]
    group_counts = [f"{value}" for value in cm_array.flatten()]
    labels = [f"{v1}\n{v2}" for v1, v2 in zip(group_names, group_counts)]
    labels = np.asarray(labels).reshape(2, 2)

    ax = sns.heatmap(
        cm_array,
        annot=labels,
        fmt="",
        cmap="Blues",
        cbar=True,
        linewidths=1.5,
        linecolor="#e2e8f0",
        xticklabels=["Predicted No (0)", "Predicted Yes (1)"],
        yticklabels=["Actual No (0)", "Actual Yes (1)"],
        annot_kws={"size": 11, "weight": "bold"}
    )

    plt.title(f"Confusion Matrix: {model_name}\n(Test Set Evaluation)", fontsize=13, pad=15, weight="bold")
    plt.xlabel("Predicted Label", fontsize=11, labelpad=10)
    plt.ylabel("True Label", fontsize=11, labelpad=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    logger.info(f"Saved confusion matrix chart to {output_path}")


def plot_model_comparison(
    models_metrics: Dict[str, Dict[str, Any]],
    output_path: str = "outputs/model_comparison.png"
) -> None:
    """
    Generate a grouped bar chart comparing Accuracy, Precision, Recall, F1, and ROC-AUC
    across Logistic Regression, Decision Tree, and Random Forest.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    model_names = list(models_metrics.keys())
    metric_keys = ["test_accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_labels = ["Accuracy", "Precision", "Recall (Sensitivity)", "F1-Score", "ROC-AUC"]

    data = {label: [models_metrics[m][k] for m in model_names] for k, label in zip(metric_keys, metric_labels)}
    df_plot = pd.DataFrame(data, index=model_names)

    plt.figure(figsize=(10, 6))
    ax = df_plot.plot(
        kind="bar",
        figsize=(11, 6),
        colormap="tab10",
        width=0.8,
        edgecolor="black",
        linewidth=0.5
    )

    plt.title("Model Comparison on Test Dataset", fontsize=14, pad=15, weight="bold")
    plt.ylabel("Score (0.0 to 1.0)", fontsize=12)
    plt.xlabel("Machine Learning Algorithm", fontsize=12)
    plt.ylim(0, 1.08)
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.legend(loc="lower right", framealpha=0.9)
    plt.xticks(rotation=0, fontsize=11, weight="bold")

    # Add data labels on bars
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", padding=3, fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    logger.info(f"Saved model comparison chart to {output_path}")


def plot_feature_importance(
    pipeline: Any,
    feature_names: List[str],
    model_name: str,
    output_path: str = "outputs/feature_importance.png"
) -> None:
    """
    Generate a bar chart of feature importances or model coefficients.
    For Logistic Regression: standardized coefficients (log-odds impact).
    For Tree-based models: Gini feature importance.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    classifier = pipeline.named_steps["classifier"]

    if hasattr(classifier, "coef_"):
        # Linear model coefficients
        importances = classifier.coef_[0]
        ylabel = "Standardized Coefficient (Log-Odds Impact)"
        title = f"Feature Coefficients: {model_name}"
    elif hasattr(classifier, "feature_importances_"):
        # Tree model Gini importances
        importances = classifier.feature_importances_
        ylabel = "Relative Gini Importance"
        title = f"Feature Importance: {model_name}"
    else:
        logger.warning(f"Model {model_name} does not expose coefficients or feature_importances_.")
        return

    df_feat = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values(by="Importance", key=abs, ascending=True)

    plt.figure(figsize=(9, 5.5))
    colors = ["#2563eb" if x >= 0 else "#dc2626" for x in df_feat["Importance"]]
    plt.barh(df_feat["Feature"], df_feat["Importance"], color=colors, edgecolor="black", linewidth=0.5)

    plt.title(title, fontsize=13, pad=15, weight="bold")
    plt.xlabel(ylabel, fontsize=11)
    plt.axvline(0, color="black", linestyle="--", linewidth=0.8)
    plt.grid(axis="x", linestyle="--", alpha=0.5)

    for i, v in enumerate(df_feat["Importance"]):
        plt.text(
            v + (0.02 if v >= 0 else -0.06),
            i,
            f"{v:.3f}",
            va="center",
            fontsize=9,
            weight="bold"
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    logger.info(f"Saved feature importance chart to {output_path}")


def save_metrics_to_json(
    metrics_data: Dict[str, Any],
    output_path: str = "outputs/metrics.json"
) -> None:
    """
    Persist all evaluation metrics to JSON for dynamic rendering in Flask.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(metrics_data, f, indent=4)
    logger.info(f"Saved evaluation metrics JSON to {output_path}")
