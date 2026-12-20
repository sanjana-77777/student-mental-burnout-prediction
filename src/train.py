"""
Machine Learning Training & Model Evaluation Pipeline.
Adheres strictly to featurization ordering (train/test split before fitting),
compares multiple models (Logistic Regression, Random Forest, Gradient Boosting),
performs stratified 5-fold cross-validation, and serializes the winning pipeline.
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import load_clean_data

MODEL_DIR = Path("models")
PIPELINE_PATH = MODEL_DIR / "burnout_pipeline.joblib"
METRICS_PATH = MODEL_DIR / "model_metrics.json"

NUMERICAL_FEATURES = [
    "Age",
    "Study_Hours_Per_Day",
    "Sleep_Hours_Per_Day",
    "Academic_Pressure",
    "Financial_Stress",
    "Physical_Activity_Hours_Per_Week",
    "Screen_Time_Hours_Per_Day",
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Academic_Level",
    "Social_Support",
    "Mental_Health_History",
    "Extracurricular_Involvement",
]

TARGET_COLUMN = "Burnout_Risk"
CLASS_ORDER = ["Low", "Medium", "High"]


def build_preprocessor() -> ColumnTransformer:
    """Builds preprocessor with StandardScaler for numerical features and OneHotEncoder for categoricals."""
    numeric_transformer = Pipeline(steps=[
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERICAL_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )
    return preprocessor


def train_and_evaluate_models(random_state: int = 42) -> dict:
    """
    Executes full ML lifecycle:
    1. Loads clean data and splits into train (80%) and test (20%) sets.
    2. Builds end-to-end preprocessing + classifier pipelines.
    3. Evaluates 3 candidate models:
       - Baseline Logistic Regression
       - Random Forest Classifier
       - Gradient Boosting Classifier
    4. Computes 5-fold cross-validation scores on training set.
    5. Evaluates out-of-sample test set performance (Accuracy, Precision, Recall, F1, Confusion Matrix).
    6. Selects top performer and persists pipeline + metrics.
    """
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = load_clean_data()

    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COLUMN]

    # Split dataset BEFORE any preprocessing to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=random_state, stratify=y
    )

    candidate_models = {
        "Logistic Regression (Baseline)": LogisticRegression(max_iter=1000, random_state=random_state),
        "Random Forest Classifier": RandomForestClassifier(n_estimators=150, max_depth=8, random_state=random_state),
        "Gradient Boosting Classifier": GradientBoostingClassifier(n_estimators=120, max_depth=4, learning_rate=0.08, random_state=random_state),
    }

    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    comparison_results = {}
    fitted_pipelines = {}

    best_model_name = None
    best_f1 = -1.0

    print("[ML Pipeline] Starting model training & 5-fold cross-validation...")

    for name, clf in candidate_models.items():
        pipe = Pipeline(steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", clf),
        ])

        # Cross-validation on training data
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv_strategy, scoring="f1_macro")
        
        # Fit on entire training set
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        # Test set evaluation
        y_pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro")
        prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)

        comparison_results[name] = {
            "cv_f1_mean": round(float(np.mean(cv_scores)), 4),
            "cv_f1_std": round(float(np.std(cv_scores)), 4),
            "test_accuracy": round(float(acc), 4),
            "test_f1_macro": round(float(f1_macro), 4),
            "test_precision_macro": round(float(prec_macro), 4),
            "test_recall_macro": round(float(rec_macro), 4),
        }
        print(f" -> {name}: Test Acc = {acc:.4f} | Test F1-Macro = {f1_macro:.4f} | CV F1 = {np.mean(cv_scores):.4f}")

        if f1_macro > best_f1:
            best_f1 = f1_macro
            best_model_name = name

    # Winning model diagnostics
    winning_pipeline = fitted_pipelines[best_model_name]
    y_test_pred = winning_pipeline.predict(X_test)

    cm = confusion_matrix(y_test, y_test_pred, labels=CLASS_ORDER)
    cls_report = classification_report(y_test, y_test_pred, labels=CLASS_ORDER, output_dict=True)

    # Feature importances (if available)
    preprocessor = winning_pipeline.named_steps["preprocessor"]
    cat_feature_names = list(preprocessor.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(CATEGORICAL_FEATURES))
    all_feature_names = NUMERICAL_FEATURES + cat_feature_names

    feature_importances = {}
    classifier = winning_pipeline.named_steps["classifier"]
    if hasattr(classifier, "feature_importances_"):
        raw_imp = classifier.feature_importances_
        # Sort top features
        sorted_indices = np.argsort(raw_imp)[::-1]
        for idx in sorted_indices[:12]:
            feature_importances[all_feature_names[idx]] = round(float(raw_imp[idx]), 4)
    elif hasattr(classifier, "coef_"):
        # For logistic regression, average absolute coef across classes
        avg_coef = np.mean(np.abs(classifier.coef_), axis=0)
        sorted_indices = np.argsort(avg_coef)[::-1]
        for idx in sorted_indices[:12]:
            feature_importances[all_feature_names[idx]] = round(float(avg_coef[idx]), 4)

    metrics_payload = {
        "best_model_name": best_model_name,
        "class_order": CLASS_ORDER,
        "comparison_table": comparison_results,
        "test_accuracy": round(float(accuracy_score(y_test, y_test_pred)), 4),
        "test_f1_macro": round(float(f1_score(y_test, y_test_pred, average="macro")), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": cls_report,
        "feature_importances": feature_importances,
        "n_train_samples": len(X_train),
        "n_test_samples": len(X_test),
        "features": {
            "numerical": NUMERICAL_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
        },
    }

    # Persist model and metrics
    joblib.dump(winning_pipeline, PIPELINE_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"[ML Pipeline] Successfully saved winning model ({best_model_name}) to {PIPELINE_PATH}")
    print(f"[ML Pipeline] Successfully saved metrics report to {METRICS_PATH}")
    return metrics_payload


def load_model_and_metrics():
    """Loads the serialized pipeline and associated evaluation metrics."""
    if not PIPELINE_PATH.exists() or not METRICS_PATH.exists():
        return train_and_evaluate_models(), joblib.load(PIPELINE_PATH)
    
    pipeline = joblib.load(PIPELINE_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return metrics, pipeline
