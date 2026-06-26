"""
modeling.py
-----------
Train/evaluate the four classifiers requested for the claim-settlement
audit: KNN, Decision Tree, Random Forest, Gradient Boosting.

Design choices (documented so they're auditable, not just asserted):
  * Stratified 75/25 train/test split, fixed random_state for reproducibility.
  * All four models share ONE StandardScaler-transformed feature matrix.
    Scaling is required for KNN; it is harmless for the tree ensembles, so
    using a single shared matrix keeps the comparison apples-to-apples.
  * Each model gets a small, fast GridSearchCV (5-fold, stratified) over a
    handful of hyperparameters — enough to avoid an obviously-bad default,
    not a heavy tuning exercise (the dataset is ~1,800 rows).
  * class_weight="balanced" where supported, since the positive class
    (Repudiated, ~32%) is a minority — otherwise models could look
    artificially accurate by just predicting the majority class.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score,
)

RANDOM_STATE = 42

MODEL_GRIDS = {
    "KNN": (
        KNeighborsClassifier(),
        {"n_neighbors": [5, 7, 9, 11, 15, 21], "weights": ["uniform", "distance"]},
    ),
    "Decision Tree": (
        DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
        {"max_depth": [3, 4, 5, 6, 8, None], "min_samples_leaf": [1, 5, 10, 20]},
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced", n_jobs=-1),
        {"n_estimators": [150, 250], "max_depth": [8, None], "min_samples_leaf": [5]},
    ),
    "Gradient Boosting": (
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {"n_estimators": [100, 150], "learning_rate": [0.1], "max_depth": [2, 3]},
    ),
}


def split_and_scale(X: pd.DataFrame, y: pd.Series, test_size: float = 0.25):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )
    scaler = StandardScaler()
    X_train_s = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
    X_test_s = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)
    return X_train_s, X_test_s, y_train, y_test, scaler


def train_one(name: str, X_train, y_train, cv_folds: int = 5):
    base_model, grid = MODEL_GRIDS[name]
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    gs = GridSearchCV(base_model, grid, cv=cv, scoring="f1", n_jobs=-1)
    gs.fit(X_train, y_train)
    return gs.best_estimator_, gs.best_params_


def evaluate(model, X_train, y_train, X_test, y_test):
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, test_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    total_errors = fp + fn
    total_n = cm.sum()

    proba = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "train_accuracy": accuracy_score(y_train, train_pred),
        "test_accuracy": accuracy_score(y_test, test_pred),
        "precision": precision_score(y_test, test_pred, zero_division=0),
        "recall": recall_score(y_test, test_pred, zero_division=0),
        "f1": f1_score(y_test, test_pred, zero_division=0),
        "train_precision": precision_score(y_train, train_pred, zero_division=0),
        "train_recall": recall_score(y_train, train_pred, zero_division=0),
        "train_f1": f1_score(y_train, train_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, proba) if proba is not None else np.nan,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "fp_pct_of_errors": round(100 * fp / total_errors, 2) if total_errors else 0.0,
        "fn_pct_of_errors": round(100 * fn / total_errors, 2) if total_errors else 0.0,
        "fp_pct_of_total": round(100 * fp / total_n, 2),
        "fn_pct_of_total": round(100 * fn / total_n, 2),
        "total_errors": int(total_errors),
        "total_n": int(total_n),
    }
    return metrics, cm, test_pred


def train_all(X: pd.DataFrame, y: pd.Series, test_size: float = 0.25, cv_folds: int = 5):
    """Trains all four models, returns a results dict keyed by model name:
    {model, best_params, metrics, confusion_matrix, X_test, y_test, test_pred}
    plus the shared (X_train, X_test, y_train, y_test) split."""
    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y, test_size)
    results = {}
    for name in MODEL_GRIDS:
        model, best_params = train_one(name, X_train, y_train, cv_folds)
        metrics, cm, test_pred = evaluate(model, X_train, y_train, X_test, y_test)
        results[name] = {
            "model": model,
            "best_params": best_params,
            "metrics": metrics,
            "confusion_matrix": cm,
            "test_pred": test_pred,
        }
    split = {"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test, "scaler": scaler}
    return results, split


def metrics_table(results: dict) -> pd.DataFrame:
    rows = []
    for name, r in results.items():
        m = r["metrics"]
        rows.append({
            "Model": name,
            "Train Accuracy": m["train_accuracy"],
            "Test Accuracy": m["test_accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1 Score": m["f1"],
            "ROC AUC": m["roc_auc"],
            "FP % of Errors": m["fp_pct_of_errors"],
            "FN % of Errors": m["fn_pct_of_errors"],
        })
    return pd.DataFrame(rows).set_index("Model")


def group_fairness_audit(model, X_test, y_test, group_series: pd.Series):
    """Per-group confusion-matrix-derived error rates for a fitted model's
    test-set predictions — e.g. does the model's False-Positive/False-
    Negative rate differ by PI_GENDER? Returns a tidy DataFrame."""
    pred = model.predict(X_test)
    df = pd.DataFrame({
        "y_true": y_test.values, "y_pred": pred, "group": group_series.loc[X_test.index].values,
    })
    rows = []
    for g, sub in df.groupby("group"):
        if len(sub) < 5:
            continue
        cm = confusion_matrix(sub["y_true"], sub["y_pred"], labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        n_pos = tp + fn  # actually repudiated
        n_neg = tn + fp  # actually approved
        rows.append({
            "group": g, "n": len(sub),
            "fpr_%": round(100 * fp / n_neg, 1) if n_neg else np.nan,
            "fnr_%": round(100 * fn / n_pos, 1) if n_pos else np.nan,
            "accuracy_%": round(100 * (tp + tn) / len(sub), 1),
            "predicted_repudiation_rate_%": round(100 * (tp + fp) / len(sub), 1),
            "actual_repudiation_rate_%": round(100 * n_pos / len(sub), 1),
        })
    return pd.DataFrame(rows)
