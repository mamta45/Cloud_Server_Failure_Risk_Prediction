"""Trains the models exactly like the notebook and saves the best one.

Run manually:  python train_model.py
(app.py also runs it automatically if no saved model is found.)
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, make_scorer, recall_score)
from sklearn.model_selection import (GroupShuffleSplit, StratifiedGroupKFold,
                                     cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = "Failure_Prediction.csv"
MODEL_PATH = "model.joblib"
METRICS_PATH = "metrics.json"
RANDOM_STATE = 42
RISK_ORDER = ["Low", "Medium", "High"]
RISK_MAP = {"Low": 0, "Medium": 1, "High": 2}


def train(verbose=True):
    df = pd.read_csv(DATA_PATH)
    groups = df["node_id"]
    X = df.drop(columns=["node_id", "failure_risk"])
    y = df["failure_risk"].map(RISK_MAP).astype(int)

    # Split by server so test servers are never seen in training
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]

    # Scaler + model are bundled in one Pipeline (scaler learns from training data only)
    def make(model):
        return Pipeline([("scaler", StandardScaler()), ("model", model)])

    models = {
        "Logistic Regression": make(LogisticRegression(max_iter=1000)),
        "Decision Tree": make(DecisionTreeClassifier(random_state=RANDOM_STATE)),
        "Random Forest": make(RandomForestClassifier(random_state=RANDOM_STATE)),
        "Gradient Boosting": make(GradientBoostingClassifier(random_state=RANDOM_STATE)),
    }

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "f1": "f1_weighted",
        "high_risk_recall": make_scorer(recall_score, labels=[2], average="macro", zero_division=0),
    }

    rows = []
    for name, model in models.items():
        start = time.time()
        s = cross_validate(model, X_train, y_train, groups=groups_train,
                           cv=cv, scoring=scoring, n_jobs=-1)
        rows.append({
            "Model": name,
            "Accuracy": round(float(s["test_accuracy"].mean()), 4),
            "F1 Score": round(float(s["test_f1"].mean()), 4),
            "High Risk Recall": round(float(s["test_high_risk_recall"].mean()), 4),
        })
        if verbose:
            print(f"{name:<22} done in {time.time() - start:.1f} s")

    best_name = max(rows, key=lambda r: r["F1 Score"])["Model"]
    best = models[best_name]
    best.fit(X_train, y_train)
    y_pred = best.predict(X_test)

    est = best.named_steps["model"]
    if hasattr(est, "feature_importances_"):
        imp = est.feature_importances_
    else:
        imp = np.abs(est.coef_).mean(axis=0)

    metrics = {
        "best_model": best_name,
        "cv_results": rows,
        "train_accuracy": round(float(best.score(X_train, y_train)), 4),
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "report": classification_report(y_test, y_pred, target_names=RISK_ORDER,
                                        output_dict=True, digits=3),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "feature_importance": dict(zip(X.columns, [float(v) for v in imp])),
        "features": list(X.columns),
    }

    joblib.dump(best, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    if verbose:
        print(f"Best model: {best_name} | test accuracy: {metrics['test_accuracy']}")
    return best, metrics


if __name__ == "__main__":
    train()
