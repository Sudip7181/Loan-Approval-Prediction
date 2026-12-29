"""Train the forest, measure it honestly, and write the files the app reads.

    python -m loan_approval.train

Settings were chosen by cross-validation on the training rows. The 20% test set
is only used for the final figures.
"""

from __future__ import annotations

import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, encode_frame, fill_missing, fill_values
from .forest import DecisionTree, RandomForest

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "train_data.csv"
MODEL = ROOT / "models" / "forest.pickle"
METRICS = ROOT / "models" / "metrics.json"

CREDIT = FEATURES.index("Credit_History")
SETTINGS = {"max_depth": 8, "min_samples_leaf": 3}
N_TREES = 100
SEED = 42


class AlwaysApprove:
    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        return np.ones(len(X))


class CreditHistoryOnly:
    """Approve exactly when the applicant has a good credit history."""

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        return X[:, CREDIT]


class WithoutGenderOrMarriage:
    """The scikit-learn forest, blind to gender and marital status."""

    keep = [i for i, name in enumerate(FEATURES) if name not in ("Gender", "Married")]

    def fit(self, X, y):
        self.forest = RandomForestClassifier(N_TREES, **SETTINGS, random_state=SEED)
        self.forest.fit(X[:, self.keep], y)
        return self

    def predict_proba(self, X):
        return self.forest.predict_proba(X[:, self.keep])


def make_model(name):
    return {
        "Always approve": AlwaysApprove,
        "Credit history only": CreditHistoryOnly,
        "Decision tree (from scratch)": lambda: DecisionTree(
            max_depth=3, min_samples_leaf=5, rng=SEED),
        "Random forest (from scratch)": lambda: RandomForest(
            N_TREES, **SETTINGS, random_state=SEED),
        "Random forest (scikit-learn)": lambda: RandomForestClassifier(
            N_TREES, **SETTINGS, random_state=SEED),
        "Same forest, no gender or marital status": WithoutGenderOrMarriage,
        "Logistic regression (scikit-learn)": lambda: make_pipeline(
            StandardScaler(), LogisticRegression()),
    }[name]()


APP_MODEL = "Random forest (scikit-learn)"
MODELS = [
    "Always approve", "Credit history only", "Decision tree (from scratch)",
    "Random forest (from scratch)", "Random forest (scikit-learn)",
    "Same forest, no gender or marital status", "Logistic regression (scikit-learn)",
]


def load_data():
    df = pd.read_csv(DATA)
    return df, encode_frame(df), (df["Loan_Status"] == "Y").to_numpy(int)


def split(y):
    return train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)


def fit_and_score(name, X_train, y_train, X_test, y_test) -> list[float]:
    fills = fill_values(X_train)
    model = make_model(name).fit(fill_missing(X_train, fills), y_train)
    p = model.predict_proba(fill_missing(X_test, fills))
    p = p[:, 1] if p.ndim == 2 else p
    predicted = (p >= 0.5).astype(int)
    return [
        accuracy_score(y_test, predicted),
        balanced_accuracy_score(y_test, predicted),
        roc_auc_score(y_test, p),
    ]


def evaluate(name) -> dict:
    _, X, y = load_data()
    train, test = split(y)
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    scores = np.array([
        fit_and_score(name, X[train][a], y[train][a], X[train][b], y[train][b])
        for a, b in folds.split(train, y[train])
    ])
    keys = ("accuracy", "balanced_accuracy", "roc_auc")
    held_out = fit_and_score(name, X[train], y[train], X[test], y[test])
    return {
        "name": name,
        "cv": dict(zip(keys, scores.mean(axis=0).round(4).tolist())),
        "cv_accuracy_std": round(float(scores[:, 0].std()), 4),
        "test": dict(zip(keys, np.round(held_out, 4).tolist())),
    }


def main():
    _, X, y = load_data()
    train, test = split(y)

    # The app ships the very forest that the test figures describe.
    forest = make_model(APP_MODEL)
    forest.fit(fill_missing(X[train], fill_values(X[train])), y[train])
    MODEL.write_bytes(pickle.dumps(forest))

    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(evaluate, MODELS))

    metrics = {"app_model": APP_MODEL, "rows": len(y), "train_rows": len(train), "test_rows": len(test),
               "models": results}
    METRICS.write_text(json.dumps(metrics, indent=2) + "\n")

    print(f"{'':42}{'CV acc':>8}{'CV AUC':>8}{'Test acc':>10}{'Test AUC':>10}")
    for r in results:
        print(f"{r['name']:42}{r['cv']['accuracy']:8.3f}{r['cv']['roc_auc']:8.3f}"
              f"{r['test']['accuracy']:10.3f}{r['test']['roc_auc']:10.3f}")


if __name__ == "__main__":
    main()
