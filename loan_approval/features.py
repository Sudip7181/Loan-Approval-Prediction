"""Turn a loan application into the 11 numbers the model reads.

Training and the web app both use this module, so they cannot drift apart.
"""

from __future__ import annotations

import numpy as np

CATEGORIES = {
    "Gender": {"Female": 0, "Male": 1},
    "Married": {"No": 0, "Yes": 1},
    "Dependents": {"0": 0, "1": 1, "2": 2, "3+": 3},
    "Education": {"Not Graduate": 0, "Graduate": 1},
    "Self_Employed": {"No": 0, "Yes": 1},
    "Property_Area": {"Rural": 0, "Semiurban": 1, "Urban": 2},
}

FEATURES = [
    "Gender", "Married", "Dependents", "Education", "Self_Employed",
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term",
    "Credit_History", "Property_Area",
]

LABELS = {
    "Gender": "Gender",
    "Married": "Marital status",
    "Dependents": "Dependents",
    "Education": "Education",
    "Self_Employed": "Self-employment",
    "ApplicantIncome": "Applicant income",
    "CoapplicantIncome": "Co-applicant income",
    "LoanAmount": "Loan amount",
    "Loan_Amount_Term": "Loan term",
    "Credit_History": "Credit history",
    "Property_Area": "Property area",
}


def encode_frame(df) -> np.ndarray:
    """Encode a DataFrame. Missing values stay NaN."""
    columns = [
        df[name].map(CATEGORIES[name]) if name in CATEGORIES else df[name]
        for name in FEATURES
    ]
    return np.column_stack([np.asarray(c, dtype=float) for c in columns])


def encode_application(application: dict) -> np.ndarray:
    """Encode one complete application, keyed by feature name."""
    return np.array([
        CATEGORIES[name][application[name]] if name in CATEGORIES
        else float(application[name])
        for name in FEATURES
    ], dtype=float)


def fill_values(X) -> np.ndarray:
    """What to replace missing values with: the mode for categories, else the median.

    Compute this on training rows only, so test rows never influence training.
    """
    fills = []
    for i, name in enumerate(FEATURES):
        known = X[~np.isnan(X[:, i]), i]
        if name in CATEGORIES or name == "Credit_History":
            values, counts = np.unique(known, return_counts=True)
            fills.append(values[np.argmax(counts)])
        else:
            fills.append(np.median(known))
    return np.array(fills)


def fill_missing(X, fills) -> np.ndarray:
    return np.where(np.isnan(X), fills, X)
