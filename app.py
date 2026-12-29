"""Loan approval web app: predictions and the analysis dashboard."""

import csv
import json
import pickle
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from loan_approval.explain import describe_forest, explain
from loan_approval.features import CATEGORIES, FEATURES, LABELS, encode_application

ROOT = Path(__file__).resolve().parent
# A scikit-learn random forest, written by loan_approval/train.py.
FOREST = pickle.loads((ROOT / "models" / "forest.pickle").read_bytes())
METRICS = json.loads((ROOT / "models" / "metrics.json").read_text())
FOREST_DATA = describe_forest(FOREST)

# Units follow the training data: monthly incomes, loan amount in thousands,
# term in months. Limits sit just outside the range the model was trained on.
NUMBER_LIMITS = {
    "ApplicantIncome": (0, 100_000),
    "CoapplicantIncome": (0, 50_000),
    "LoanAmount": (1, 1_000),
    "Loan_Amount_Term": (6, 480),
}


def load_applications():
    with open(ROOT / "data" / "train_data.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    numeric = {*NUMBER_LIMITS, "Credit_History"}
    return [
        {
            name: None if row[name] == ""
            else float(row[name]) if name in numeric else row[name]
            for name in [*FEATURES, "Loan_Status"]
        }
        for row in rows
    ]


APPLICATIONS = load_applications()


def parse_application(form):
    """Return (application, errors). The application is complete if errors is empty."""
    application, errors = {}, []
    for name in FEATURES:
        raw = form.get(name, "").strip()
        if name in CATEGORIES:
            if raw in CATEGORIES[name]:
                application[name] = raw
            else:
                errors.append(f"Choose an option for {LABELS[name].lower()}.")
        elif name == "Credit_History":
            if raw in ("0", "1"):
                application[name] = int(raw)
            else:
                errors.append("Choose an option for credit history.")
        else:
            low, high = NUMBER_LIMITS[name]
            try:
                value = float(raw)
            except ValueError:
                value = None
            if value is not None and low <= value <= high:  # also rejects NaN
                application[name] = value
            else:
                errors.append(f"{LABELS[name]} must be between {low:,} and {high:,}.")
    return application, errors


def assess(application):
    row = encode_application(application)
    base, contributions = explain(FOREST, row)
    probability = float(base + contributions.sum())
    reasons = [
        {"label": LABELS[name], "points": round(100 * float(amount), 1) + 0.0}  # + 0.0 turns -0.0 into 0.0
        for name, amount in zip(FEATURES, contributions)
    ]
    reasons.sort(key=lambda r: -abs(r["points"]))
    return {
        "approved": probability >= 0.5,
        "percent": round(100 * probability),
        "base_percent": round(100 * base),
        "reasons": reasons,
    }


app = Flask(__name__)


@app.get("/")
def home():
    return render_template("index.html", metrics=METRICS)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    result, errors = None, []
    if request.method == "POST":
        application, errors = parse_application(request.form)
        if not errors:
            result = assess(application)
    page = render_template(
        "predict.html", form=request.form, result=result, errors=errors,
        categories=CATEGORIES, labels=LABELS, limits=NUMBER_LIMITS)
    return page, 400 if errors else 200


@app.get("/dashboard")
def dashboard():
    return render_template("dashboard.html", metrics=METRICS)


@app.get("/how-it-works")
def how_it_works():
    return render_template("how_it_works.html", metrics=METRICS, categories=CATEGORIES,
                           labels=LABELS, limits=NUMBER_LIMITS)


@app.get("/api/forest")
def forest():
    return jsonify(FOREST_DATA)


@app.get("/api/applications")
def applications():
    return jsonify(APPLICATIONS)


# The original SweetViz reports.
@app.get("/report")
def report():
    return render_template("report.html")


@app.get("/jointreport")
def jointreport():
    return render_template("jointreport.html")


if __name__ == "__main__":
    app.run()
