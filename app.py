"""Loan approval web app: accounts, predictions and the analysis dashboard."""

import csv
import json
import os
import secrets
from functools import wraps
from pathlib import Path

from flask import (Flask, flash, jsonify, redirect, render_template, request,
                   session, url_for)
from flask_sqlalchemy import SQLAlchemy
from flask_wtf.csrf import CSRFError, CSRFProtect
from sqlalchemy.exc import IntegrityError
from werkzeug.security import check_password_hash, generate_password_hash

from loan_approval.features import CATEGORIES, FEATURES, LABELS, encode_application
from loan_approval.forest import RandomForest

ROOT = Path(__file__).resolve().parent
FOREST, _ = RandomForest.load(ROOT / "models" / "forest.json")
METRICS = json.loads((ROOT / "models" / "metrics.json").read_text())

# Units follow the training data: monthly incomes, loan amount in thousands,
# term in months. Limits sit just outside the range the model was trained on.
NUMBER_LIMITS = {
    "ApplicantIncome": (0, 100_000),
    "CoapplicantIncome": (0, 50_000),
    "LoanAmount": (1, 1_000),
    "Loan_Amount_Term": (6, 480),
}
MIN_PASSWORD = 8

# Checked when a username does not exist, so that a login attempt takes the
# same time either way and does not reveal which usernames are registered.
DUMMY_HASH = generate_password_hash(secrets.token_hex())

db = SQLAlchemy()
csrf = CSRFProtect()


class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(255), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)


def load_applications():
    with open(ROOT / "Jupyter_Notebooks" / "train_data.csv", newline="") as f:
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
    base, contributions = FOREST.explain(row)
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


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Sign in to make a prediction.", "error")
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


def start_session(user):
    session.clear()
    session["user_id"] = user.id
    session["username"] = user.username


def create_app(config=None):
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=os.environ.get("SECRET_KEY"),
        SQLALCHEMY_DATABASE_URI=os.environ.get("DATABASE_URL", "sqlite:///loan_app.db"),
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("SESSION_COOKIE_SECURE") == "1",
    )
    app.config.update(config or {})
    if not app.config["SECRET_KEY"]:
        app.logger.warning("SECRET_KEY is not set. Using a temporary one: everyone "
                           "is signed out when the app restarts.")
        app.config["SECRET_KEY"] = secrets.token_hex(32)

    db.init_app(app)
    csrf.init_app(app)
    with app.app_context():
        db.create_all()

    @app.errorhandler(CSRFError)
    def csrf_failed(error):
        flash("That page had expired. Please try again.", "error")
        return redirect(url_for("login"))

    @app.get("/")
    def home():
        return render_template("index.html", metrics=METRICS)

    @app.route("/signup", methods=["GET", "POST"])
    def signup():
        if request.method == "GET":
            return render_template("login.html", mode="signup")

        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        if not username or len(username) > 80 or "@" not in email or len(email) > 255:
            error = "Enter a username and a valid email address."
        elif len(password) < MIN_PASSWORD:
            error = f"Use a password of at least {MIN_PASSWORD} characters."
        else:
            user = User(username=username, email=email,
                        password_hash=generate_password_hash(password))
            db.session.add(user)
            try:
                db.session.commit()
            except IntegrityError:
                db.session.rollback()
                error = "That username or email is already registered."
            else:
                start_session(user)
                return redirect(url_for("predict"))
        return render_template("login.html", mode="signup", error=error,
                               username=username, email=email), 400

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "GET":
            return render_template("login.html", mode="login")

        username = request.form.get("username", "").strip()
        user = User.query.filter_by(username=username).first()
        stored = user.password_hash if user else DUMMY_HASH
        matches = check_password_hash(stored, request.form.get("password", ""))
        if user and matches:
            start_session(user)
            return redirect(url_for("predict"))
        return render_template("login.html", mode="login", username=username,
                               error="Wrong username or password."), 401

    @app.post("/logout")
    def logout():
        session.clear()
        return redirect(url_for("home"))

    @app.route("/predict", methods=["GET", "POST"])
    @login_required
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

    return app


app = create_app()

if __name__ == "__main__":
    app.run()
