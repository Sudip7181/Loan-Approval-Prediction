# Loan Approval Prediction

[![Tests](https://github.com/Sudip7181/Loan-Approval-Prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/Sudip7181/Loan-Approval-Prediction/actions/workflows/tests.yml)

A web app that analyses 614 past loan applications and predicts whether a new one
would be approved. It uses scikit-learn's random forest, checked against a decision tree
and random forest **written from scratch with NumPy**. Every prediction shows how each
answer affected it.

**[Try the live demo](https://loan-approval-prediction-5b7p.onrender.com)**. It runs on a free
plan, so the first visit after a quiet spell takes about a minute to load.

![The analysis dashboard](docs/dashboard.png)

## What the data says

- **Credit history dominates.** 80% of applicants who meet the credit guidelines were
  approved, against 8% of those who do not.
- **Income on its own barely matters.** Approval stays between 68% and 69% across all
  four income quartiles.
- **Property area matters somewhat.** Semiurban applications were approved 77% of the
  time, urban 66% and rural 61%.
- **Answers are often missing.** 134 of the 614 applications lack at least one, most
  often credit history (50).

## How good is the model?

| Model | CV accuracy | CV AUC | Test accuracy | Test AUC |
|---|---|---|---|---|
| Always approve | 68.6% | 0.500 | 69.1% | 0.500 |
| Credit history only | 79.8% | 0.689 | 85.4% | 0.770 |
| Decision tree (from scratch) | 77.7% | 0.696 | 85.4% | 0.773 |
| Random forest (from scratch) | 79.4% | 0.755 | 86.2% | 0.803 |
| **Random forest (scikit-learn), used by the app** | **79.0%** | **0.748** | **86.2%** | **0.784** |
| Same forest, no gender or marital status | 79.1% | 0.759 | 86.2% | 0.794 |
| Logistic regression (scikit-learn) | 79.7% | 0.707 | 86.2% | 0.802 |

CV is the average of 5-fold cross-validation, repeated 3 times, on 491 applications. The
test set is the other 123.

- The app's forest beats approving everyone by about 10 points in cross-validation. The
  from-scratch forest performs on a par with it.
- On accuracy it does no better than the rule "approve if the credit history is good". The
  forest is better at *ranking* applicants, which is what AUC measures.
- Trust the CV column more. With 123 test applications, one application is worth
  0.8 points, and this test set happens to be easier than average.

## How it works

```
data/train_data.csv
        │  python -m loan_approval.train
        ▼
models/forest.pickle, models/metrics.json
        │  loaded by app.py
        ▼
Flask app: predictions and dashboard
```

| Path | What it holds |
|---|---|
| `loan_approval/forest.py` | Decision tree and random forest from scratch |
| `loan_approval/explain.py` | Works out how much each answer moved a prediction |
| `loan_approval/features.py` | Turns an application into model inputs, for training and the app |
| `loan_approval/train.py` | Training, cross-validation and the comparison above |
| `app.py` | Flask app |
| `data/` | The loan applications |
| `tests/` | Tests for the model and the app |

The **How it works** page draws the trained forest: one tree with the applicant's path, the
answers of all 100 trees, and how their average settles.

![The How it works page](docs/how-it-works.png)

![A prediction with its explanation](docs/prediction.png)

## Run it

You need Python 3.12 or newer.

```bash
git clone https://github.com/Sudip7181/Loan-Approval-Prediction.git
cd Loan-Approval-Prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000.

To retrain the model or run the tests:

```bash
pip install -r requirements-dev.txt
python -m loan_approval.train
pytest
```

## Deploy it

`render.yaml` sets the app up on [Render](https://render.com): choose **New > Blueprint**
and pick this repository. On the free plan the app sleeps after 15 minutes without
visitors and takes about a minute to wake.

## Limits

- 614 applications is a small data set, and the model learned past decisions,
  including any bias in them. It must not be used for real lending.
- Gender and marital status are inputs because the data has them. Lending laws in many
  places forbid using them, and the table shows that removing them costs almost nothing.

## Credits

Built by TSS group, BSc CSIT, Ambition College.

[Sudip Basnet](https://github.com/Sudip7181) did the original data analysis, wrote the first
version of the from-scratch decision tree and random forest, and built the website on top of
the project credited below.

The frontend started from
[LoanApplication_Prediction](https://github.com/ayoub-berdeddouch/LoanApplication_Prediction)
by Ayoub Berdeddouch, as did the first version of `app.py`. The SweetViz report pages and
images still come from it, under the
[MIT licence](licenses/LoanApplication_Prediction-LICENSE.txt).
