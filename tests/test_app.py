import pytest

from app import app

APPLICATION = {
    "Gender": "Female", "Married": "No", "Dependents": "0", "Education": "Graduate",
    "Self_Employed": "No", "Property_Area": "Semiurban", "Credit_History": "1",
    "ApplicantIncome": "4200", "CoapplicantIncome": "0", "LoanAmount": "130",
    "Loan_Amount_Term": "360",
}


@pytest.fixture
def client():
    return app.test_client()


@pytest.mark.parametrize("path", ["/", "/predict", "/dashboard", "/report", "/jointreport"])
def test_pages_load(client, path):
    assert client.get(path).status_code == 200


def test_good_and_bad_credit_give_different_results(client):
    good = client.post("/predict", data=APPLICATION)
    bad = client.post("/predict", data={**APPLICATION, "Credit_History": "0"})
    assert b"Likely approved" in good.data
    assert b"Likely rejected" in bad.data


@pytest.mark.parametrize("change", [
    {"Gender": ""}, {"Property_Area": "Moon"}, {"Credit_History": "2"},
    {"LoanAmount": "nan"}, {"LoanAmount": "-5"}, {"ApplicantIncome": "lots"},
])
def test_invalid_applications_are_rejected(client, change):
    response = client.post("/predict", data={**APPLICATION, **change})
    assert response.status_code == 400
    assert b'id="result"' not in response.data


def test_applications_api_leaves_out_loan_ids(client):
    rows = client.get("/api/applications").get_json()
    assert len(rows) == 614
    assert "Loan_ID" not in rows[0]
