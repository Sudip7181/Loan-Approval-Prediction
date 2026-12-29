import pytest

from app import User, create_app

APPLICATION = {
    "Gender": "Female", "Married": "No", "Dependents": "0", "Education": "Graduate",
    "Self_Employed": "No", "Property_Area": "Semiurban", "Credit_History": "1",
    "ApplicantIncome": "4200", "CoapplicantIncome": "0", "LoanAmount": "130",
    "Loan_Amount_Term": "360",
}
ACCOUNT = {"username": "asha", "email": "asha@example.com", "password": "long enough"}


def make_app(tmp_path, **config):
    return create_app({"TESTING": True, "SECRET_KEY": "test", "WTF_CSRF_ENABLED": False,
                       "SQLALCHEMY_DATABASE_URI": f"sqlite:///{tmp_path}/test.db", **config})


@pytest.fixture
def app(tmp_path):
    return make_app(tmp_path)


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def member(client):
    assert client.post("/signup", data=ACCOUNT).status_code == 302
    return client


@pytest.mark.parametrize("path", ["/", "/login", "/signup", "/dashboard", "/report", "/jointreport"])
def test_public_pages_load(client, path):
    assert client.get(path).status_code == 200


def test_password_is_stored_hashed(app, member):
    with app.app_context():
        stored = User.query.one().password_hash
    assert ACCOUNT["password"] not in stored
    assert stored.startswith("scrypt:")


def test_login_and_logout(member):
    member.post("/logout")
    assert member.get("/predict").status_code == 302
    wrong = member.post("/login", data={"username": "asha", "password": "nope"})
    assert wrong.status_code == 401
    assert member.get("/predict").status_code == 302
    member.post("/login", data=ACCOUNT)
    assert member.get("/predict").status_code == 200


@pytest.mark.parametrize("change", [
    {"password": "short"}, {"username": " "}, {"email": "not-an-email"},
])
def test_signup_rejects_bad_details(client, change):
    assert client.post("/signup", data={**ACCOUNT, **change}).status_code == 400


@pytest.mark.parametrize("change", [{"email": "new@example.com"}, {"username": "new"}])
def test_signup_rejects_a_taken_username_or_email(member, change):
    response = member.post("/signup", data={**ACCOUNT, **change})
    assert response.status_code == 400
    assert b"already registered" in response.data


def test_forms_need_a_csrf_token(tmp_path):
    app = make_app(tmp_path, WTF_CSRF_ENABLED=True)
    app.test_client().post("/signup", data=ACCOUNT)
    with app.app_context():
        assert User.query.count() == 0


def test_prediction_requires_login(client):
    response = client.post("/predict", data=APPLICATION)
    assert response.status_code == 302
    assert response.location == "/login"


def test_good_and_bad_credit_give_different_results(member):
    good = member.post("/predict", data=APPLICATION)
    bad = member.post("/predict", data={**APPLICATION, "Credit_History": "0"})
    assert b"Likely approved" in good.data
    assert b"Likely rejected" in bad.data


@pytest.mark.parametrize("change", [
    {"Gender": ""}, {"Property_Area": "Moon"}, {"Credit_History": "2"},
    {"LoanAmount": "nan"}, {"LoanAmount": "-5"}, {"ApplicantIncome": "lots"},
])
def test_invalid_applications_are_rejected(member, change):
    response = member.post("/predict", data={**APPLICATION, **change})
    assert response.status_code == 400
    assert b'id="result"' not in response.data


def test_applications_api_leaves_out_loan_ids(client):
    rows = client.get("/api/applications").get_json()
    assert len(rows) == 614
    assert "Loan_ID" not in rows[0]
