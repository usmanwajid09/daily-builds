"""Tests for the loan_calculator_api Flask app, using Flask's test client."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from loan_calculator_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _create(client, principal=500000, annual_rate=12, years=5):
    return client.post("/loans", json={
        "principal": principal, "annual_rate": annual_rate, "years": years})


def test_create_loan_emi(client):
    resp = _create(client)
    assert resp.status_code == 201
    loan = resp.get_json()
    assert loan["monthly_emi"] == pytest.approx(11122.22, abs=0.01)
    assert loan["total_payment"] == pytest.approx(667333.2, abs=0.05)
    assert loan["total_interest"] == pytest.approx(167333.2, abs=0.05)


def test_zero_rate_loan(client):
    loan = _create(client, principal=120000, annual_rate=0, years=2).get_json()
    assert loan["monthly_emi"] == 5000.0
    assert loan["total_interest"] == 0.0
    assert loan["total_payment"] == 120000.0


def test_schedule_length_and_final_balance(client):
    loan = _create(client, principal=120000, annual_rate=0, years=1).get_json()
    schedule = client.get(f"/loans/{loan['id']}/schedule").get_json()["schedule"]
    assert len(schedule) == 12
    assert schedule[0]["month"] == 1
    assert schedule[0]["principal"] == 10000.0
    assert schedule[0]["interest"] == 0.0
    assert schedule[-1]["balance"] == 0.0


def test_schedule_interest_declines(client):
    loan = _create(client).get_json()
    schedule = client.get(f"/loans/{loan['id']}/schedule").get_json()["schedule"]
    assert len(schedule) == 60
    assert schedule[0]["interest"] > schedule[-1]["interest"]
    assert schedule[0]["principal"] < schedule[-1]["principal"]
    assert schedule[-1]["balance"] == 0.0
    total_principal = sum(row["principal"] for row in schedule)
    assert total_principal == pytest.approx(500000, abs=0.05)


def test_get_loan_by_id(client):
    loan = _create(client).get_json()
    assert client.get(f"/loans/{loan['id']}").get_json()["principal"] == 500000


def test_list_loans(client):
    _create(client)
    _create(client, principal=100000, annual_rate=6, years=2)
    assert len(client.get("/loans").get_json()) == 2


def test_unknown_loan_404(client):
    assert client.get("/loans/99").status_code == 404
    assert client.get("/loans/99/schedule").status_code == 404


def test_principal_must_be_positive(client):
    assert _create(client, principal=0).status_code == 400
    assert _create(client, principal=-100).status_code == 400


def test_rate_must_not_be_negative(client):
    assert _create(client, annual_rate=-1).status_code == 400


def test_years_must_be_positive(client):
    assert _create(client, years=0).status_code == 400
    assert _create(client, years=-2).status_code == 400


def test_missing_fields_rejected(client):
    assert client.post("/loans", json={"principal": 1000}).status_code == 400
