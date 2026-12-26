"""Tests for the plumber_dispatch_api Flask app, using Flask's test client."""
import pytest

from plumber_dispatch_api.plumber_dispatch_api import create_app, price_for


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _job(client, issue="leak", plumber="Imran", day="2026-12-26", time="21:00",
         hours=2, priority="emergency", customer="Usman"):
    resp = client.post("/jobs", json={
        "customer_name": customer, "address": "12 Main Boulevard",
        "issue": issue, "plumber": plumber, "date": day, "time": time,
        "estimated_hours": hours, "priority": priority})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_rates(client):
    rates = client.get("/rates").get_json()
    assert rates["issues"]["leak"]["callout_fee"] == 2000
    assert rates["priority_multiplier"]["emergency"] == 2.0
    assert "Imran" in rates["plumbers"]


def test_emergency_price(client):
    assert _job(client)["price"] == 14000  # (2000 + 2*2500) * 2
    assert price_for("tap_replacement", 1, "normal") == 3500
    assert price_for("blockage", 2, "urgent") == 11250  # (2500 + 2*2500) * 1.5


def test_defaults(client):
    resp = client.post("/jobs", json={
        "customer_name": "A", "address": "1 Street", "issue": "blockage",
        "plumber": "Shahid", "date": "2026-12-26", "time": "09:00"})
    body = resp.get_json()
    assert resp.status_code == 201
    assert body["priority"] == "normal" and body["estimated_hours"] == 1
    assert body["price"] == 5000 and body["status"] == "dispatched"


def test_validation(client):
    base = {"customer_name": "A", "address": "1 Street", "issue": "leak",
            "plumber": "Imran", "date": "2026-12-26", "time": "21:00"}
    for payload in ({**base, "customer_name": " "}, {**base, "address": ""},
                    {**base, "issue": "flood"}, {**base, "plumber": "Nobody"},
                    {**base, "date": "2026-02-30"}, {**base, "time": "9pm"},
                    {**base, "estimated_hours": 0}, {**base, "estimated_hours": 13},
                    {**base, "estimated_hours": "two"}, {**base, "priority": "whenever"}):
        assert client.post("/jobs", json=payload).status_code == 400, payload
    assert client.post("/jobs", json="nope").status_code == 400


def test_fractional_hours_allowed(client):
    job = _job(client, issue="tap_replacement", hours=0.5, priority="normal")
    assert job["price"] == 2500  # 1500 + 0.5*2000


def test_plumber_slot_conflict(client):
    _job(client)
    resp = client.post("/jobs", json={
        "customer_name": "B", "address": "2 Street", "issue": "blockage",
        "plumber": "Imran", "date": "2026-12-26", "time": "21:00"})
    assert resp.status_code == 409
    _job(client, plumber="Shahid", customer="B")     # other plumber, same slot
    _job(client, time="22:00", customer="C")         # same plumber, later slot


def test_cancel_frees_slot(client):
    job = _job(client)
    assert client.post(f"/jobs/{job['id']}/cancel").get_json()["status"] == "cancelled"
    _job(client, customer="B")


def test_get_and_list_filters(client):
    a = _job(client)
    _job(client, plumber="Naveed", priority="normal", issue="blockage")
    assert client.get(f"/jobs/{a['id']}").get_json()["plumber"] == "Imran"
    assert len(client.get("/jobs?priority=emergency").get_json()) == 1
    assert len(client.get("/jobs?plumber=Naveed").get_json()) == 1
    assert client.get("/jobs/999").status_code == 404


def test_complete_and_revenue(client):
    a = _job(client)
    _job(client, plumber="Shahid", issue="blockage", priority="normal",
         hours=1)  # stays dispatched, no revenue
    assert client.post(f"/jobs/{a['id']}/complete").get_json()["status"] == "completed"
    rev = client.get("/revenue").get_json()
    assert rev["completed_jobs"] == 1 and rev["total_revenue"] == 14000
    assert rev["emergency_jobs"] == 1
    assert rev["revenue_by_plumber"] == {"Imran": 14000, "Shahid": 0, "Naveed": 0}


def test_illegal_transitions(client):
    job = _job(client)
    client.post(f"/jobs/{job['id']}/complete")
    assert client.post(f"/jobs/{job['id']}/complete").status_code == 409
    assert client.post(f"/jobs/{job['id']}/cancel").status_code == 409
    assert client.post("/jobs/999/complete").status_code == 404
    assert client.post("/jobs/999/cancel").status_code == 404


def test_fresh_app_is_empty(client):
    _job(client)
    assert create_app().test_client().get("/jobs").get_json() == []
