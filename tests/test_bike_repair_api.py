"""Tests for the bike_repair_api Flask app, using Flask's test client."""
import pytest

from bike_repair_api.bike_repair_api import create_app, price_for


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _job(client, service="full_overhaul", bike="road", day="2026-12-28",
         urgent=True, parts=4000, customer="Usman"):
    resp = client.post("/jobs", json={
        "customer_name": customer, "service": service, "bike_type": bike,
        "date": day, "urgent": urgent, "parts_cost": parts})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_services(client):
    body = client.get("/services").get_json()
    assert body["services"]["puncture"] < body["services"]["full_overhaul"]
    assert body["jobs_per_day"] == 4 and "electric" in body["bike_types"]


def test_urgent_price_with_parts(client):
    assert _job(client)["price"] == 17500  # 9000*1.5 + 4000
    assert price_for("tune_up", False, 0) == 2500
    assert price_for("brake_service", True, 500) == 3200  # 1800*1.5 + 500


def test_defaults(client):
    resp = client.post("/jobs", json={"customer_name": "A", "service": "puncture",
                                      "bike_type": "kids", "date": "2026-12-28"})
    body = resp.get_json()
    assert resp.status_code == 201
    assert body["urgent"] is False and body["parts_cost"] == 0 and body["price"] == 800


def test_validation(client):
    base = {"customer_name": "A", "service": "tune_up",
            "bike_type": "road", "date": "2026-12-28"}
    for payload in ({**base, "customer_name": ""}, {**base, "service": "paint"},
                    {**base, "bike_type": "tandem"}, {**base, "date": "28/12/2026"},
                    {**base, "urgent": "yes"}, {**base, "parts_cost": -1},
                    {**base, "parts_cost": "free"}, {**base, "parts_cost": True}):
        assert client.post("/jobs", json=payload).status_code == 400, payload
    assert client.post("/jobs", json="nope").status_code == 400


def test_daily_capacity_conflict(client):
    for i in range(4):
        _job(client, service="tune_up", urgent=False, parts=0, customer=f"C{i}")
    resp = client.post("/jobs", json={"customer_name": "Late", "service": "puncture",
                                      "bike_type": "kids", "date": "2026-12-28"})
    assert resp.status_code == 409
    _job(client, day="2026-12-29", customer="Late")  # next day fine


def test_cancel_frees_slot(client):
    jobs = [_job(client, service="tune_up", urgent=False, parts=0, customer=f"C{i}")
            for i in range(4)]
    client.post(f"/jobs/{jobs[0]['id']}/cancel")
    _job(client, service="puncture", bike="kids", urgent=False, parts=0, customer="Late")


def test_status_flow(client):
    job = _job(client)
    assert client.post(f"/jobs/{job['id']}/complete").status_code == 409  # not started
    assert client.post(f"/jobs/{job['id']}/start").get_json()["status"] == "in_progress"
    assert client.post(f"/jobs/{job['id']}/start").status_code == 409
    assert client.post(f"/jobs/{job['id']}/complete").get_json()["status"] == "completed"
    assert client.post(f"/jobs/{job['id']}/cancel").status_code == 409


def test_get_and_list_filters(client):
    a = _job(client)
    _job(client, service="puncture", bike="kids", urgent=False, parts=0)
    assert client.get(f"/jobs/{a['id']}").get_json()["service"] == "full_overhaul"
    assert len(client.get("/jobs?urgent=true").get_json()) == 1
    assert len(client.get("/jobs?bike_type=kids").get_json()) == 1
    assert client.get("/jobs/999").status_code == 404


def test_revenue_completed_only(client):
    a = _job(client)
    _job(client, service="tune_up", urgent=False, parts=0)  # stays booked
    client.post(f"/jobs/{a['id']}/start")
    client.post(f"/jobs/{a['id']}/complete")
    rev = client.get("/revenue").get_json()
    assert rev["completed_jobs"] == 1 and rev["total_revenue"] == 17500
    assert rev["urgent_jobs"] == 1
    assert rev["revenue_by_service"]["full_overhaul"] == 17500
    assert rev["revenue_by_service"]["tune_up"] == 0


def test_unknown_job_transitions(client):
    for action in ("start", "complete", "cancel"):
        assert client.post(f"/jobs/999/{action}").status_code == 404


def test_fresh_app_is_empty(client):
    _job(client)
    assert create_app().test_client().get("/jobs").get_json() == []
