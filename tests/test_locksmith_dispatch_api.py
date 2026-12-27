import pytest

from locksmith_dispatch_api.locksmith_dispatch_api import create_app


@pytest.fixture()
def client():
    return create_app().test_client()


def make_tech(client, cap=6):
    return client.post("/technicians", json={"name": "Sam", "daily_cap": cap}).get_json()


def make_job(client, **over):
    payload = {"customer": "Ayesha", "service": "lockout",
               "address": "12 Mall Rd", "date": "2026-12-28"}
    payload.update(over)
    return client.post("/jobs", json=payload)


def test_health_and_services(client):
    assert client.get("/health").get_json()["status"] == "ok"
    assert client.get("/services").get_json()["services"]["lockout"] == 75.0


def test_create_job_pricing(client):
    job = make_job(client).get_json()
    assert job["price"] == 75.0 and job["status"] == "pending"


def test_emergency_surcharge(client):
    job = make_job(client, emergency=True).get_json()
    assert job["emergency_surcharge"] == 37.5 and job["price"] == 112.5


def test_invalid_service_rejected(client):
    assert make_job(client, service="plumbing").status_code == 400


def test_missing_customer_rejected(client):
    assert make_job(client, customer="").status_code == 400


def test_bad_date_rejected(client):
    assert make_job(client, date="28-12-2026").status_code == 400


def test_unknown_job_404(client):
    assert client.get("/jobs/999").status_code == 404


def test_dispatch_and_complete_flow(client):
    tech, job = make_tech(client), make_job(client).get_json()
    r = client.post(f"/jobs/{job['id']}/dispatch", json={"technician_id": tech["id"]})
    assert r.get_json()["status"] == "dispatched"
    assert client.post(f"/jobs/{job['id']}/complete").get_json()["status"] == "completed"


def test_complete_pending_conflict(client):
    job = make_job(client).get_json()
    assert client.post(f"/jobs/{job['id']}/complete").status_code == 409


def test_dispatch_unknown_technician_404(client):
    job = make_job(client).get_json()
    r = client.post(f"/jobs/{job['id']}/dispatch", json={"technician_id": 999})
    assert r.status_code == 404


def test_daily_cap_enforced(client):
    tech = make_tech(client, cap=1)
    j1, j2 = make_job(client).get_json(), make_job(client, customer="Bilal").get_json()
    assert client.post(f"/jobs/{j1['id']}/dispatch",
                       json={"technician_id": tech["id"]}).status_code == 200
    assert client.post(f"/jobs/{j2['id']}/dispatch",
                       json={"technician_id": tech["id"]}).status_code == 409


def test_cancel_completed_conflict(client):
    tech, job = make_tech(client), make_job(client).get_json()
    client.post(f"/jobs/{job['id']}/dispatch", json={"technician_id": tech["id"]})
    client.post(f"/jobs/{job['id']}/complete")
    assert client.post(f"/jobs/{job['id']}/cancel").status_code == 409


def test_summary_revenue(client):
    tech = make_tech(client)
    for over in ({}, {"service": "rekey", "customer": "Bilal"}):
        job = make_job(client, **over).get_json()
        client.post(f"/jobs/{job['id']}/dispatch", json={"technician_id": tech["id"]})
        client.post(f"/jobs/{job['id']}/complete")
    s = client.get("/summary").get_json()
    assert s["completed"] == 2 and s["revenue"] == 135.0
    assert s["revenue_by_service"] == {"lockout": 75.0, "rekey": 60.0}
