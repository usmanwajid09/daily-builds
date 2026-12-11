"""Tests for locksmith_api, using Flask's test client."""
import pytest

from locksmith_api.app import callout_charge, create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _tech(client, name="Sam"):
    return client.post("/technicians", json={"name": name}).get_json()


def _request(client, **over):
    payload = {"customer": "Priya", "address": "12 Rosewood Ave",
               "service": "lockout", **over}
    return client.post("/requests", json=payload)


def test_callout_charge():
    assert callout_charge("lockout") == 45.00
    assert callout_charge("rekey") == 60.00
    assert callout_charge("install", emergency=True) == 135.00
    with pytest.raises(ValueError):
        callout_charge("safe-cracking")
    with pytest.raises(ValueError):
        callout_charge("lockout", emergency="yes")


def test_create_request(client):
    resp = _request(client, emergency=True)
    assert resp.status_code == 201
    job = resp.get_json()
    assert job["status"] == "pending" and job["charge"] == 67.50
    assert job["technician_id"] is None and job["total"] is None
    assert client.get(f"/requests/{job['id']}").get_json() == job
    assert client.get("/requests/99").status_code == 404


def test_create_request_validation(client):
    assert _request(client, customer=" ").status_code == 400
    assert _request(client, address="").status_code == 400
    assert _request(client, service="plumbing").status_code == 400
    assert _request(client, emergency="urgent").status_code == 400
    assert client.post("/requests", json="nope").status_code == 400


def test_add_technician(client):
    tech = _tech(client)
    assert tech["busy"] is False
    assert client.post("/technicians", json={"name": "sam"}).status_code == 409
    assert client.post("/technicians", json={"name": ""}).status_code == 400
    assert [t["name"] for t in client.get("/technicians").get_json()] == ["Sam"]


def test_assign_and_complete(client):
    tech = _tech(client)
    job = _request(client).get_json()
    resp = client.post(f"/requests/{job['id']}/assign",
                       json={"technician_id": tech["id"]})
    assert resp.get_json()["status"] == "assigned"
    assert client.get("/technicians").get_json()[0]["busy"] is True
    done = client.post(f"/requests/{job['id']}/complete",
                       json={"parts_cost": 18.50}).get_json()
    assert done["status"] == "completed"
    assert done["total"] == 63.50  # £45 lockout + £18.50 parts
    assert client.get("/technicians").get_json()[0]["busy"] is False


def test_busy_technician_guard(client):
    tech = _tech(client)
    first = _request(client).get_json()
    second = _request(client, customer="Noah", service="rekey").get_json()
    client.post(f"/requests/{first['id']}/assign",
                json={"technician_id": tech["id"]})
    assert client.post(f"/requests/{second['id']}/assign",
                       json={"technician_id": tech["id"]}).status_code == 409
    client.post(f"/requests/{first['id']}/complete", json={})
    assert client.post(f"/requests/{second['id']}/assign",
                       json={"technician_id": tech["id"]}).status_code == 200


def test_assign_guards(client):
    tech = _tech(client)
    job = _request(client).get_json()
    assert client.post(f"/requests/{job['id']}/assign",
                       json={"technician_id": 99}).status_code == 404
    assert client.post("/requests/99/assign",
                       json={"technician_id": tech["id"]}).status_code == 404
    client.post(f"/requests/{job['id']}/assign",
                json={"technician_id": tech["id"]})
    other = _tech(client, name="Jo")
    assert client.post(f"/requests/{job['id']}/assign",
                       json={"technician_id": other["id"]}).status_code == 409


def test_complete_requires_assigned(client):
    job = _request(client).get_json()
    assert client.post(f"/requests/{job['id']}/complete",
                       json={}).status_code == 409
    tech = _tech(client)
    client.post(f"/requests/{job['id']}/assign",
                json={"technician_id": tech["id"]})
    assert client.post(f"/requests/{job['id']}/complete",
                       json={"parts_cost": -1}).status_code == 400
    client.post(f"/requests/{job['id']}/complete", json={})
    assert client.post(f"/requests/{job['id']}/complete",
                       json={}).status_code == 409
    assert client.post("/requests/99/complete", json={}).status_code == 404


def test_cancel_frees_technician(client):
    tech = _tech(client)
    job = _request(client).get_json()
    client.post(f"/requests/{job['id']}/assign",
                json={"technician_id": tech["id"]})
    resp = client.post(f"/requests/{job['id']}/cancel")
    assert resp.get_json()["status"] == "cancelled"
    assert client.get("/technicians").get_json()[0]["busy"] is False
    assert client.post(f"/requests/{job['id']}/cancel").status_code == 409
    assert client.post("/requests/99/cancel").status_code == 404


def test_cancel_completed_conflict(client):
    tech = _tech(client)
    job = _request(client).get_json()
    client.post(f"/requests/{job['id']}/assign",
                json={"technician_id": tech["id"]})
    client.post(f"/requests/{job['id']}/complete", json={})
    assert client.post(f"/requests/{job['id']}/cancel").status_code == 409


def test_list_requests_filters(client):
    _request(client)
    _request(client, customer="Noah", service="install")
    installs = client.get("/requests?service=install").get_json()
    assert [r["customer"] for r in installs] == ["Noah"]
    pending = client.get("/requests?status=pending").get_json()
    assert len(pending) == 2
    assert client.get("/requests?status=nope").status_code == 400
    assert client.get("/requests?service=nope").status_code == 400


def test_revenue(client):
    tech = _tech(client)
    job = _request(client, emergency=True).get_json()  # £67.50
    _request(client, customer="Noah", service="rekey")  # stays open
    client.post(f"/requests/{job['id']}/assign",
                json={"technician_id": tech["id"]})
    client.post(f"/requests/{job['id']}/complete",
                json={"parts_cost": 18.50})
    assert client.get("/revenue").get_json() == {
        "completed_jobs": 1, "revenue": 86.00, "open_jobs": 1}
