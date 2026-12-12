"""Tests for the cobbler_api Flask app, using Flask's test client."""
import pytest

from cobbler_api.cobbler_api import PRICES, create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _job(client, repair="resole", pairs=1, rush=False):
    resp = client.post("/jobs", json={
        "customer_name": "Usman", "shoe_description": "brown boots",
        "repair_type": repair, "pairs": pairs, "rush": rush})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_prices(client):
    assert client.get("/prices").get_json() == PRICES
    assert PRICES["resole"] > PRICES["polish"] > 0


def test_quote_is_base_times_pairs(client):
    job = _job(client, repair="stitching", pairs=2)
    assert job["quote"] == 1600 and job["status"] == "received"
    assert client.get(f"/jobs/{job['id']}").get_json() == job


def test_rush_adds_fifty_percent(client):
    assert _job(client, rush=True)["quote"] == 3750
    assert _job(client, repair="polish", pairs=2, rush=True)["quote"] == 1500


def test_job_validation(client):
    base = {"customer_name": "A", "shoe_description": "boots", "repair_type": "resole"}
    for payload in ({**base, "customer_name": " "}, {**base, "shoe_description": ""},
                    {**base, "repair_type": "paint"}, {**base, "pairs": 0},
                    {**base, "pairs": 1.5}, {**base, "rush": "yes"}):
        assert client.post("/jobs", json=payload).status_code == 400, payload
    assert client.post("/jobs", json="nope").status_code == 400


def test_missing_job_404(client):
    assert client.get("/jobs/99").status_code == 404
    assert client.post("/jobs/99/advance").status_code == 404
    assert client.post("/jobs/99/cancel").status_code == 404
    assert client.post("/jobs/99/extra-charge",
                       json={"amount": 1, "reason": "x"}).status_code == 404


def test_extra_charge_updates_quote(client):
    job = _job(client)
    updated = client.post(f"/jobs/{job['id']}/extra-charge",
                          json={"amount": 600, "reason": "new laces"}).get_json()
    assert updated["quote"] == 3100
    assert updated["extra_charges"] == [{"amount": 600, "reason": "new laces"}]


def test_extra_charge_validation(client):
    job = _job(client)
    for payload in ({"amount": 0, "reason": "x"}, {"amount": -5, "reason": "x"},
                    {"amount": 100, "reason": " "}, {"reason": "x"}):
        assert client.post(f"/jobs/{job['id']}/extra-charge",
                           json=payload).status_code == 400, payload


def test_advance_to_collected(client):
    job = _job(client)
    for expected in ("in_progress", "ready", "collected"):
        job = client.post(f"/jobs/{job['id']}/advance").get_json()
        assert job["status"] == expected
    assert client.post(f"/jobs/{job['id']}/advance").status_code == 409
    assert client.post(f"/jobs/{job['id']}/cancel").status_code == 409
    assert client.post(f"/jobs/{job['id']}/extra-charge",
                       json={"amount": 1, "reason": "x"}).status_code == 409


def test_cancel_only_when_received(client):
    job = _job(client)
    assert client.post(f"/jobs/{job['id']}/cancel").get_json()["status"] == "cancelled"
    assert client.post(f"/jobs/{job['id']}/advance").status_code == 409
    other = _job(client)
    client.post(f"/jobs/{other['id']}/advance")
    assert client.post(f"/jobs/{other['id']}/cancel").status_code == 409


def test_list_filter(client):
    first, second = _job(client), _job(client, repair="polish")
    client.post(f"/jobs/{first['id']}/advance")
    assert [j["id"] for j in client.get("/jobs?status=in_progress").get_json()] == [first["id"]]
    assert [j["id"] for j in client.get("/jobs?status=received").get_json()] == [second["id"]]
    assert client.get("/jobs?status=bogus").status_code == 400


def test_revenue_counts_collected_only(client):
    done = _job(client, rush=True)
    _job(client, repair="polish")
    assert client.get("/revenue").get_json() == {"collected_jobs": 0, "total_revenue": 0}
    client.post(f"/jobs/{done['id']}/extra-charge", json={"amount": 250, "reason": "pads"})
    for _ in range(3):
        client.post(f"/jobs/{done['id']}/advance")
    assert client.get("/revenue").get_json() == {"collected_jobs": 1, "total_revenue": 4000}


def test_cancelled_job_not_in_revenue(client):
    job = _job(client)
    client.post(f"/jobs/{job['id']}/cancel")
    assert client.get("/revenue").get_json() == {"collected_jobs": 0, "total_revenue": 0}
    assert len(client.get("/jobs?status=cancelled").get_json()) == 1
