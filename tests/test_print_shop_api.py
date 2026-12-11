"""Tests for print_shop_api, using Flask's test client."""
import pytest

from print_shop_api.app import create_app, quote_price


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _job(client, **over):
    payload = {"customer": "Aisha", "pages": 10, **over}
    return client.post("/jobs", json=payload)


def test_quote_price_math():
    assert quote_price(10, 1) == 1.00
    assert quote_price(10, 2, colour=True) == 10.00
    assert quote_price(10, 1, paper_size="A3") == 2.00
    assert quote_price(10, 3, colour=True, binding="spiral") == 24.00


def test_quote_price_validation():
    for kwargs in ({"pages": 0, "copies": 1}, {"pages": 10, "copies": 0},
                   {"pages": "10", "copies": 1}, {"pages": 10, "copies": 1,
                    "colour": "yes"}, {"pages": 10, "copies": 1,
                    "paper_size": "A2"}, {"pages": 10, "copies": 1,
                    "binding": "glue"}):
        with pytest.raises(ValueError):
            quote_price(**kwargs)


def test_quote_endpoint_creates_no_job(client):
    resp = client.post("/quote", json={"pages": 40, "copies": 3,
                                       "colour": True, "binding": "spiral"})
    assert resp.status_code == 200
    assert resp.get_json()["price"] == 69.00
    assert client.get("/jobs").get_json() == []
    assert client.post("/quote", json={"pages": -1}).status_code == 400


def test_submit_job_defaults(client):
    resp = _job(client)
    assert resp.status_code == 201
    job = resp.get_json()
    assert job["status"] == "queued" and job["copies"] == 1
    assert job["colour"] is False and job["price"] == 1.00
    assert client.get(f"/jobs/{job['id']}").get_json() == job


def test_submit_validation(client):
    assert _job(client, customer=" ").status_code == 400
    assert _job(client, pages=None).status_code == 400
    assert _job(client, copies=1.5).status_code == 400
    assert client.post("/jobs", json="nope").status_code == 400
    assert client.get("/jobs/99").status_code == 404


def test_status_flow_to_collected(client):
    job = _job(client).get_json()
    for expected in ("printing", "ready", "collected"):
        resp = client.post(f"/jobs/{job['id']}/advance")
        assert resp.get_json()["status"] == expected
    assert client.post(f"/jobs/{job['id']}/advance").status_code == 409


def test_advance_unknown_job(client):
    assert client.post("/jobs/99/advance").status_code == 404
    assert client.post("/jobs/99/cancel").status_code == 404


def test_cancel_only_when_queued(client):
    job = _job(client).get_json()
    assert client.post(f"/jobs/{job['id']}/cancel").get_json()["status"] \
        == "cancelled"
    assert client.post(f"/jobs/{job['id']}/cancel").status_code == 409
    other = _job(client, customer="Bilal").get_json()
    client.post(f"/jobs/{other['id']}/advance")
    assert client.post(f"/jobs/{other['id']}/cancel").status_code == 409


def test_list_jobs_filter(client):
    _job(client)
    second = _job(client, customer="Bilal").get_json()
    client.post(f"/jobs/{second['id']}/advance")
    queued = client.get("/jobs?status=queued").get_json()
    assert [j["customer"] for j in queued] == ["Aisha"]
    assert client.get("/jobs?status=nope").status_code == 400
    assert len(client.get("/jobs").get_json()) == 2


def test_revenue_counts_collected_only(client):
    job = _job(client, pages=100, colour=True).get_json()  # £50
    _job(client, customer="Bilal")  # £1, stays queued
    revenue = client.get("/revenue").get_json()
    assert revenue["revenue"] == 0 and revenue["pipeline_value"] == 51.00
    for _ in range(3):
        client.post(f"/jobs/{job['id']}/advance")
    revenue = client.get("/revenue").get_json()
    assert revenue == {"collected_jobs": 1, "revenue": 50.00,
                       "pipeline_jobs": 1, "pipeline_value": 1.00}


def test_cancelled_job_leaves_pipeline(client):
    job = _job(client).get_json()
    client.post(f"/jobs/{job['id']}/cancel")
    revenue = client.get("/revenue").get_json()
    assert revenue["pipeline_jobs"] == 0 and revenue["pipeline_value"] == 0


def test_colour_and_paper_pricing_via_api(client):
    job = _job(client, pages=20, copies=2, colour=True,
               paper_size="A3").get_json()
    assert job["price"] == 40.00
