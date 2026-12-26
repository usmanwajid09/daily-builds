"""Tests for the pottery_kiln_api Flask app, using Flask's test client."""
import pytest

from pottery_kiln_api.pottery_kiln_api import create_app, price_for


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _firing(client, firing="glaze", day="2026-12-28", shelves=3,
            pieces=20, customer="Usman"):
    resp = client.post("/firings", json={
        "customer_name": customer, "firing_type": firing, "date": day,
        "shelves": shelves, "pieces": pieces})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_prices(client):
    prices = client.get("/prices").get_json()
    assert prices["price_per_shelf"]["raku"] > prices["price_per_shelf"]["bisque"]
    assert prices["kiln_shelves"] == 6


def test_price_by_shelf(client):
    assert _firing(client)["price"] == 6000
    assert price_for("bisque", 2) == 3000
    assert price_for("raku", 1) == 3500


def test_defaults_one_shelf(client):
    resp = client.post("/firings", json={"customer_name": "A", "firing_type": "bisque",
                                         "date": "2026-12-28"})
    assert resp.status_code == 201
    assert resp.get_json()["shelves"] == 1 and resp.get_json()["price"] == 1500


def test_validation(client):
    base = {"customer_name": "A", "firing_type": "glaze", "date": "2026-12-28"}
    for payload in ({**base, "customer_name": " "}, {**base, "firing_type": "soda"},
                    {**base, "date": "2026-13-01"}, {**base, "shelves": 0},
                    {**base, "shelves": 7}, {**base, "shelves": 1.5},
                    {**base, "shelves": 1, "pieces": 13}, {**base, "pieces": 0}):
        assert client.post("/firings", json=payload).status_code == 400, payload
    assert client.post("/firings", json="nope").status_code == 400


def test_same_type_shares_kiln(client):
    _firing(client, shelves=3)
    _firing(client, shelves=3, pieces=10, customer="B")  # kiln now full
    resp = client.post("/firings", json={"customer_name": "C", "firing_type": "glaze",
                                         "date": "2026-12-28", "shelves": 1})
    assert resp.status_code == 409


def test_type_clash_conflict(client):
    _firing(client)
    resp = client.post("/firings", json={"customer_name": "B", "firing_type": "bisque",
                                         "date": "2026-12-28", "shelves": 1})
    assert resp.status_code == 409
    _firing(client, firing="bisque", day="2026-12-29", customer="B")  # next day fine


def test_schedule(client):
    assert client.get("/schedule/2026-12-28").get_json() == {
        "date": "2026-12-28", "firing_type": None, "shelves_used": 0,
        "shelves_free": 6, "bookings": 0}
    _firing(client, shelves=4)
    sched = client.get("/schedule/2026-12-28").get_json()
    assert sched["firing_type"] == "glaze" and sched["shelves_free"] == 2
    assert client.get("/schedule/not-a-date").status_code == 400


def test_get_and_list_filters(client):
    a = _firing(client)
    _firing(client, firing="raku", day="2026-12-29", shelves=1, pieces=3)
    assert client.get(f"/firings/{a['id']}").get_json()["id"] == a["id"]
    assert len(client.get("/firings?firing_type=raku").get_json()) == 1
    assert len(client.get("/firings?date=2026-12-28").get_json()) == 1
    assert client.get("/firings/999").status_code == 404


def test_complete_and_revenue(client):
    a = _firing(client)
    _firing(client, firing="bisque", day="2026-12-29", shelves=2, pieces=5)
    assert client.post(f"/firings/{a['id']}/complete").get_json()["status"] == "completed"
    rev = client.get("/revenue").get_json()
    assert rev["completed_firings"] == 1 and rev["total_revenue"] == 6000
    assert rev["shelves_fired"] == 3
    assert rev["revenue_by_type"] == {"bisque": 0, "glaze": 6000, "raku": 0}


def test_cancel_frees_shelves_and_type(client):
    a = _firing(client, shelves=6, pieces=30)
    client.post(f"/firings/{a['id']}/cancel")
    # Kiln empty again: a different firing type may now take the day.
    _firing(client, firing="bisque", shelves=6, pieces=30, customer="B")


def test_illegal_transitions(client):
    a = _firing(client)
    client.post(f"/firings/{a['id']}/complete")
    assert client.post(f"/firings/{a['id']}/complete").status_code == 409
    assert client.post(f"/firings/{a['id']}/cancel").status_code == 409
    assert client.post("/firings/999/complete").status_code == 404


def test_fresh_app_is_empty(client):
    _firing(client)
    assert create_app().test_client().get("/firings").get_json() == []
