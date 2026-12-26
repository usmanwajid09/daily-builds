"""Tests for the kayak_rental_api Flask app, using Flask's test client."""
import pytest

from kayak_rental_api.kayak_rental_api import create_app, price_for


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _rental(client, kayak="tandem", day="2026-12-27", time="08:00",
            hours=3, qty=2, participants=4, guided=True, customer="Usman"):
    resp = client.post("/rentals", json={
        "customer_name": customer, "kayak_type": kayak, "date": day,
        "time": time, "hours": hours, "quantity": qty,
        "participants": participants, "guided": guided})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_rates(client):
    rates = client.get("/rates").get_json()
    assert rates["kayaks"]["tandem"]["seats"] == 2
    assert rates["guided_surcharge"] == 0.30


def test_guided_price(client):
    assert _rental(client)["price"] == 10920  # 2*3*1400*1.3
    assert price_for("single", 2, 1, False) == 1800


def test_unguided_and_default_participants(client):
    resp = client.post("/rentals", json={"customer_name": "A", "kayak_type": "tandem",
                                         "date": "2026-12-27", "time": "08:00"})
    body = resp.get_json()
    assert resp.status_code == 201
    assert body["participants"] == 2 and body["price"] == 1400 and body["guided"] is False


def test_seat_capacity_validation(client):
    base = {"customer_name": "A", "date": "2026-12-27", "time": "08:00"}
    for payload in ({**base, "kayak_type": "single", "participants": 2},
                    {**base, "kayak_type": "tandem", "quantity": 2, "participants": 5},
                    {**base, "kayak_type": "tandem", "participants": 0},
                    {**base, "kayak_type": "tandem", "participants": 1.5}):
        assert client.post("/rentals", json=payload).status_code == 400, payload


def test_validation(client):
    base = {"customer_name": "A", "kayak_type": "single",
            "date": "2026-12-27", "time": "08:00"}
    for payload in ({**base, "customer_name": ""}, {**base, "kayak_type": "canoe"},
                    {**base, "date": "27-12-2026"}, {**base, "time": "25:00"},
                    {**base, "hours": 0}, {**base, "hours": 7},
                    {**base, "quantity": 0}, {**base, "guided": "yes"}):
        assert client.post("/rentals", json=payload).status_code == 400, payload
    assert client.post("/rentals", json="nope").status_code == 400


def test_fleet_limit_conflict(client):
    _rental(client)  # 2 of 5 tandems
    resp = client.post("/rentals", json={"customer_name": "B", "kayak_type": "tandem",
                                         "date": "2026-12-27", "time": "08:00", "quantity": 4})
    assert resp.status_code == 409
    _rental(client, qty=3, participants=6, customer="B")       # fills fleet exactly
    _rental(client, kayak="single", qty=8, participants=8, customer="C")


def test_get_and_list_filters(client):
    a = _rental(client)
    _rental(client, kayak="fishing", qty=1, participants=1, guided=False, time="11:00")
    assert client.get(f"/rentals/{a['id']}").get_json()["guided"] is True
    assert len(client.get("/rentals?guided=false").get_json()) == 1
    assert len(client.get("/rentals?kayak_type=fishing").get_json()) == 1
    assert client.get("/rentals/999").status_code == 404


def test_complete_and_revenue(client):
    a = _rental(client)
    _rental(client, kayak="single", qty=1, participants=1, guided=False,
            hours=1, time="11:00")  # stays booked
    assert client.post(f"/rentals/{a['id']}/complete").get_json()["status"] == "completed"
    assert client.get("/revenue").get_json() == {
        "completed_rentals": 1, "total_revenue": 10920,
        "guided_tours": 1, "participants": 4}


def test_cancel_frees_fleet(client):
    a = _rental(client, qty=5, participants=10)
    assert client.post("/rentals", json={"customer_name": "B", "kayak_type": "tandem",
                                         "date": "2026-12-27", "time": "08:00"}).status_code == 409
    client.post(f"/rentals/{a['id']}/cancel")
    _rental(client, qty=5, participants=10, customer="B")


def test_illegal_transitions(client):
    a = _rental(client)
    client.post(f"/rentals/{a['id']}/cancel")
    assert client.post(f"/rentals/{a['id']}/complete").status_code == 409
    assert client.post(f"/rentals/{a['id']}/cancel").status_code == 409
    assert client.post("/rentals/999/complete").status_code == 404


def test_fresh_app_is_empty(client):
    _rental(client)
    other = create_app().test_client()
    assert other.get("/rentals").get_json() == []
