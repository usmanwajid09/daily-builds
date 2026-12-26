"""Tests for the paddleboard_api Flask app, using Flask's test client."""
import pytest

from paddleboard_api.paddleboard_api import create_app, price_for


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _rental(client, board="inflatable", day="2026-12-27", time="09:00",
            hours=2, qty=1, customer="Usman"):
    resp = client.post("/rentals", json={
        "customer_name": customer, "board_type": board, "date": day,
        "time": time, "hours": hours, "quantity": qty})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_rates(client):
    rates = client.get("/rates").get_json()
    assert rates["hourly_rates"]["race"] > rates["hourly_rates"]["inflatable"]
    assert rates["fleet"]["inflatable"] == 6


def test_price_and_deposit(client):
    rental = _rental(client, qty=3)
    assert rental["price"] == 4800 and rental["deposit"] == 15000
    assert price_for("hard", 3, 2) == 7200


def test_defaults_one_hour_one_board(client):
    resp = client.post("/rentals", json={"customer_name": "A", "board_type": "yoga",
                                         "date": "2026-12-27", "time": "10:00"})
    assert resp.status_code == 201
    assert resp.get_json()["price"] == 1000


def test_validation(client):
    base = {"customer_name": "A", "board_type": "hard",
            "date": "2026-12-27", "time": "09:00"}
    for payload in ({**base, "customer_name": " "}, {**base, "board_type": "foil"},
                    {**base, "date": "2026-02-30"}, {**base, "time": "9am"},
                    {**base, "hours": 0}, {**base, "hours": 9},
                    {**base, "hours": 1.5}, {**base, "quantity": 0},
                    {**base, "quantity": True}):
        assert client.post("/rentals", json=payload).status_code == 400, payload
    assert client.post("/rentals", json="nope").status_code == 400


def test_fleet_limit_conflict(client):
    _rental(client, qty=4)
    resp = client.post("/rentals", json={"customer_name": "B", "board_type": "inflatable",
                                         "date": "2026-12-27", "time": "09:00", "quantity": 3})
    assert resp.status_code == 409
    _rental(client, qty=2)                      # exactly fills the fleet
    _rental(client, board="hard", qty=4)        # other type unaffected
    _rental(client, time="11:00", qty=6)        # other slot unaffected


def test_availability(client):
    _rental(client, qty=4)
    got = client.get("/availability?board_type=inflatable&date=2026-12-27&time=09:00")
    assert got.get_json()["available"] == 2
    assert client.get("/availability?board_type=foil&date=2026-12-27&time=09:00").status_code == 400
    assert client.get("/availability").status_code == 400


def test_get_and_list_filters(client):
    a = _rental(client)
    _rental(client, board="race", time="11:00")
    assert client.get(f"/rentals/{a['id']}").get_json()["id"] == a["id"]
    assert len(client.get("/rentals?board_type=race").get_json()) == 1
    assert len(client.get("/rentals?status=booked").get_json()) == 2
    assert client.get("/rentals/999").status_code == 404


def test_complete_and_revenue(client):
    a = _rental(client, qty=3)
    _rental(client, board="race", time="11:00", hours=1)  # stays booked, no revenue
    done = client.post(f"/rentals/{a['id']}/complete")
    assert done.get_json()["status"] == "completed"
    assert client.get("/revenue").get_json() == {
        "completed_rentals": 1, "total_revenue": 4800, "boards_hired": 3}


def test_cancel_frees_boards(client):
    a = _rental(client, qty=6)
    assert client.post("/rentals", json={"customer_name": "B", "board_type": "inflatable",
                                         "date": "2026-12-27", "time": "09:00"}).status_code == 409
    assert client.post(f"/rentals/{a['id']}/cancel").get_json()["status"] == "cancelled"
    _rental(client, qty=6, customer="B")


def test_illegal_transitions(client):
    a = _rental(client)
    client.post(f"/rentals/{a['id']}/complete")
    assert client.post(f"/rentals/{a['id']}/complete").status_code == 409
    assert client.post(f"/rentals/{a['id']}/cancel").status_code == 409
    assert client.post("/rentals/999/complete").status_code == 404
    assert client.post("/rentals/999/cancel").status_code == 404


def test_fresh_app_is_empty(client):
    _rental(client)
    other = create_app().test_client()
    assert other.get("/rentals").get_json() == []
    assert other.get("/revenue").get_json()["total_revenue"] == 0
