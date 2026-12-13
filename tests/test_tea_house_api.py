"""Tests for the tea_house_api Flask app, using Flask's test client."""
import pytest

from tea_house_api import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _tea(client, name="Doodh Patti", price=250):
    resp = client.post("/teas", json={"name": name, "price": price})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _table(client, number=4, seats=4):
    resp = client.post("/tables", json={"number": number, "seats": seats})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _booking(client, table_id, slot="17:00", party=3, day="2026-12-14"):
    return client.post("/bookings", json={"table_id": table_id, "customer_name": "Usman",
                                          "date": day, "time_slot": slot, "party_size": party})


def test_create_and_fetch_tea(client):
    tea = _tea(client)
    assert tea["price"] == 250.0 and tea["kind"] == "black"
    assert client.get(f"/teas/{tea['id']}").get_json() == tea
    assert len(client.get("/teas").get_json()) == 1


def test_tea_validation_and_duplicate(client):
    for payload in ({"name": " ", "price": 10}, {"name": "X", "price": 0},
                    {"name": "X", "price": "10"}):
        assert client.post("/teas", json=payload).status_code == 400
    _tea(client)
    assert client.post("/teas", json={"name": "doodh patti", "price": 1}).status_code == 409
    assert client.get("/teas/99").status_code == 404


def test_table_validation_and_duplicate(client):
    _table(client)
    assert client.post("/tables", json={"number": 4, "seats": 2}).status_code == 409
    assert client.post("/tables", json={"number": 0, "seats": 2}).status_code == 400
    assert client.post("/tables", json={"number": 5, "seats": 0}).status_code == 400
    assert len(client.get("/tables").get_json()) == 1


def test_booking_happy_path(client):
    table = _table(client)
    resp = _booking(client, table["id"])
    assert resp.status_code == 201
    booking = resp.get_json()
    assert booking["status"] == "booked" and booking["bill_total"] == 0
    assert client.get(f"/bookings/{booking['id']}").get_json()["id"] == booking["id"]


def test_slot_clash_conflict(client):
    table = _table(client)
    assert _booking(client, table["id"]).status_code == 201
    assert _booking(client, table["id"]).status_code == 409
    assert _booking(client, table["id"], slot="18:00").status_code == 201
    assert _booking(client, table["id"], day="2026-12-15").status_code == 201


def test_booking_validation(client):
    table = _table(client, seats=2)
    assert _booking(client, table["id"], party=3).status_code == 400
    assert _booking(client, table["id"], party=0).status_code == 400
    assert _booking(client, table["id"], slot="5pm").status_code == 400
    assert _booking(client, table["id"], day="14-12-2026").status_code == 400
    assert _booking(client, 99).status_code == 404


def test_orders_and_bill_total(client):
    doodh, green = _tea(client), _tea(client, name="Green Tea", price=200)
    table = _table(client)
    booking = _booking(client, table["id"]).get_json()
    resp = client.post(f"/bookings/{booking['id']}/orders", json={"items": [
        {"tea_id": doodh["id"], "quantity": 3}, {"tea_id": green["id"], "quantity": 1}]})
    assert resp.status_code == 201
    assert resp.get_json()["bill_total"] == 3 * 250 + 200
    bill = client.get(f"/bookings/{booking['id']}/bill").get_json()
    assert bill["total"] == 950.0 and len(bill["lines"]) == 2


def test_order_validation(client):
    tea, table = _tea(client), _table(client)
    booking = _booking(client, table["id"]).get_json()
    url = f"/bookings/{booking['id']}/orders"
    assert client.post(url, json={"items": []}).status_code == 400
    assert client.post(url, json={"items": [{"tea_id": tea["id"], "quantity": 0}]}).status_code == 400
    assert client.post(url, json={"items": [{"tea_id": 99, "quantity": 1}]}).status_code == 404
    assert client.post("/bookings/99/orders",
                       json={"items": [{"tea_id": tea["id"], "quantity": 1}]}).status_code == 404


def test_complete_booking_blocks_orders(client):
    tea, table = _tea(client), _table(client)
    booking = _booking(client, table["id"]).get_json()
    done = client.post(f"/bookings/{booking['id']}/complete")
    assert done.get_json()["status"] == "completed"
    assert client.post(f"/bookings/{booking['id']}/orders",
                       json={"items": [{"tea_id": tea["id"], "quantity": 1}]}).status_code == 409
    assert client.post(f"/bookings/{booking['id']}/cancel").status_code == 409


def test_cancel_frees_slot(client):
    table = _table(client)
    booking = _booking(client, table["id"]).get_json()
    assert client.post(f"/bookings/{booking['id']}/cancel").get_json()["status"] == "cancelled"
    assert _booking(client, table["id"]).status_code == 201


def test_missing_booking_404(client):
    assert client.get("/bookings/99").status_code == 404
    assert client.get("/bookings/99/bill").status_code == 404
    assert client.post("/bookings/99/complete").status_code == 404


def test_list_bookings(client):
    table = _table(client)
    _booking(client, table["id"])
    _booking(client, table["id"], slot="19:00")
    assert len(client.get("/bookings").get_json()) == 2
