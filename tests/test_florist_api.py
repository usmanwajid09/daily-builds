"""Tests for the florist_api Flask app, using Flask's test client."""
import pytest

from florist_api.florist_api import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _bouquet(client, name="Red Roses", price=3500, stock=5):
    resp = client.post("/bouquets", json={"name": name, "price": price, "stock": stock})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _slot(client, capacity=2, day="2026-12-14", time="10:00"):
    resp = client.post("/delivery-slots", json={"date": day, "time": time, "capacity": capacity})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _order(client, bouquet_id, quantity=1, slot_id=None):
    payload = {"customer_name": "Usman", "bouquet_id": bouquet_id, "quantity": quantity}
    if slot_id is not None:
        payload["delivery_slot_id"] = slot_id
    resp = client.post("/orders", json=payload)
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_create_and_fetch_bouquet(client):
    bouquet = _bouquet(client)
    assert bouquet == {"id": 1, "name": "Red Roses", "price": 3500, "stock": 5}
    assert client.get("/bouquets/1").get_json() == bouquet
    assert len(client.get("/bouquets").get_json()) == 1


def test_bouquet_validation(client):
    for payload in ({"name": " ", "price": 10}, {"name": "X", "price": 0},
                    {"name": "X", "price": "10"}, {"name": "X", "price": 10, "stock": -1},
                    {"name": "X", "price": 10, "stock": 1.5}, {"name": "X", "price": True}):
        assert client.post("/bouquets", json=payload).status_code == 400
    assert client.post("/bouquets", json="nope").status_code == 400


def test_duplicate_bouquet_conflict(client):
    _bouquet(client)
    assert client.post("/bouquets", json={"name": "red roses", "price": 1}).status_code == 409


def test_missing_bouquet_404(client):
    assert client.get("/bouquets/99").status_code == 404
    assert client.post("/bouquets/99/restock", json={"quantity": 1}).status_code == 404


def test_restock(client):
    bouquet = _bouquet(client, stock=1)
    assert client.post(f"/bouquets/{bouquet['id']}/restock",
                       json={"quantity": 4}).get_json()["stock"] == 5
    assert client.post(f"/bouquets/{bouquet['id']}/restock",
                       json={"quantity": 0}).status_code == 400


def test_create_slot_and_places_left(client):
    slot = _slot(client)
    assert slot["booked"] == 0 and slot["places_left"] == 2
    assert client.get(f"/delivery-slots/{slot['id']}").get_json() == slot


def test_slot_validation_and_duplicate(client):
    for payload in ({"date": "14-12-2026", "time": "10:00", "capacity": 1},
                    {"date": "2026-02-30", "time": "10:00", "capacity": 1},
                    {"date": "2026-12-14", "time": "25:00", "capacity": 1},
                    {"date": "2026-12-14", "time": "10:00", "capacity": 0}):
        assert client.post("/delivery-slots", json=payload).status_code == 400
    _slot(client)
    assert client.post("/delivery-slots", json={"date": "2026-12-14", "time": "10:00",
                                                "capacity": 5}).status_code == 409
    assert client.get("/delivery-slots/99").status_code == 404


def test_order_decrements_stock_and_totals(client):
    bouquet, slot = _bouquet(client), _slot(client)
    order = _order(client, bouquet["id"], quantity=2, slot_id=slot["id"])
    assert order["total"] == 7000 and order["status"] == "pending"
    assert client.get(f"/bouquets/{bouquet['id']}").get_json()["stock"] == 3
    assert client.get(f"/delivery-slots/{slot['id']}").get_json()["places_left"] == 1


def test_oversell_conflict(client):
    bouquet = _bouquet(client, stock=2)
    resp = client.post("/orders", json={"customer_name": "A", "bouquet_id": bouquet["id"],
                                        "quantity": 3})
    assert resp.status_code == 409
    assert client.get(f"/bouquets/{bouquet['id']}").get_json()["stock"] == 2


def test_full_slot_conflict(client):
    bouquet, slot = _bouquet(client, stock=10), _slot(client, capacity=1)
    _order(client, bouquet["id"], slot_id=slot["id"])
    resp = client.post("/orders", json={"customer_name": "B", "bouquet_id": bouquet["id"],
                                        "delivery_slot_id": slot["id"]})
    assert resp.status_code == 409


def test_order_validation_and_404s(client):
    bouquet = _bouquet(client)
    assert client.post("/orders", json={"customer_name": "", "bouquet_id": 1}).status_code == 400
    assert client.post("/orders", json={"customer_name": "A", "bouquet_id": 1,
                                        "quantity": 0}).status_code == 400
    assert client.post("/orders", json={"customer_name": "A", "bouquet_id": 99}).status_code == 404
    assert client.post("/orders", json={"customer_name": "A", "bouquet_id": bouquet["id"],
                                        "delivery_slot_id": 99}).status_code == 404
    assert client.get("/orders/99").status_code == 404


def test_advance_through_delivery(client):
    order = _order(client, _bouquet(client)["id"])
    for expected in ("arranging", "out_for_delivery", "delivered"):
        order = client.post(f"/orders/{order['id']}/advance").get_json()
        assert order["status"] == expected
    assert client.post(f"/orders/{order['id']}/advance").status_code == 409
    assert client.post(f"/orders/{order['id']}/cancel").status_code == 409


def test_cancel_restores_stock_and_slot(client):
    bouquet, slot = _bouquet(client, stock=3), _slot(client, capacity=1)
    order = _order(client, bouquet["id"], quantity=2, slot_id=slot["id"])
    assert client.post(f"/orders/{order['id']}/cancel").get_json()["status"] == "cancelled"
    assert client.get(f"/bouquets/{bouquet['id']}").get_json()["stock"] == 3
    assert client.get(f"/delivery-slots/{slot['id']}").get_json()["places_left"] == 1
    assert client.post(f"/orders/{order['id']}/cancel").status_code == 409


def test_list_filter_and_revenue(client):
    bouquet = _bouquet(client, stock=10)
    first, second = _order(client, bouquet["id"]), _order(client, bouquet["id"], quantity=2)
    for _ in range(3):
        client.post(f"/orders/{first['id']}/advance")
    assert [o["id"] for o in client.get("/orders?status=delivered").get_json()] == [first["id"]]
    assert client.get("/orders?status=bogus").status_code == 400
    assert client.get("/revenue").get_json() == {"delivered_orders": 1, "total_revenue": 3500}
    assert second["status"] == "pending"
