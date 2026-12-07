"""Tests for the food_truck_api Flask app, using Flask's test client."""
import pytest

from food_truck_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _item(client, name="Smash Burger", price=650, **extra):
    resp = client.post("/menu", json={"name": name, "price": price, **extra})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _order(client, item_id, quantity=1, date="2026-12-20"):
    resp = client.post("/orders", json={"customer_name": "Usman", "date": date,
                                        "items": [{"item_id": item_id, "quantity": quantity}]})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_create_and_list_menu(client):
    item = _item(client)
    assert item["available"] is True and item["category"] == "main"
    assert client.get(f"/menu/{item['id']}").get_json() == item
    assert len(client.get("/menu").get_json()) == 1


def test_menu_validation_and_duplicate(client):
    _item(client)
    assert client.post("/menu", json={"name": "smash burger", "price": 1}).status_code == 409
    assert client.post("/menu", json={"name": "", "price": 1}).status_code == 400
    assert client.post("/menu", json={"name": "X", "price": -1}).status_code == 400
    assert client.post("/menu", json={"name": "X", "price": 1, "available": "yes"}).status_code == 400
    assert client.get("/menu/99").status_code == 404


def test_availability_toggle_and_filter(client):
    item = _item(client)
    resp = client.post(f"/menu/{item['id']}/availability", json={"available": False})
    assert resp.get_json()["available"] is False
    assert client.get("/menu?available=true").get_json() == []
    assert len(client.get("/menu?available=false").get_json()) == 1
    assert client.get("/menu?available=maybe").status_code == 400
    assert client.post(f"/menu/{item['id']}/availability", json={}).status_code == 400


def test_order_total(client):
    burger = _item(client)
    fries = _item(client, "Fries", 400)
    resp = client.post("/orders", json={"customer_name": "Usman", "date": "2026-12-20",
                                        "items": [{"item_id": burger["id"], "quantity": 2},
                                                  {"item_id": fries["id"], "quantity": 1}]})
    assert resp.status_code == 201
    assert resp.get_json()["total"] == 1700.0
    assert resp.get_json()["status"] == "pending"


def test_order_unavailable_item_409(client):
    item = _item(client, available=False)
    resp = client.post("/orders", json={"customer_name": "U", "date": "2026-12-20",
                                        "items": [{"item_id": item["id"], "quantity": 1}]})
    assert resp.status_code == 409


def test_order_validation(client):
    item = _item(client)
    base = {"customer_name": "U", "date": "2026-12-20",
            "items": [{"item_id": item["id"], "quantity": 1}]}
    assert client.post("/orders", json={**base, "customer_name": ""}).status_code == 400
    assert client.post("/orders", json={**base, "date": "nope"}).status_code == 400
    assert client.post("/orders", json={**base, "items": []}).status_code == 400
    assert client.post("/orders", json={**base, "items": [
        {"item_id": item["id"], "quantity": 0}]}).status_code == 400
    assert client.post("/orders", json={**base, "items": [
        {"item_id": 99, "quantity": 1}]}).status_code == 404


def test_order_status_flow(client):
    order = _order(client, _item(client)["id"])
    for expected in ("preparing", "ready", "served"):
        order = client.post(f"/orders/{order['id']}/advance").get_json()
        assert order["status"] == expected
    assert client.post(f"/orders/{order['id']}/advance").status_code == 409
    assert client.post(f"/orders/{order['id']}/cancel").status_code == 409


def test_cancel_order(client):
    order = _order(client, _item(client)["id"])
    assert client.post(f"/orders/{order['id']}/cancel").get_json()["status"] == "cancelled"
    assert client.get("/orders/99").status_code == 404


def test_location_schedule_and_overlap(client):
    slot = {"date": "2026-12-20", "location": "Liberty Market",
            "start_time": "12:00", "end_time": "22:00"}
    assert client.post("/locations", json=slot).status_code == 201
    assert client.post("/locations", json={**slot, "start_time": "18:00"}).status_code == 409
    assert client.post("/locations", json={**slot, "date": "2026-12-21"}).status_code == 201
    assert len(client.get("/locations?date=2026-12-20").get_json()) == 1


def test_location_validation(client):
    base = {"date": "2026-12-20", "location": "X",
            "start_time": "12:00", "end_time": "22:00"}
    assert client.post("/locations", json={**base, "end_time": "12:00"}).status_code == 400
    assert client.post("/locations", json={**base, "start_time": "noon"}).status_code == 400
    assert client.post("/locations", json={**base, "location": " "}).status_code == 400
    assert client.get("/locations?date=nope").status_code == 400


def test_daily_revenue_served_only(client):
    item = _item(client, price=500)
    served = _order(client, item["id"], quantity=2)
    _order(client, item["id"], quantity=1)  # still pending: not revenue
    _order(client, item["id"], quantity=1, date="2026-12-21")
    for _ in range(3):
        client.post(f"/orders/{served['id']}/advance")
    revenue = client.get("/revenue?date=2026-12-20").get_json()
    assert revenue == {"date": "2026-12-20", "served_orders": 1, "revenue": 1000.0}
    assert client.get("/revenue?date=2026-12-22").get_json()["revenue"] == 0


def test_revenue_and_order_list_validation(client):
    assert client.get("/revenue").status_code == 400
    _order(client, _item(client)["id"])
    assert len(client.get("/orders?date=2026-12-20&status=pending").get_json()) == 1
    assert client.get("/orders?status=bogus").status_code == 400
