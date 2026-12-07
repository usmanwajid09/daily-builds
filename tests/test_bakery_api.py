"""Tests for the bakery_api Flask app, using Flask's test client."""
import pytest

from bakery_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _item(client, name="Croissant", price=350, stock=10):
    resp = client.post("/items", json={"name": name, "price": price, "stock": stock})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _order(client, item_id, quantity=2):
    resp = client.post("/orders", json={"customer_name": "Usman",
                                        "items": [{"item_id": item_id, "quantity": quantity}]})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_create_and_fetch_item(client):
    item = _item(client)
    assert item == {"id": 1, "name": "Croissant", "price": 350, "stock": 10}
    assert client.get("/items/1").get_json() == item
    assert len(client.get("/items").get_json()) == 1


def test_create_item_validation(client):
    for payload in ({"name": " ", "price": 10}, {"name": "X", "price": 0},
                    {"name": "X", "price": "10"}, {"name": "X", "price": 10, "stock": -1},
                    {"name": "X", "price": 10, "stock": 1.5}):
        assert client.post("/items", json=payload).status_code == 400
    assert client.post("/items", json="nope").status_code == 400


def test_duplicate_item_name_conflict(client):
    _item(client)
    assert client.post("/items", json={"name": "croissant", "price": 1}).status_code == 409


def test_missing_item_404(client):
    assert client.get("/items/99").status_code == 404
    assert client.post("/items/99/restock", json={"quantity": 1}).status_code == 404


def test_restock(client):
    item = _item(client, stock=2)
    resp = client.post(f"/items/{item['id']}/restock", json={"quantity": 5})
    assert resp.get_json()["stock"] == 7
    assert client.post(f"/items/{item['id']}/restock", json={"quantity": 0}).status_code == 400


def test_low_stock(client):
    _item(client, "A", stock=2)
    _item(client, "B", stock=20)
    low = client.get("/items/low-stock?threshold=5").get_json()
    assert [i["name"] for i in low] == ["A"]
    assert client.get("/items/low-stock?threshold=-1").status_code == 400
    assert client.get("/items/low-stock?threshold=x").status_code == 400


def test_order_total_and_stock_decrement(client):
    a = _item(client, "A", price=100, stock=10)
    b = _item(client, "B", price=50, stock=10)
    resp = client.post("/orders", json={"customer_name": "Usman", "items": [
        {"item_id": a["id"], "quantity": 2}, {"item_id": b["id"], "quantity": 3}]})
    assert resp.status_code == 201
    order = resp.get_json()
    assert order["total"] == 350.0 and order["status"] == "pending"
    assert client.get(f"/items/{a['id']}").get_json()["stock"] == 8


def test_order_insufficient_stock_409_no_decrement(client):
    item = _item(client, stock=3)
    resp = client.post("/orders", json={"customer_name": "U", "items": [
        {"item_id": item["id"], "quantity": 2}, {"item_id": item["id"], "quantity": 2}]})
    assert resp.status_code == 409
    assert client.get(f"/items/{item['id']}").get_json()["stock"] == 3


def test_order_validation_and_unknown_item(client):
    item = _item(client)
    assert client.post("/orders", json={"customer_name": "", "items": [
        {"item_id": item["id"], "quantity": 1}]}).status_code == 400
    assert client.post("/orders", json={"customer_name": "U", "items": []}).status_code == 400
    assert client.post("/orders", json={"customer_name": "U", "items": [
        {"item_id": item["id"], "quantity": 0}]}).status_code == 400
    assert client.post("/orders", json={"customer_name": "U", "items": [
        {"item_id": 99, "quantity": 1}]}).status_code == 404


def test_order_status_flow(client):
    order = _order(client, _item(client)["id"])
    for expected in ("baking", "ready", "delivered"):
        order = client.post(f"/orders/{order['id']}/advance").get_json()
        assert order["status"] == expected
    assert client.post(f"/orders/{order['id']}/advance").status_code == 409


def test_cancel_restores_stock_and_blocks_late_cancel(client):
    item = _item(client, stock=5)
    order = _order(client, item["id"], quantity=2)
    cancelled = client.post(f"/orders/{order['id']}/cancel").get_json()
    assert cancelled["status"] == "cancelled"
    assert client.get(f"/items/{item['id']}").get_json()["stock"] == 5
    order2 = _order(client, item["id"], quantity=1)
    client.post(f"/orders/{order2['id']}/advance")
    client.post(f"/orders/{order2['id']}/advance")  # ready
    assert client.post(f"/orders/{order2['id']}/cancel").status_code == 409


def test_list_orders_filter_and_404(client):
    order = _order(client, _item(client)["id"])
    assert [o["id"] for o in client.get("/orders?status=pending").get_json()] == [order["id"]]
    assert client.get("/orders?status=ready").get_json() == []
    assert client.get("/orders?status=bogus").status_code == 400
    assert client.get("/orders/99").status_code == 404
    assert client.post("/orders/99/advance").status_code == 404
