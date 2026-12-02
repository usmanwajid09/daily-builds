"""Tests for the coffee_shop_api Flask app, using Flask's test client."""
import pytest

from coffee_shop_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _add_item(client, name="Latte", prices=None):
    return client.post(
        "/menu", json={"name": name, "prices": prices or {"small": 350, "medium": 450}}
    )


def _order(client, item_id, size="medium", quantity=2):
    return client.post("/orders", json={"item_id": item_id, "size": size, "quantity": quantity})


def test_menu_starts_empty(client):
    assert client.get("/menu").get_json() == []


def test_add_menu_item_returns_201(client):
    resp = _add_item(client)
    assert resp.status_code == 201
    assert resp.get_json()["prices"] == {"small": 350, "medium": 450}


def test_add_menu_item_rejects_bad_prices(client):
    assert client.post("/menu", json={"name": "X", "prices": {}}).status_code == 400
    assert client.post("/menu", json={"name": "X", "prices": {"huge": 100}}).status_code == 400
    assert client.post("/menu", json={"name": "X", "prices": {"small": -5}}).status_code == 400
    assert client.post("/menu", json={"prices": {"small": 100}}).status_code == 400


def test_get_menu_item_and_404(client):
    item_id = _add_item(client).get_json()["id"]
    assert client.get(f"/menu/{item_id}").get_json()["name"] == "Latte"
    assert client.get("/menu/999").status_code == 404


def test_place_order_computes_total(client):
    item_id = _add_item(client).get_json()["id"]
    resp = _order(client, item_id)
    assert resp.status_code == 201
    body = resp.get_json()
    assert body["unit_price"] == 450
    assert body["total"] == 900
    assert body["status"] == "placed"


def test_place_order_rejects_unknown_item_and_size(client):
    assert _order(client, 999).status_code == 404
    item_id = _add_item(client).get_json()["id"]
    assert _order(client, item_id, size="large").status_code == 400
    assert _order(client, item_id, quantity=0).status_code == 400
    assert _order(client, item_id, quantity=-1).status_code == 400


def test_status_flow_forward_only(client):
    item_id = _add_item(client).get_json()["id"]
    order_id = _order(client, item_id).get_json()["id"]
    assert client.patch(f"/orders/{order_id}/status", json={"status": "ready"}).status_code == 400
    for status in ("preparing", "ready", "picked_up"):
        resp = client.patch(f"/orders/{order_id}/status", json={"status": status})
        assert resp.status_code == 200
        assert resp.get_json()["status"] == status
    assert client.patch(f"/orders/{order_id}/status", json={"status": "ready"}).status_code == 400


def test_cancel_only_from_placed_or_preparing(client):
    item_id = _add_item(client).get_json()["id"]
    order_id = _order(client, item_id).get_json()["id"]
    resp = client.patch(f"/orders/{order_id}/status", json={"status": "cancelled"})
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "cancelled"
    second_id = _order(client, item_id).get_json()["id"]
    client.patch(f"/orders/{second_id}/status", json={"status": "preparing"})
    client.patch(f"/orders/{second_id}/status", json={"status": "ready"})
    assert client.patch(f"/orders/{second_id}/status", json={"status": "cancelled"}).status_code == 400


def test_list_orders_filter_by_status(client):
    item_id = _add_item(client).get_json()["id"]
    first = _order(client, item_id).get_json()["id"]
    _order(client, item_id)
    client.patch(f"/orders/{first}/status", json={"status": "preparing"})
    placed = client.get("/orders", query_string={"status": "placed"}).get_json()
    assert len(placed) == 1
    assert client.get("/orders", query_string={"status": "bogus"}).status_code == 400


def test_missing_order_returns_404(client):
    assert client.get("/orders/999").status_code == 404
    assert client.patch("/orders/999/status", json={"status": "ready"}).status_code == 404


def test_revenue_counts_only_picked_up(client):
    item_id = _add_item(client).get_json()["id"]
    first = _order(client, item_id, quantity=1).get_json()["id"]
    _order(client, item_id, quantity=1)
    for status in ("preparing", "ready", "picked_up"):
        client.patch(f"/orders/{first}/status", json={"status": status})
    revenue = client.get("/revenue").get_json()
    assert revenue["picked_up_orders"] == 1
    assert revenue["revenue"] == 450
    assert client.get("/revenue", query_string={"date": "not-a-date"}).status_code == 400
