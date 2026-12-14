"""Tests for the donut_shop_api Flask app, using Flask's test client."""
import pytest

from donut_shop_api import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _donut(client, name="Glazed", price=150, stock=120):
    resp = client.post("/donuts", json={"name": name, "price": price, "stock": stock})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _order(client, donut_id, qty=1):
    return client.post("/orders", json={"customer_name": "Usman",
                                        "items": [{"donut_id": donut_id, "quantity": qty}]})


def _preorder(client, donut_id, qty, slot="09:00", day="2026-12-14"):
    return client.post("/preorders", json={
        "customer_name": "Usman", "pickup_date": day, "pickup_slot": slot,
        "items": [{"donut_id": donut_id, "quantity": qty}]})


def test_create_and_fetch_donut(client):
    donut = _donut(client)
    assert donut == {"id": 1, "name": "Glazed", "price": 150.0, "stock": 120}
    assert client.get("/donuts/1").get_json() == donut
    assert len(client.get("/donuts").get_json()) == 1


def test_donut_validation_and_duplicate(client):
    for payload in ({"name": " ", "price": 10}, {"name": "X", "price": 0},
                    {"name": "X", "price": 10, "stock": -1},
                    {"name": "X", "price": 10, "stock": 1.5}):
        assert client.post("/donuts", json=payload).status_code == 400
    _donut(client)
    assert client.post("/donuts", json={"name": "glazed", "price": 1}).status_code == 409
    assert client.get("/donuts/99").status_code == 404


def test_restock_batch(client):
    donut = _donut(client, stock=10)
    resp = client.post(f"/donuts/{donut['id']}/restock", json={"quantity": 24})
    assert resp.get_json()["stock"] == 34
    assert client.post(f"/donuts/{donut['id']}/restock", json={"quantity": 0}).status_code == 400
    assert client.post("/donuts/99/restock", json={"quantity": 1}).status_code == 404


def test_dozen_pricing_discount(client):
    donut = _donut(client)
    order = _order(client, donut["id"], qty=12).get_json()
    assert order["total"] == 10 * 150  # dozen charged as 10
    assert order["dozen_discount"] == 2 * 150


def test_dozen_plus_remainder_pricing(client):
    donut = _donut(client)
    order = _order(client, donut["id"], qty=25).get_json()
    assert order["total"] == (2 * 10 + 1) * 150
    assert client.get(f"/donuts/{donut['id']}").get_json()["stock"] == 120 - 25


def test_oversell_conflict(client):
    donut = _donut(client, stock=5)
    assert _order(client, donut["id"], qty=6).status_code == 409
    assert client.get(f"/donuts/{donut['id']}").get_json()["stock"] == 5


def test_order_validation(client):
    donut = _donut(client)
    assert _order(client, donut["id"], qty=0).status_code == 400
    assert _order(client, 99).status_code == 404
    assert client.post("/orders", json={"customer_name": " ", "items": [
        {"donut_id": donut["id"], "quantity": 1}]}).status_code == 400
    assert client.post("/orders", json={"customer_name": "U", "items": []}).status_code == 400


def test_preorder_reserves_stock_and_dozen_price(client):
    donut = _donut(client)
    resp = _preorder(client, donut["id"], qty=24)
    assert resp.status_code == 201
    preorder = resp.get_json()
    assert preorder["status"] == "pending" and preorder["total"] == 20 * 150
    assert client.get(f"/donuts/{donut['id']}").get_json()["stock"] == 96
    assert client.get(f"/preorders/{preorder['id']}").get_json()["id"] == preorder["id"]


def test_preorder_slot_capacity_conflict(client):
    donut = _donut(client, stock=500)
    assert _preorder(client, donut["id"], qty=48).status_code == 201
    assert _preorder(client, donut["id"], qty=24).status_code == 409  # 48+24 > 60
    assert _preorder(client, donut["id"], qty=12).status_code == 201  # exactly 60
    assert _preorder(client, donut["id"], qty=1, slot="10:00").status_code == 201


def test_preorder_validation(client):
    donut = _donut(client)
    assert _preorder(client, donut["id"], qty=1, slot="9am").status_code == 400
    assert _preorder(client, donut["id"], qty=1, day="14-12-2026").status_code == 400
    assert _preorder(client, 99, qty=1).status_code == 404
    assert client.get("/preorders/99").status_code == 404


def test_cancel_preorder_releases_stock_and_slot(client):
    donut = _donut(client, stock=500)
    preorder = _preorder(client, donut["id"], qty=60).get_json()
    assert _preorder(client, donut["id"], qty=1).status_code == 409
    cancelled = client.post(f"/preorders/{preorder['id']}/cancel")
    assert cancelled.get_json()["status"] == "cancelled"
    assert client.get(f"/donuts/{donut['id']}").get_json()["stock"] == 500
    assert _preorder(client, donut["id"], qty=60).status_code == 201
    assert client.post(f"/preorders/{preorder['id']}/cancel").status_code == 409


def test_complete_preorder(client):
    donut = _donut(client)
    preorder = _preorder(client, donut["id"], qty=6).get_json()
    done = client.post(f"/preorders/{preorder['id']}/complete")
    assert done.get_json()["status"] == "completed"
    assert client.post(f"/preorders/{preorder['id']}/complete").status_code == 409
    assert client.post("/preorders/99/complete").status_code == 404


def test_summary_revenue(client):
    glazed = _donut(client)
    choc = _donut(client, name="Chocolate Frosted", price=180, stock=60)
    _order(client, glazed["id"], qty=12)                       # 1500
    _preorder(client, choc["id"], qty=3)                      # 540
    cancelled = _preorder(client, glazed["id"], qty=12, slot="11:00").get_json()
    client.post(f"/preorders/{cancelled['id']}/cancel")       # excluded
    summary = client.get("/summary").get_json()
    assert summary["revenue"] == 2040.0
    assert summary["donuts_sold"] == 15
    assert summary["pending_preorders"] == 1
    assert len(client.get("/orders").get_json()) == 1
    assert len(client.get("/preorders").get_json()) == 2
