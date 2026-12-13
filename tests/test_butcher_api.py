"""Tests for the butcher_api Flask app, using Flask's test client."""
import pytest

from butcher_api import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _cut(client, name="Beef Steak", price=2400, stock=10):
    resp = client.post("/cuts", json={"name": name, "price_per_kg": price, "stock_kg": stock})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _order(client, cut_id, weight=1.5, customer="Usman"):
    return client.post("/orders", json={"customer_name": customer,
                                        "items": [{"cut_id": cut_id, "weight_kg": weight}]})


def test_create_and_fetch_cut(client):
    cut = _cut(client)
    assert cut == {"id": 1, "name": "Beef Steak", "price_per_kg": 2400.0, "stock_kg": 10.0}
    assert client.get("/cuts/1").get_json() == cut
    assert len(client.get("/cuts").get_json()) == 1


def test_create_cut_validation(client):
    for payload in ({"name": " ", "price_per_kg": 10}, {"name": "X", "price_per_kg": 0},
                    {"name": "X", "price_per_kg": "10"}, {"name": "X", "price_per_kg": 10,
                                                          "stock_kg": -1}):
        assert client.post("/cuts", json=payload).status_code == 400
    assert client.post("/cuts", json="nope").status_code == 400


def test_duplicate_cut_conflict(client):
    _cut(client)
    resp = client.post("/cuts", json={"name": "beef steak", "price_per_kg": 100})
    assert resp.status_code == 409


def test_get_missing_cut_404(client):
    assert client.get("/cuts/99").status_code == 404


def test_restock(client):
    cut = _cut(client, stock=2)
    resp = client.post(f"/cuts/{cut['id']}/restock", json={"kg": 3.5})
    assert resp.get_json()["stock_kg"] == 5.5
    assert client.post(f"/cuts/{cut['id']}/restock", json={"kg": 0}).status_code == 400
    assert client.post("/cuts/99/restock", json={"kg": 1}).status_code == 404


def test_order_total_and_stock_decrement(client):
    beef = _cut(client)
    chicken = _cut(client, name="Chicken Breast", price=1100, stock=8)
    resp = client.post("/orders", json={"customer_name": "Usman", "items": [
        {"cut_id": beef["id"], "weight_kg": 1.5}, {"cut_id": chicken["id"], "weight_kg": 2}]})
    assert resp.status_code == 201
    order = resp.get_json()
    assert order["total"] == 1.5 * 2400 + 2 * 1100
    assert order["status"] == "pending"
    assert client.get(f"/cuts/{beef['id']}").get_json()["stock_kg"] == 8.5
    assert client.get(f"/orders/{order['id']}").get_json()["total"] == order["total"]


def test_oversell_conflict_keeps_stock(client):
    cut = _cut(client, stock=2)
    assert _order(client, cut["id"], weight=2.5).status_code == 409
    assert client.get(f"/cuts/{cut['id']}").get_json()["stock_kg"] == 2.0


def test_order_validation(client):
    cut = _cut(client)
    assert _order(client, cut["id"], weight=0).status_code == 400
    assert _order(client, cut["id"], weight="1").status_code == 400
    assert client.post("/orders", json={"customer_name": " ", "items": [
        {"cut_id": cut["id"], "weight_kg": 1}]}).status_code == 400
    assert client.post("/orders", json={"customer_name": "U", "items": []}).status_code == 400


def test_order_unknown_cut_404(client):
    assert _order(client, 99).status_code == 404
    assert client.get("/orders/99").status_code == 404


def test_complete_order(client):
    cut = _cut(client)
    order = _order(client, cut["id"]).get_json()
    done = client.post(f"/orders/{order['id']}/complete")
    assert done.get_json()["status"] == "completed"
    assert client.post(f"/orders/{order['id']}/complete").status_code == 409
    assert client.post(f"/orders/{order['id']}/cancel").status_code == 409


def test_cancel_restores_stock(client):
    cut = _cut(client, stock=5)
    order = _order(client, cut["id"], weight=2).get_json()
    assert client.get(f"/cuts/{cut['id']}").get_json()["stock_kg"] == 3.0
    cancelled = client.post(f"/orders/{order['id']}/cancel")
    assert cancelled.get_json()["status"] == "cancelled"
    assert client.get(f"/cuts/{cut['id']}").get_json()["stock_kg"] == 5.0


def test_repeated_cut_lines_merge(client):
    cut = _cut(client, stock=3)
    resp = client.post("/orders", json={"customer_name": "U", "items": [
        {"cut_id": cut["id"], "weight_kg": 1}, {"cut_id": cut["id"], "weight_kg": 2.5}]})
    assert resp.status_code == 409  # merged 3.5kg exceeds 3kg stock


def test_summary(client):
    beef = _cut(client)
    done = _order(client, beef["id"], weight=2).get_json()
    client.post(f"/orders/{done['id']}/complete")
    _order(client, beef["id"], weight=1)
    summary = client.get("/summary").get_json()
    assert summary["completed_orders"] == 1
    assert summary["pending_orders"] == 1
    assert summary["revenue"] == 4800.0
    assert summary["stock_value"] == 7 * 2400
