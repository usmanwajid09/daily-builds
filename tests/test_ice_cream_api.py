"""Tests for the ice_cream_api Flask app, using Flask's test client."""
import pytest

from ice_cream_api import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _flavour(client, name="Chocolate", price=180, stock=20):
    resp = client.post("/flavours", json={"name": name, "price_per_scoop": price,
                                          "stock_scoops": stock})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _order(client, flavour_id, scoops=1, **extra):
    return client.post("/orders", json={"customer_name": "Usman", **extra,
                                        "scoops": [{"flavour_id": flavour_id, "scoops": scoops}]})


def test_create_and_fetch_flavour(client):
    flavour = _flavour(client)
    assert flavour["stock_scoops"] == 20 and flavour["sold_scoops"] == 0
    assert client.get(f"/flavours/{flavour['id']}").get_json() == flavour
    assert len(client.get("/flavours").get_json()) == 1


def test_flavour_validation_and_duplicate(client):
    for payload in ({"name": " ", "price_per_scoop": 10},
                    {"name": "X", "price_per_scoop": 0},
                    {"name": "X", "price_per_scoop": 10, "stock_scoops": -1},
                    {"name": "X", "price_per_scoop": 10, "stock_scoops": 1.5}):
        assert client.post("/flavours", json=payload).status_code == 400
    _flavour(client)
    dup = client.post("/flavours", json={"name": "chocolate", "price_per_scoop": 1})
    assert dup.status_code == 409
    assert client.get("/flavours/99").status_code == 404


def test_restock(client):
    flavour = _flavour(client, stock=2)
    resp = client.post(f"/flavours/{flavour['id']}/restock", json={"scoops": 10})
    assert resp.get_json()["stock_scoops"] == 12
    assert client.post(f"/flavours/{flavour['id']}/restock", json={"scoops": 0}).status_code == 400
    assert client.post("/flavours/99/restock", json={"scoops": 1}).status_code == 404


def test_menu_prices(client):
    menu = client.get("/menu").get_json()
    assert menu["cones"] == {"cup": 0, "wafer": 20, "sugar": 40}
    assert menu["toppings"]["sprinkles"] == 30


def test_order_total_with_cone_and_toppings(client):
    choc = _flavour(client)
    mango = _flavour(client, name="Mango", price=200, stock=5)
    resp = client.post("/orders", json={
        "customer_name": "Usman", "cone_type": "sugar",
        "toppings": ["sprinkles", "chocolate_sauce"],
        "scoops": [{"flavour_id": choc["id"], "scoops": 2},
                   {"flavour_id": mango["id"], "scoops": 1}]})
    assert resp.status_code == 201
    order = resp.get_json()
    assert order["total"] == 40 + 30 + 50 + 2 * 180 + 200
    assert client.get(f"/flavours/{choc['id']}").get_json()["stock_scoops"] == 18


def test_default_cone_is_wafer(client):
    flavour = _flavour(client)
    order = _order(client, flavour["id"]).get_json()
    assert order["cone_type"] == "wafer" and order["total"] == 180 + 20


def test_sold_out_conflict_keeps_stock(client):
    flavour = _flavour(client, stock=2)
    assert _order(client, flavour["id"], scoops=3).status_code == 409
    assert client.get(f"/flavours/{flavour['id']}").get_json()["stock_scoops"] == 2
    assert _order(client, flavour["id"], scoops=2).status_code == 201
    assert _order(client, flavour["id"], scoops=1).status_code == 409


def test_order_validation(client):
    flavour = _flavour(client)
    assert _order(client, flavour["id"], cone_type="gold").status_code == 400
    assert _order(client, flavour["id"], toppings=["gold"]).status_code == 400
    assert _order(client, flavour["id"], toppings=["nuts", "nuts"]).status_code == 400
    assert _order(client, flavour["id"], scoops=0).status_code == 400
    assert _order(client, 99).status_code == 404
    assert client.post("/orders", json={"customer_name": "U", "scoops": []}).status_code == 400


def test_cancel_restores_scoops(client):
    flavour = _flavour(client, stock=5)
    order = _order(client, flavour["id"], scoops=2).get_json()
    cancelled = client.post(f"/orders/{order['id']}/cancel")
    assert cancelled.get_json()["status"] == "cancelled"
    after = client.get(f"/flavours/{flavour['id']}").get_json()
    assert after["stock_scoops"] == 5 and after["sold_scoops"] == 0
    assert client.post(f"/orders/{order['id']}/cancel").status_code == 409
    assert client.post("/orders/99/cancel").status_code == 404


def test_bestsellers_ranking_and_revenue(client):
    choc = _flavour(client)
    mango = _flavour(client, name="Mango", price=200, stock=10)
    _order(client, mango["id"], scoops=3, cone_type="cup")
    _order(client, choc["id"], scoops=1, cone_type="cup")
    summary = client.get("/summary/bestsellers").get_json()
    assert [b["name"] for b in summary["bestsellers"]] == ["Mango", "Chocolate"]
    assert summary["total_scoops_sold"] == 4
    assert summary["revenue"] == 3 * 200 + 180


def test_list_and_fetch_orders(client):
    flavour = _flavour(client)
    order = _order(client, flavour["id"]).get_json()
    assert client.get(f"/orders/{order['id']}").get_json()["id"] == order["id"]
    assert len(client.get("/orders").get_json()) == 1
    assert client.get("/orders/99").status_code == 404


def test_merged_scoop_lines_cannot_oversell(client):
    flavour = _flavour(client, stock=3)
    resp = client.post("/orders", json={"customer_name": "U", "scoops": [
        {"flavour_id": flavour["id"], "scoops": 2},
        {"flavour_id": flavour["id"], "scoops": 2}]})
    assert resp.status_code == 409
