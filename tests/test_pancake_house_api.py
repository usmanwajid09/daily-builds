"""Tests for the pancake_house_api Flask app, using Flask's test client."""
import pytest

from pancake_house_api.pancake_house_api import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _pancake(client, name="Buttermilk", price=120):
    resp = client.post("/menu/pancakes", json={"name": name, "price": price})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _topping(client, name="Maple syrup", price=80):
    resp = client.post("/menu/toppings", json={"name": name, "price": price})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _order(client, pancake_id, stack=3, topping_ids=None):
    resp = client.post("/orders", json={"customer_name": "Usman",
                                        "pancake_id": pancake_id,
                                        "stack_size": stack,
                                        "topping_ids": topping_ids or []})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_create_and_fetch_menu(client):
    pancake = _pancake(client)
    topping = _topping(client)
    assert client.get(f"/menu/pancakes/{pancake['id']}").get_json() == pancake
    assert client.get(f"/menu/toppings/{topping['id']}").get_json() == topping
    menu = client.get("/menu").get_json()
    assert len(menu["pancakes"]) == 1 and len(menu["toppings"]) == 1


def test_menu_item_validation(client):
    for payload in ({"name": " ", "price": 10}, {"name": "X", "price": 0},
                    {"name": "X", "price": "10"}, {"name": "X"},
                    {"price": 10}, {"name": "X", "price": True}):
        assert client.post("/menu/pancakes", json=payload).status_code == 400
        assert client.post("/menu/toppings", json=payload).status_code == 400
    assert client.post("/menu/pancakes", json="nope").status_code == 400


def test_duplicate_menu_names_conflict(client):
    _pancake(client)
    _topping(client)
    assert client.post("/menu/pancakes",
                       json={"name": "buttermilk", "price": 1}).status_code == 409
    assert client.post("/menu/toppings",
                       json={"name": "MAPLE SYRUP", "price": 1}).status_code == 409


def test_missing_menu_items_404(client):
    assert client.get("/menu/pancakes/99").status_code == 404
    assert client.get("/menu/toppings/99").status_code == 404
    assert client.get("/orders/99").status_code == 404


def test_order_pricing_stack_plus_toppings(client):
    pancake = _pancake(client, price=120)
    syrup = _topping(client, price=80)
    berries = _topping(client, "Berries", 100)
    order = _order(client, pancake["id"], stack=4,
                   topping_ids=[syrup["id"], berries["id"]])
    assert order["total"] == 4 * 120 + 80 + 100
    assert order["status"] == "placed"
    assert order["toppings"] == ["Maple syrup", "Berries"]


def test_order_default_stack_size(client):
    pancake = _pancake(client, price=100)
    resp = client.post("/orders", json={"customer_name": "Usman",
                                        "pancake_id": pancake["id"]})
    assert resp.get_json()["stack_size"] == 3
    assert resp.get_json()["total"] == 300


def test_order_validation(client):
    pancake = _pancake(client)
    base = {"customer_name": "Usman", "pancake_id": pancake["id"]}
    for payload in ({**base, "customer_name": " "}, {**base, "stack_size": 0},
                    {**base, "stack_size": 11}, {**base, "stack_size": 2.5},
                    {**base, "topping_ids": "x"}, {**base, "topping_ids": [1, 1]},
                    {"customer_name": "Usman"}, {"customer_name": "Usman",
                                                 "pancake_id": "1"}):
        assert client.post("/orders", json=payload).status_code == 400, payload


def test_order_unknown_pancake_or_topping_404(client):
    pancake = _pancake(client)
    assert client.post("/orders", json={"customer_name": "U",
                                        "pancake_id": 99}).status_code == 404
    assert client.post("/orders", json={"customer_name": "U",
                                        "pancake_id": pancake["id"],
                                        "topping_ids": [99]}).status_code == 404


def test_status_flow_and_terminal_conflict(client):
    order = _order(client, _pancake(client)["id"])
    assert client.post(f"/orders/{order['id']}/advance").get_json()["status"] == "cooking"
    assert client.post(f"/orders/{order['id']}/advance").get_json()["status"] == "served"
    assert client.post(f"/orders/{order['id']}/advance").status_code == 409
    assert client.post("/orders/99/advance").status_code == 404


def test_cancel_only_placed(client):
    pancake = _pancake(client)
    first = _order(client, pancake["id"])
    assert client.post(f"/orders/{first['id']}/cancel").get_json()["status"] == "cancelled"
    assert client.post(f"/orders/{first['id']}/advance").status_code == 409
    second = _order(client, pancake["id"])
    client.post(f"/orders/{second['id']}/advance")
    assert client.post(f"/orders/{second['id']}/cancel").status_code == 409


def test_list_orders_status_filter(client):
    pancake = _pancake(client)
    _order(client, pancake["id"])
    second = _order(client, pancake["id"])
    client.post(f"/orders/{second['id']}/advance")
    assert len(client.get("/orders").get_json()) == 2
    assert len(client.get("/orders?status=placed").get_json()) == 1
    assert len(client.get("/orders?status=cooking").get_json()) == 1
    assert client.get("/orders?status=flying").status_code == 400


def test_daily_revenue_counts_served_only(client):
    pancake = _pancake(client, price=100)
    served = _order(client, pancake["id"], stack=2)
    _order(client, pancake["id"], stack=5)  # stays placed, not counted
    for _ in range(2):
        client.post(f"/orders/{served['id']}/advance")
    revenue = client.get("/revenue/daily").get_json()
    assert revenue["served_orders"] == 1
    assert revenue["revenue"] == 200


def test_daily_revenue_other_day_and_bad_date(client):
    revenue = client.get("/revenue/daily?date=2000-01-01").get_json()
    assert revenue == {"date": "2000-01-01", "served_orders": 0, "revenue": 0}
    assert client.get("/revenue/daily?date=14-12-2026").status_code == 400


def test_error_shape(client):
    resp = client.get("/orders/99")
    assert resp.status_code == 404
    assert "error" in resp.get_json()
