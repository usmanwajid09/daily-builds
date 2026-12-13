"""Tests for the juice_bar_api Flask app, using Flask's test client."""
import pytest

from juice_bar_api import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _juice(client, name="Mango Tango", price=400):
    resp = client.post("/juices", json={"name": name, "base_price": price,
                                        "ingredients": ["mango", "orange"]})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _customer(client, name="Usman"):
    resp = client.post("/customers", json={"name": name})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _order(client, juice_id, size="medium", qty=1, **extra):
    return client.post("/orders", json={**extra, "items": [
        {"juice_id": juice_id, "size": size, "quantity": qty}]})


def test_create_juice_size_prices(client):
    juice = _juice(client)
    assert juice["size_prices"] == {"small": 320.0, "medium": 400.0, "large": 560.0}
    assert client.get(f"/juices/{juice['id']}").get_json() == juice
    assert len(client.get("/juices").get_json()) == 1


def test_juice_validation_and_duplicate(client):
    for payload in ({"name": " ", "base_price": 10, "ingredients": ["a"]},
                    {"name": "X", "base_price": 0, "ingredients": ["a"]},
                    {"name": "X", "base_price": 10, "ingredients": []},
                    {"name": "X", "base_price": 10, "ingredients": [" "]}):
        assert client.post("/juices", json=payload).status_code == 400
    _juice(client)
    dup = client.post("/juices", json={"name": "mango tango", "base_price": 1,
                                       "ingredients": ["a"]})
    assert dup.status_code == 409
    assert client.get("/juices/99").status_code == 404


def test_customer_registration(client):
    customer = _customer(client)
    assert customer["loyalty_points"] == 0
    assert client.get(f"/customers/{customer['id']}").get_json() == customer
    assert client.post("/customers", json={"name": " "}).status_code == 400
    assert client.get("/customers/99").status_code == 404


def test_order_size_multiplier_total(client):
    juice = _juice(client)
    resp = _order(client, juice["id"], size="large", qty=2)
    assert resp.status_code == 201
    order = resp.get_json()
    assert order["subtotal"] == order["total"] == 1120.0
    assert order["earned_points"] == 0  # no customer attached


def test_loyalty_earn(client):
    juice, customer = _juice(client), _customer(client)
    order = _order(client, juice["id"], qty=2, customer_id=customer["id"]).get_json()
    assert order["total"] == 800.0 and order["earned_points"] == 80
    assert client.get(f"/customers/{customer['id']}").get_json()["loyalty_points"] == 80


def test_loyalty_redeem(client):
    juice, customer = _juice(client), _customer(client)
    _order(client, juice["id"], qty=2, customer_id=customer["id"])  # earns 80
    order = _order(client, juice["id"], customer_id=customer["id"],
                   redeem_points=50).get_json()
    assert order["total"] == 350.0 and order["redeemed_points"] == 50
    # 80 - 50 redeemed + 35 earned on 350 paid
    assert client.get(f"/customers/{customer['id']}").get_json()["loyalty_points"] == 65


def test_redeem_more_than_balance_conflict(client):
    juice, customer = _juice(client), _customer(client)
    resp = _order(client, juice["id"], customer_id=customer["id"], redeem_points=10)
    assert resp.status_code == 409


def test_redeem_validation(client):
    juice, customer = _juice(client), _customer(client)
    assert _order(client, juice["id"], redeem_points=10).status_code == 400
    assert _order(client, juice["id"], customer_id=customer["id"],
                  redeem_points=9999).status_code == 400
    assert _order(client, juice["id"], customer_id=99).status_code == 404


def test_order_validation(client):
    juice = _juice(client)
    assert _order(client, juice["id"], size="xl").status_code == 400
    assert _order(client, juice["id"], qty=0).status_code == 400
    assert _order(client, 99).status_code == 404
    assert client.post("/orders", json={"items": []}).status_code == 400
    assert _order(client, juice["id"], order_date="13/12/2026").status_code == 400


def test_daily_summary(client):
    juice, customer = _juice(client), _customer(client)
    _order(client, juice["id"], qty=2, customer_id=customer["id"], order_date="2026-12-13")
    _order(client, juice["id"], size="small", order_date="2026-12-13")
    _order(client, juice["id"], order_date="2026-12-14")
    summary = client.get("/summary/daily?date=2026-12-13").get_json()
    assert summary == {"date": "2026-12-13", "orders": 2, "revenue": 1120.0,
                       "points_earned": 80, "points_redeemed": 0}


def test_daily_summary_bad_date(client):
    assert client.get("/summary/daily?date=nope").status_code == 400
    empty = client.get("/summary/daily?date=2026-01-01").get_json()
    assert empty["orders"] == 0 and empty["revenue"] == 0


def test_list_and_fetch_orders(client):
    juice = _juice(client)
    order = _order(client, juice["id"]).get_json()
    assert client.get(f"/orders/{order['id']}").get_json()["id"] == order["id"]
    assert len(client.get("/orders").get_json()) == 1
    assert client.get("/orders/99").status_code == 404
