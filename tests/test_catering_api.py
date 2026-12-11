"""Tests for catering_api, using Flask's test client."""
import pytest

from catering_api.app import create_app, order_total


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _order(client, **over):
    payload = {"customer": "Hannah", "event_date": "2027-06-12",
               "menu": "premium", "guests": 80, **over}
    return client.post("/orders", json=payload)


def test_order_total():
    assert order_total("standard", 10) == 180.00
    assert order_total("premium", 80) == 2560.00
    with pytest.raises(ValueError):
        order_total("deluxe", 10)
    with pytest.raises(ValueError):
        order_total("standard", 0)


def test_menus_listing(client):
    menus = client.get("/menus").get_json()
    assert menus["standard"]["per_head"] == 18.00
    assert menus["premium"]["deposit_fraction"] == 0.30


def test_place_order(client):
    resp = _order(client)
    assert resp.status_code == 201
    order = resp.get_json()
    assert order["total"] == 2560.00
    assert order["deposit_due"] == 768.00
    assert order["deposit_paid"] == 0 and order["balance_due"] == 2560.00
    assert order["status"] == "pending_deposit"
    assert client.get(f"/orders/{order['id']}").get_json() == order
    assert client.get("/orders/99").status_code == 404


def test_place_order_validation(client):
    assert _order(client, customer=" ").status_code == 400
    assert _order(client, event_date="12/06/2027").status_code == 400
    assert _order(client, event_date=None).status_code == 400
    assert _order(client, menu="deluxe").status_code == 400
    assert _order(client, guests=0).status_code == 400
    assert _order(client, guests="80").status_code == 400
    assert client.post("/orders", json="nope").status_code == 400


def test_deposit_confirms_order(client):
    order = _order(client).get_json()
    partial = client.post(f"/orders/{order['id']}/deposit",
                          json={"amount": 500}).get_json()
    assert partial["status"] == "pending_deposit"
    assert partial["balance_due"] == 2060.00
    confirmed = client.post(f"/orders/{order['id']}/deposit",
                            json={"amount": 268}).get_json()
    assert confirmed["status"] == "confirmed"
    assert confirmed["deposit_paid"] == 768.00


def test_deposit_validation_and_overpayment(client):
    order = _order(client).get_json()
    assert client.post(f"/orders/{order['id']}/deposit",
                       json={"amount": 0}).status_code == 400
    assert client.post(f"/orders/{order['id']}/deposit",
                       json={}).status_code == 400
    assert client.post(f"/orders/{order['id']}/deposit",
                       json={"amount": 2560.01}).status_code == 409
    assert client.post("/orders/99/deposit",
                       json={"amount": 10}).status_code == 404
    # Paying the full total in one go is allowed.
    paid = client.post(f"/orders/{order['id']}/deposit",
                       json={"amount": 2560}).get_json()
    assert paid["balance_due"] == 0 and paid["status"] == "confirmed"


def test_advance_requires_deposit_then_flows(client):
    order = _order(client).get_json()
    assert client.post(f"/orders/{order['id']}/advance").status_code == 409
    client.post(f"/orders/{order['id']}/deposit", json={"amount": 768})
    for expected in ("preparing", "delivered", "completed"):
        resp = client.post(f"/orders/{order['id']}/advance")
        assert resp.get_json()["status"] == expected
    assert client.post(f"/orders/{order['id']}/advance").status_code == 409
    assert client.post("/orders/99/advance").status_code == 404


def test_cancel_rules(client):
    order = _order(client).get_json()
    assert client.post(f"/orders/{order['id']}/cancel").get_json()["status"] \
        == "cancelled"
    assert client.post(f"/orders/{order['id']}/cancel").status_code == 409
    assert client.post(f"/orders/{order['id']}/deposit",
                       json={"amount": 10}).status_code == 409
    delivered = _order(client, customer="Omar").get_json()
    client.post(f"/orders/{delivered['id']}/deposit", json={"amount": 768})
    client.post(f"/orders/{delivered['id']}/advance")
    client.post(f"/orders/{delivered['id']}/advance")
    assert client.post(f"/orders/{delivered['id']}/cancel").status_code == 409
    assert client.post("/orders/99/cancel").status_code == 404


def test_upcoming_sorted_and_excludes_closed(client):
    _order(client, customer="Later", event_date="2027-09-01")
    _order(client, customer="Sooner", event_date="2027-03-15")
    cancelled = _order(client, customer="Gone",
                       event_date="2027-01-10").get_json()
    client.post(f"/orders/{cancelled['id']}/cancel")
    upcoming = client.get("/upcoming").get_json()
    assert [o["customer"] for o in upcoming] == ["Sooner", "Later"]


def test_list_orders_filter(client):
    _order(client)
    second = _order(client, customer="Omar", menu="standard",
                    guests=10).get_json()
    client.post(f"/orders/{second['id']}/deposit", json={"amount": 54})
    confirmed = client.get("/orders?status=confirmed").get_json()
    assert [o["customer"] for o in confirmed] == ["Omar"]
    assert client.get("/orders?status=nope").status_code == 400
    assert len(client.get("/orders").get_json()) == 2


def test_revenue(client):
    first = _order(client).get_json()  # £2560, deposit £768
    client.post(f"/orders/{first['id']}/deposit", json={"amount": 768})
    second = _order(client, customer="Omar", menu="standard",
                    guests=10).get_json()  # £180, cancelled below
    client.post(f"/orders/{second['id']}/deposit", json={"amount": 54})
    client.post(f"/orders/{second['id']}/cancel")
    assert client.get("/revenue").get_json() == {
        "orders": 1, "total_booked": 2560.00,
        "deposits_collected": 768.00, "balance_outstanding": 1792.00}


def test_vegetarian_menu_pricing(client):
    order = _order(client, menu="vegetarian", guests=25).get_json()
    assert order["per_head"] == 20.00 and order["total"] == 500.00
    assert order["deposit_due"] == 150.00
