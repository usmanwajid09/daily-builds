"""Tests for the tailor_api Flask app, using Flask's test client."""
import pytest

from tailor_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _customer(client):
    resp = client.post("/customers", json={"name": "Usman Wajid",
                                           "measurements": {"chest": 40, "waist": 34}})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def _order(client, customer_id, **overrides):
    payload = {"customer_id": customer_id, "garment_type": "shirt",
               "due_date": "2026-12-20"}
    payload.update(overrides)
    resp = client.post("/orders", json=payload)
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_prices_by_garment_type(client):
    prices = client.get("/prices").get_json()
    assert prices["shirt"] == 1500 and prices["suit"] == 8000


def test_create_and_fetch_customer(client):
    customer = _customer(client)
    assert customer["measurements"] == {"chest": 40, "waist": 34}
    assert client.get(f"/customers/{customer['id']}").get_json() == customer
    assert len(client.get("/customers").get_json()) == 1


def test_customer_validation(client):
    for payload in ({"name": "", "measurements": {"chest": 40}},
                    {"name": "U", "measurements": {}},
                    {"name": "U", "measurements": {"chest": 0}},
                    {"name": "U", "measurements": {"chest": "40"}},
                    {"name": "U"}):
        assert client.post("/customers", json=payload).status_code == 400
    assert client.get("/customers/99").status_code == 404


def test_update_measurements_merges(client):
    customer = _customer(client)
    resp = client.post(f"/customers/{customer['id']}/measurements",
                       json={"measurements": {"waist": 33, "sleeve": 25}})
    assert resp.get_json()["measurements"] == {"chest": 40, "waist": 33, "sleeve": 25}
    assert client.post(f"/customers/{customer['id']}/measurements",
                       json={"measurements": {}}).status_code == 400
    assert client.post("/customers/99/measurements",
                       json={"measurements": {"chest": 1}}).status_code == 404


def test_order_price_by_garment_and_quantity(client):
    order = _order(client, _customer(client)["id"],
                   garment_type="shalwar_kameez", quantity=2)
    assert order["unit_price"] == 2500 and order["total_price"] == 5000
    assert order["status"] == "received" and order["due_date"] == "2026-12-20"


def test_order_validation(client):
    cid = _customer(client)["id"]
    assert client.post("/orders", json={"customer_id": cid, "garment_type": "hat",
                                        "due_date": "2026-12-20"}).status_code == 400
    assert client.post("/orders", json={"customer_id": cid, "garment_type": "shirt",
                                        "due_date": "20-12-2026"}).status_code == 400
    assert client.post("/orders", json={"customer_id": cid, "garment_type": "shirt",
                                        "due_date": "2026-12-20", "quantity": 0}).status_code == 400
    assert client.post("/orders", json={"customer_id": "x", "garment_type": "shirt",
                                        "due_date": "2026-12-20"}).status_code == 400
    assert client.post("/orders", json={"customer_id": 99, "garment_type": "shirt",
                                        "due_date": "2026-12-20"}).status_code == 404


def test_order_status_flow(client):
    order = _order(client, _customer(client)["id"])
    for expected in ("cutting", "stitching", "ready", "delivered"):
        order = client.post(f"/orders/{order['id']}/advance").get_json()
        assert order["status"] == expected
    assert client.post(f"/orders/{order['id']}/advance").status_code == 409


def test_cancel_rules(client):
    cid = _customer(client)["id"]
    order = _order(client, cid)
    assert client.post(f"/orders/{order['id']}/cancel").get_json()["status"] == "cancelled"
    order2 = _order(client, cid)
    client.post(f"/orders/{order2['id']}/advance")
    client.post(f"/orders/{order2['id']}/advance")  # stitching: too late
    assert client.post(f"/orders/{order2['id']}/cancel").status_code == 409
    assert client.post("/orders/99/cancel").status_code == 404


def test_overdue_orders(client):
    cid = _customer(client)["id"]
    late = _order(client, cid, due_date="2026-12-10")
    _order(client, cid, due_date="2026-12-25")
    done = _order(client, cid, due_date="2026-12-01")
    for _ in range(4):
        client.post(f"/orders/{done['id']}/advance")
    overdue = client.get("/orders/overdue?as_of=2026-12-15").get_json()
    assert [o["id"] for o in overdue] == [late["id"]]


def test_overdue_requires_valid_as_of(client):
    assert client.get("/orders/overdue").status_code == 400
    assert client.get("/orders/overdue?as_of=nope").status_code == 400


def test_list_orders_filters(client):
    cid = _customer(client)["id"]
    order = _order(client, cid)
    assert [o["id"] for o in client.get(f"/orders?customer_id={cid}").get_json()] == [order["id"]]
    assert client.get("/orders?status=ready").get_json() == []
    assert client.get("/orders?status=bogus").status_code == 400
    assert client.get("/orders?customer_id=x").status_code == 400


def test_fetch_order_404(client):
    assert client.get("/orders/99").status_code == 404
    order = _order(client, _customer(client)["id"])
    assert client.get(f"/orders/{order['id']}").get_json()["id"] == order["id"]
