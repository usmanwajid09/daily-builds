"""Tests for laundry_pickup_api, using Flask's test client."""
import pytest

from laundry_pickup_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _order(client, **over):
    payload = {"customer_name": "Usman", "items": 10, "weight_kg": 4}
    payload.update(over)
    resp = client.post("/orders", json=payload)
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_create_order_pricing_default_wash(client):
    order = _order(client)
    assert order["status"] == "received" and order["service"] == "wash"
    assert order["total"] == 800  # 4kg * 200


def test_create_order_dry_clean_pricing(client):
    assert _order(client, service="dry_clean", weight_kg=2.5)["total"] == 1250


def test_pricing_endpoint(client):
    data = client.get("/pricing").get_json()
    assert data["rates_per_kg"]["wash_iron"] == 300 and data["currency"] == "PKR"


def test_create_validation(client):
    for payload in ({"items": 1, "weight_kg": 1}, {"customer_name": " ", "items": 1, "weight_kg": 1},
                    {"customer_name": "A", "items": 0, "weight_kg": 1},
                    {"customer_name": "A", "items": 1.5, "weight_kg": 1},
                    {"customer_name": "A", "items": 1, "weight_kg": 0},
                    {"customer_name": "A", "items": 1, "weight_kg": 101},
                    {"customer_name": "A", "items": 1, "weight_kg": "2"},
                    {"customer_name": "A", "items": 1, "weight_kg": 1, "service": "steam"}):
        assert client.post("/orders", json=payload).status_code == 400, payload
    assert client.post("/orders", json="nope").status_code == 400


def test_fetch_and_missing(client):
    order = _order(client)
    assert client.get(f"/orders/{order['id']}").get_json() == order
    assert client.get("/orders/99").status_code == 404


def test_status_flow_to_delivered(client):
    order = _order(client)
    for expected in ("washing", "ready", "delivered"):
        order = client.post(f"/orders/{order['id']}/advance").get_json()
        assert order["status"] == expected


def test_advance_delivered_conflict(client):
    order = _order(client)
    for _ in range(3):
        client.post(f"/orders/{order['id']}/advance")
    assert client.post(f"/orders/{order['id']}/advance").status_code == 409


def test_cancel_early_order(client):
    order = _order(client)
    client.post(f"/orders/{order['id']}/advance")
    resp = client.post(f"/orders/{order['id']}/cancel")
    assert resp.get_json()["status"] == "cancelled"
    assert client.post(f"/orders/{order['id']}/advance").status_code == 409
    assert client.post(f"/orders/{order['id']}/cancel").status_code == 409


def test_cancel_ready_conflict(client):
    order = _order(client)
    client.post(f"/orders/{order['id']}/advance")
    client.post(f"/orders/{order['id']}/advance")
    assert client.post(f"/orders/{order['id']}/cancel").status_code == 409


def test_advance_cancel_missing_404(client):
    assert client.post("/orders/99/advance").status_code == 404
    assert client.post("/orders/99/cancel").status_code == 404


def test_list_and_status_filter(client):
    a, b = _order(client), _order(client, customer_name="Hamza")
    client.post(f"/orders/{b['id']}/advance")
    assert len(client.get("/orders").get_json()) == 2
    washing = client.get("/orders?status=washing").get_json()
    assert [o["id"] for o in washing] == [b["id"]]
    assert client.get("/orders?status=bogus").status_code == 400


def test_customer_filter(client):
    _order(client)
    _order(client, customer_name="Hamza Ali")
    assert len(client.get("/orders?customer=hamza").get_json()) == 1


def test_pickup_address_stored(client):
    assert _order(client, pickup_address="  Block H  ")["pickup_address"] == "Block H"
    assert client.post("/orders", json={"customer_name": "A", "items": 1,
                                         "weight_kg": 1, "pickup_address": 5}).status_code == 400
