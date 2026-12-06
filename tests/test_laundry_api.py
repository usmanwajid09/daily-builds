"""Tests for the laundry_api Flask app, using Flask's test client."""
import pytest

from laundry_api.app import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _make_service(client, name="Wash & Fold", price=250):
    resp = client.post("/services", json={"name": name, "price_per_kg": price})
    assert resp.status_code == 201
    return resp.get_json()


def _make_order(client, wash_id, dry_id=None):
    items = [{"service_id": wash_id, "weight_kg": 4}]
    if dry_id is not None:
        items.append({"service_id": dry_id, "weight_kg": 1.5})
    resp = client.post(
        "/orders", json={"customer_name": "Usman Wajid", "items": items}
    )
    assert resp.status_code == 201
    return resp.get_json()


# ---- Services -----------------------------------------------------

def test_create_service_returns_201_with_id(client):
    resp = client.post("/services", json={"name": "Wash & Fold", "price_per_kg": 250})
    assert resp.status_code == 201
    body = resp.get_json()
    assert body["id"] == 1
    assert body["name"] == "Wash & Fold"
    assert body["price_per_kg"] == 250


def test_create_service_empty_name_is_400(client):
    resp = client.post("/services", json={"name": "   ", "price_per_kg": 250})
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_create_service_bad_price_is_400(client):
    for bad_price in (0, -10, "250", None):
        resp = client.post(
            "/services", json={"name": "Wash & Fold", "price_per_kg": bad_price}
        )
        assert resp.status_code == 400


def test_list_and_get_service(client):
    _make_service(client)
    _make_service(client, "Dry Cleaning", 600)
    resp = client.get("/services")
    assert resp.status_code == 200
    assert [s["name"] for s in resp.get_json()] == ["Wash & Fold", "Dry Cleaning"]
    resp = client.get("/services/2")
    assert resp.status_code == 200
    assert resp.get_json()["price_per_kg"] == 600


def test_get_missing_service_is_404(client):
    resp = client.get("/services/99")
    assert resp.status_code == 404


# ---- Orders -------------------------------------------------------

def test_create_order_totals_and_snapshot(client):
    wash = _make_service(client)
    dry = _make_service(client, "Dry Cleaning", 600)
    order = _make_order(client, wash["id"], dry["id"])
    assert order["status"] == "received"
    assert order["total_weight_kg"] == 5.5
    assert order["total_cost"] == 1900
    assert order["items"][0]["line_total"] == 1000
    assert order["items"][0]["price_per_kg"] == 250
    assert order["items"][1]["line_total"] == 900
    assert order["items"][1]["price_per_kg"] == 600


def test_create_order_unknown_service_is_404(client):
    resp = client.post(
        "/orders",
        json={"customer_name": "Usman Wajid",
              "items": [{"service_id": 7, "weight_kg": 2}]},
    )
    assert resp.status_code == 404


def test_create_order_empty_items_is_400(client):
    resp = client.post(
        "/orders", json={"customer_name": "Usman Wajid", "items": []}
    )
    assert resp.status_code == 400


def test_create_order_bad_weight_is_400(client):
    wash = _make_service(client)
    for bad_weight in (0, -1, "2"):
        resp = client.post(
            "/orders",
            json={"customer_name": "Usman Wajid",
                  "items": [{"service_id": wash["id"], "weight_kg": bad_weight}]},
        )
        assert resp.status_code == 400


def test_create_order_empty_customer_is_400(client):
    wash = _make_service(client)
    resp = client.post(
        "/orders",
        json={"customer_name": "",
              "items": [{"service_id": wash["id"], "weight_kg": 2}]},
    )
    assert resp.status_code == 400


def test_get_missing_order_is_404(client):
    resp = client.get("/orders/99")
    assert resp.status_code == 404


# ---- Status flow --------------------------------------------------

def test_advance_walks_through_all_statuses(client):
    wash = _make_service(client)
    order = _make_order(client, wash["id"])
    for expected in ("washing", "ready", "delivered"):
        resp = client.post(f"/orders/{order['id']}/advance")
        assert resp.status_code == 200
        assert resp.get_json()["status"] == expected


def test_advance_delivered_order_is_409(client):
    wash = _make_service(client)
    order = _make_order(client, wash["id"])
    for _ in range(3):
        client.post(f"/orders/{order['id']}/advance")
    resp = client.post(f"/orders/{order['id']}/advance")
    assert resp.status_code == 409


def test_cancel_order_then_advance_is_409(client):
    wash = _make_service(client)
    order = _make_order(client, wash["id"])
    resp = client.post(f"/orders/{order['id']}/cancel")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "cancelled"
    resp = client.post(f"/orders/{order['id']}/advance")
    assert resp.status_code == 409


def test_cancel_delivered_order_is_409(client):
    wash = _make_service(client)
    order = _make_order(client, wash["id"])
    for _ in range(3):
        client.post(f"/orders/{order['id']}/advance")
    resp = client.post(f"/orders/{order['id']}/cancel")
    assert resp.status_code == 409


def test_cancel_missing_order_is_404(client):
    resp = client.post("/orders/99/cancel")
    assert resp.status_code == 404


# ---- List filter and summary --------------------------------------

def test_list_orders_status_filter(client):
    wash = _make_service(client)
    first = _make_order(client, wash["id"])
    _make_order(client, wash["id"])
    client.post(f"/orders/{first['id']}/cancel")
    resp = client.get("/orders?status=cancelled")
    assert resp.status_code == 200
    assert [o["id"] for o in resp.get_json()] == [first["id"]]
    resp = client.get("/orders")
    assert len(resp.get_json()) == 2


def test_summary_counts_only_delivered_revenue(client):
    wash = _make_service(client)
    delivered = _make_order(client, wash["id"])  # 4 kg x 250 = 1000
    pending = _make_order(client, wash["id"])    # same, not delivered
    for _ in range(3):
        client.post(f"/orders/{delivered['id']}/advance")
    resp = client.get("/orders/summary")
    assert resp.status_code == 200
    assert resp.get_json() == {
        "total_orders": 2,
        "delivered_orders": 1,
        "total_revenue": 1000,
    }
    # Sanity: the undelivered order contributes nothing to revenue.
    assert pending["total_cost"] == 1000
