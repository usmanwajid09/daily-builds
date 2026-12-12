"""Tests for the dry_cleaners_api Flask app, using Flask's test client."""
import pytest

from dry_cleaners_api.dry_cleaners_api import PRICES, create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


def _order(client, garments=None, due="2026-12-14", drop_off="2026-12-12"):
    resp = client.post("/orders", json={
        "customer_name": "Usman", "drop_off_date": drop_off, "due_date": due,
        "garments": garments or [{"type": "shirt", "quantity": 2}]})
    assert resp.status_code == 201, resp.get_json()
    return resp.get_json()


def test_prices(client):
    prices = client.get("/prices").get_json()
    assert prices == PRICES
    assert prices["suit"] > prices["shirt"] > 0


def test_drop_off_totals_by_type(client):
    order = _order(client, [{"type": "suit", "quantity": 1},
                            {"type": "shirt", "quantity": 3}])
    assert order["total"] == 1200 + 3 * 300
    assert order["garment_count"] == 4
    assert order["status"] == "received"
    assert order["garments"][0] == {"type": "suit", "quantity": 1,
                                    "unit_price": 1200, "line_total": 1200}
    assert client.get(f"/orders/{order['id']}").get_json() == order


def test_default_quantity_is_one(client):
    order = _order(client, [{"type": "coat"}])
    assert order["total"] == PRICES["coat"] and order["garment_count"] == 1


def test_order_validation(client):
    base = {"customer_name": "A", "garments": [{"type": "shirt"}]}
    for payload in ({**base, "customer_name": " "}, {**base, "garments": []},
                    {**base, "garments": "shirt"},
                    {**base, "garments": [{"type": "hat"}]},
                    {**base, "garments": [{"type": "shirt", "quantity": 0}]},
                    {**base, "garments": [{"type": "shirt", "quantity": 1.5}]},
                    {**base, "due_date": "2026-02-30"},
                    {**base, "drop_off_date": "2026-12-12", "due_date": "2026-12-11"}):
        assert client.post("/orders", json=payload).status_code == 400, payload
    assert client.post("/orders", json="nope").status_code == 400


def test_missing_order_404(client):
    assert client.get("/orders/99").status_code == 404
    assert client.post("/orders/99/advance").status_code == 404
    assert client.post("/orders/99/cancel").status_code == 404


def test_advance_to_collected(client):
    order = _order(client)
    for expected in ("cleaning", "ready", "collected"):
        order = client.post(f"/orders/{order['id']}/advance").get_json()
        assert order["status"] == expected
    assert client.post(f"/orders/{order['id']}/advance").status_code == 409
    assert client.post(f"/orders/{order['id']}/cancel").status_code == 409


def test_cancel_only_when_received(client):
    order = _order(client)
    assert client.post(f"/orders/{order['id']}/cancel").get_json()["status"] == "cancelled"
    assert client.post(f"/orders/{order['id']}/advance").status_code == 409
    other = _order(client)
    client.post(f"/orders/{other['id']}/advance")  # cleaning
    assert client.post(f"/orders/{other['id']}/cancel").status_code == 409


def test_overdue_lists_uncollected_past_due(client):
    late = _order(client, due="2026-12-10", drop_off="2026-12-08")
    _order(client, due="2026-12-20")                       # not yet due
    collected = _order(client, due="2026-12-09", drop_off="2026-12-07")
    for _ in range(3):
        client.post(f"/orders/{collected['id']}/advance")
    overdue = client.get("/orders/overdue?today=2026-12-12").get_json()
    assert [o["id"] for o in overdue] == [late["id"]]


def test_overdue_boundary_and_validation(client):
    _order(client, due="2026-12-12")
    assert client.get("/orders/overdue?today=2026-12-12").get_json() == []
    assert len(client.get("/orders/overdue?today=2026-12-13").get_json()) == 1
    assert client.get("/orders/overdue?today=bogus").status_code == 400


def test_order_without_due_date_never_overdue(client):
    resp = client.post("/orders", json={"customer_name": "A",
                                        "garments": [{"type": "dress"}]})
    assert resp.status_code == 201 and resp.get_json()["due_date"] is None
    assert client.get("/orders/overdue?today=2099-01-01").get_json() == []


def test_list_filter(client):
    first, second = _order(client), _order(client)
    client.post(f"/orders/{first['id']}/advance")
    assert [o["id"] for o in client.get("/orders?status=cleaning").get_json()] == [first["id"]]
    assert [o["id"] for o in client.get("/orders?status=received").get_json()] == [second["id"]]
    assert client.get("/orders?status=bogus").status_code == 400


def test_revenue_counts_collected_only(client):
    done = _order(client, [{"type": "suit"}])
    _order(client, [{"type": "coat"}])
    assert client.get("/revenue").get_json() == {"collected_orders": 0, "total_revenue": 0}
    for _ in range(3):
        client.post(f"/orders/{done['id']}/advance")
    assert client.get("/revenue").get_json() == {"collected_orders": 1, "total_revenue": 1200}
