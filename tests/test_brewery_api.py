"""Tests for brewery_api."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from brewery_api.brewery_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/beers", json={"name": "Monsoon IPA", "style": "IPA", "abv": 6.5,
                           "price_per_pint": 6.0, "stock_pints": 100})
    c.post("/beers", json={"name": "Midnight Stout", "style": "Stout",
                           "abv": 5.2, "price_per_pint": 5.5,
                           "stock_pints": 40})
    return c


def order_payload(**kw):
    payload = {"customer": "Usman",
               "items": [{"beer_id": 1, "pints": 4},
                         {"beer_id": 2, "pints": 2}]}
    payload.update(kw)
    return payload


def test_create_and_get_beer(client):
    beer = client.get("/beers/1").get_json()
    assert beer["name"] == "Monsoon IPA" and beer["stock_pints"] == 100
    assert len(client.get("/beers").get_json()["beers"]) == 2
    resp = client.post("/beers", json={"name": "Lager", "style": "Lager",
                                       "abv": 4.8, "price_per_pint": 4})
    assert resp.status_code == 201
    assert resp.get_json()["stock_pints"] == 0  # default


def test_beer_validation(client):
    base = {"name": "X", "style": "Ale", "abv": 5, "price_per_pint": 5}
    for bad in ({"name": ""}, {"name": None}, {"style": " "},
                {"abv": -1}, {"abv": 25}, {"abv": "5"},
                {"price_per_pint": 0}, {"price_per_pint": -2},
                {"stock_pints": -1}, {"stock_pints": 1.5},
                {"stock_pints": True}):
        assert client.post("/beers",
                           json={**base, **bad}).status_code == 400, bad


def test_duplicate_beer_409(client):
    resp = client.post("/beers", json={"name": "monsoon ipa", "style": "IPA",
                                       "abv": 6, "price_per_pint": 6})
    assert resp.status_code == 409


def test_batch_tops_up_stock(client):
    resp = client.post("/batches", json={"beer_id": 2, "volume_pints": 60,
                                         "brew_date": "2026-12-20"})
    assert resp.status_code == 201
    assert resp.get_json()["stock_pints"] == 100
    assert client.get("/beers/2").get_json()["stock_pints"] == 100
    assert len(client.get("/batches").get_json()["batches"]) == 1


def test_batch_validation(client):
    assert client.post("/batches", json={"beer_id": 99,
                                         "volume_pints": 10}).status_code == 404
    for bad in ({"beer_id": "1", "volume_pints": 10},
                {"beer_id": 1, "volume_pints": 0},
                {"beer_id": 1, "volume_pints": -5},
                {"beer_id": 1, "volume_pints": 2.5},
                {"beer_id": 1, "volume_pints": 10, "brew_date": "20-12-2026"},
                {"beer_id": 1, "volume_pints": 10, "brew_date": "2026-02-30"}):
        assert client.post("/batches", json=bad).status_code == 400, bad
    assert client.get("/beers/1").get_json()["stock_pints"] == 100


def test_order_decrements_stock_and_totals(client):
    resp = client.post("/orders", json=order_payload())
    assert resp.status_code == 201
    order = resp.get_json()
    assert order["total"] == 4 * 6.0 + 2 * 5.5
    assert order["status"] == "confirmed"
    assert client.get("/beers/1").get_json()["stock_pints"] == 96
    assert client.get("/beers/2").get_json()["stock_pints"] == 38
    assert client.get(f"/orders/{order['id']}").get_json()["total"] == 35.0


def test_order_merges_duplicate_items(client):
    resp = client.post("/orders", json=order_payload(
        items=[{"beer_id": 1, "pints": 3}, {"beer_id": 1, "pints": 2}]))
    assert resp.status_code == 201
    assert resp.get_json()["items"][0]["pints"] == 5
    assert client.get("/beers/1").get_json()["stock_pints"] == 95


def test_oversell_409_and_stock_untouched(client):
    resp = client.post("/orders", json=order_payload(
        items=[{"beer_id": 1, "pints": 10}, {"beer_id": 2, "pints": 41}]))
    assert resp.status_code == 409
    assert "Midnight Stout" in resp.get_json()["error"]
    # Nothing decremented, not even the in-stock line.
    assert client.get("/beers/1").get_json()["stock_pints"] == 100
    assert client.get("/beers/2").get_json()["stock_pints"] == 40
    assert client.get("/orders").get_json()["orders"] == []


def test_order_validation(client):
    for bad in ({"customer": ""}, {"customer": None}, {"items": []},
                {"items": "beer"}, {"items": [{"beer_id": 1, "pints": 0}]},
                {"items": [{"beer_id": 1, "pints": -1}]},
                {"items": [{"beer_id": 1, "pints": 1.5}]},
                {"items": [{"pints": 2}]}, {"items": ["x"]}):
        assert client.post("/orders",
                           json=order_payload(**bad)).status_code == 400, bad


def test_order_unknown_beer_404(client):
    resp = client.post("/orders", json=order_payload(
        items=[{"beer_id": 99, "pints": 1}]))
    assert resp.status_code == 404


def test_cancel_restocks_and_double_cancel_409(client):
    order = client.post("/orders", json=order_payload()).get_json()
    resp = client.post(f"/orders/{order['id']}/cancel")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "cancelled"
    assert client.get("/beers/1").get_json()["stock_pints"] == 100
    assert client.get("/beers/2").get_json()["stock_pints"] == 40
    assert client.post(f"/orders/{order['id']}/cancel").status_code == 409


def test_summary_revenue(client):
    client.post("/orders", json=order_payload())            # 35.00, 6 pints
    client.post("/orders", json=order_payload(
        items=[{"beer_id": 1, "pints": 10}]))               # 60.00, 10 pints
    cancelled = client.post("/orders", json=order_payload(
        items=[{"beer_id": 2, "pints": 4}])).get_json()
    client.post(f"/orders/{cancelled['id']}/cancel")
    summary = client.get("/summary").get_json()
    assert summary["revenue"] == 95.0
    assert summary["pints_sold"] == 16
    assert summary["orders"] == 2 and summary["cancelled_orders"] == 1
    assert summary["stock_pints"] == 100 + 40 - 16
    assert summary["stock_value"] == 86 * 6.0 + 38 * 5.5


def test_summary_empty():
    summary = create_app().test_client().get("/summary").get_json()
    assert summary == {"beers": 0, "batches": 0, "orders": 0,
                       "cancelled_orders": 0, "pints_sold": 0,
                       "revenue": 0, "stock_pints": 0, "stock_value": 0}


def test_json_404s(client):
    for path in ("/beers/99", "/orders/99", "/nope"):
        resp = client.get(path)
        assert resp.status_code == 404
        assert "error" in resp.get_json()
    assert client.post("/orders/99/cancel").status_code == 404


def test_exact_stock_order_allowed(client):
    resp = client.post("/orders", json=order_payload(
        items=[{"beer_id": 2, "pints": 40}]))
    assert resp.status_code == 201
    assert client.get("/beers/2").get_json()["stock_pints"] == 0
    assert client.post("/orders", json=order_payload(
        items=[{"beer_id": 2, "pints": 1}])).status_code == 409
