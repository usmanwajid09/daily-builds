"""Tests for kite_shop_api."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from kite_shop_api.kite_shop_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/kites", json={"name": "Delta", "wind_min": 8, "wind_max": 25,
                           "price": 100, "stock": 3})
    c.post("/kites", json={"name": "Foil", "wind_min": 20, "wind_max": 45,
                           "price": 300, "stock": 1})
    return c


def test_add_and_get(client):
    assert client.get("/kites/1").get_json()["name"] == "Delta"
    assert client.get("/kites/99").status_code == 404


def test_wind_filter(client):
    names = [k["name"] for k in client.get("/kites?wind=22").get_json()["kites"]]
    assert names == ["Delta", "Foil"]
    names = [k["name"] for k in client.get("/kites?wind=10").get_json()["kites"]]
    assert names == ["Delta"]
    assert client.get("/kites?wind=60").get_json()["kites"] == []


def test_add_validation(client):
    bad = {"name": "X", "wind_min": 30, "wind_max": 10, "price": 5, "stock": 1}
    assert client.post("/kites", json=bad).status_code == 400
    bad2 = {"name": "", "wind_min": 1, "wind_max": 9, "price": 5, "stock": 1}
    assert client.post("/kites", json=bad2).status_code == 400
    bad3 = {"name": "X", "wind_min": 1, "wind_max": 9, "price": -5, "stock": 1}
    assert client.post("/kites", json=bad3).status_code == 400


def test_order_decrements_stock(client):
    r = client.post("/orders", json={"kite_id": 1, "qty": 2, "customer": "Usman"})
    assert r.status_code == 201 and r.get_json()["total"] == 200
    assert client.get("/kites/1").get_json()["stock"] == 1


def test_oversell_conflict(client):
    r = client.post("/orders", json={"kite_id": 2, "qty": 2, "customer": "Ali"})
    assert r.status_code == 409


def test_order_validation(client):
    assert client.post("/orders", json={"kite_id": 99, "qty": 1, "customer": "A"}).status_code == 404
    assert client.post("/orders", json={"kite_id": 1, "qty": 0, "customer": "A"}).status_code == 400
    assert client.post("/orders", json={"kite_id": 1, "qty": 1, "customer": ""}).status_code == 400


def test_sold_out_excluded_from_wind_filter(client):
    client.post("/orders", json={"kite_id": 2, "qty": 1, "customer": "Ali"})
    names = [k["name"] for k in client.get("/kites?wind=30").get_json()["kites"]]
    assert names == []


def test_revenue(client):
    client.post("/orders", json={"kite_id": 1, "qty": 2, "customer": "A"})
    client.post("/orders", json={"kite_id": 2, "qty": 1, "customer": "B"})
    rev = client.get("/revenue").get_json()
    assert rev == {"revenue": 500, "units_sold": 3, "orders": 2}
    assert len(client.get("/orders").get_json()["orders"]) == 2
