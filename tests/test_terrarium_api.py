"""Tests for terrarium_api."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from terrarium_api.terrarium_api import create_app


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/terrariums", json={"name": "Fern", "size_litres": 5, "price": 100,
                                "stock": 3, "humidity": 70})
    c.post("/terrariums", json={"name": "Desert", "size_litres": 5, "price": 50,
                                "stock": 2, "humidity": 25})
    return c


def test_add_and_get(client):
    t = client.get("/terrariums/1").get_json()
    assert t["name"] == "Fern" and t["moisture"] == 70
    assert client.get("/terrariums/99").status_code == 404


def test_price_filter(client):
    names = [t["name"] for t in client.get("/terrariums?max_price=60").get_json()["terrariums"]]
    assert names == ["Desert"]


def test_add_validation(client):
    base = {"name": "X", "size_litres": 5, "price": 10, "stock": 1, "humidity": 50}
    for bad in [{**base, "humidity": 140}, {**base, "price": 0},
                {**base, "size_litres": -1}, {**base, "name": ""}]:
        assert client.post("/terrariums", json=bad).status_code == 400


def test_mist_raises_moisture(client):
    # 20 ml in a 5L terrarium: gain = 20*0.5*(5/5) = 10 points
    t = client.post("/terrariums/2/mist", json={"ml": 20}).get_json()
    assert t["moisture"] == 35.0


def test_mist_caps_at_100(client):
    t = client.post("/terrariums/1/mist", json={"ml": 10000}).get_json()
    assert t["moisture"] == 100.0


def test_mist_validation(client):
    assert client.post("/terrariums/99/mist", json={"ml": 10}).status_code == 404
    assert client.post("/terrariums/1/mist", json={"ml": 0}).status_code == 400


def test_needs_misting(client):
    dry = client.get("/needs-misting?threshold=40").get_json()["terrariums"]
    assert [t["name"] for t in dry] == ["Desert"]
    client.post("/terrariums/2/mist", json={"ml": 100})
    assert client.get("/needs-misting?threshold=40").get_json()["terrariums"] == []


def test_order_and_oversell(client):
    r = client.post("/orders", json={"terrarium_id": 1, "qty": 2, "customer": "Usman"})
    assert r.status_code == 201 and r.get_json()["total"] == 200
    assert client.get("/terrariums/1").get_json()["stock"] == 1
    r = client.post("/orders", json={"terrarium_id": 2, "qty": 5, "customer": "Ali"})
    assert r.status_code == 409


def test_revenue(client):
    client.post("/orders", json={"terrarium_id": 1, "qty": 1, "customer": "A"})
    client.post("/orders", json={"terrarium_id": 2, "qty": 2, "customer": "B"})
    assert client.get("/revenue").get_json() == {"revenue": 200, "units_sold": 3, "orders": 2}
