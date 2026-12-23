"""Tests for airsoft_api."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from airsoft_api.airsoft_api import create_app


def session_payload(**kw):
    payload = {"field_id": 1, "players": [f"P{i}" for i in range(1, 11)],
               "date": "2026-12-22", "start_hour": 14, "duration_hours": 3,
               "rental_guns": 6, "rental_masks": 8}
    payload.update(kw)
    return payload


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/fields", json={"name": "Woodland", "capacity": 20,
                            "price_per_player": 25, "gun_stock": 12,
                            "mask_stock": 16})
    c.post("/fields", json={"name": "CQB Arena", "capacity": 10,
                            "price_per_player": 20})
    return c


def test_create_and_get_field(client):
    f = client.get("/fields/1").get_json()
    assert f["name"] == "Woodland" and f["capacity"] == 20 and f["sessions"] == 0
    assert client.get("/fields/2").get_json()["gun_stock"] == 20
    assert len(client.get("/fields").get_json()["fields"]) == 2


def test_field_validation(client):
    base = {"name": "X", "capacity": 10, "price_per_player": 10}
    assert client.post("/fields", json={**base, "name": ""}).status_code == 400
    assert client.post("/fields", json={**base, "capacity": 1}).status_code == 400
    assert client.post("/fields", json={**base, "capacity": True}).status_code == 400
    assert client.post("/fields",
                       json={**base, "price_per_player": 0}).status_code == 400
    assert client.post("/fields", json={**base, "gun_stock": -1}).status_code == 400
    assert client.post("/fields", json={**base, "mask_stock": "5"}).status_code == 400


def test_duplicate_field_409(client):
    r = client.post("/fields", json={"name": "woodland", "capacity": 5,
                                     "price_per_player": 10})
    assert r.status_code == 409


def test_unknown_field_404(client):
    assert client.get("/fields/99").status_code == 404
    assert client.post("/sessions", json=session_payload(field_id=99)).status_code == 404
    assert client.post("/sessions", json=session_payload(field_id="1")).status_code == 400


def test_session_total(client):
    s = client.post("/sessions", json=session_payload()).get_json()
    assert s["total"] == 10 * 25 + 6 * 15 + 8 * 5
    assert s["status"] == "confirmed"
    assert client.get("/fields/1").get_json()["sessions"] == 1


def test_players_validation(client):
    assert client.post("/sessions",
                       json=session_payload(players=["Solo"])).status_code == 400
    assert client.post("/sessions", json=session_payload(
        players=["A", "a"])).status_code == 400
    assert client.post("/sessions", json=session_payload(
        players=["A", " "])).status_code == 400
    assert client.post("/sessions",
                       json=session_payload(players="AB")).status_code == 400


def test_session_validation(client):
    assert client.post("/sessions",
                       json=session_payload(date="2026-13-01")).status_code == 400
    assert client.post("/sessions",
                       json=session_payload(start_hour=-1)).status_code == 400
    assert client.post("/sessions",
                       json=session_payload(duration_hours=9)).status_code == 400
    assert client.post("/sessions", json=session_payload(
        start_hour=20, duration_hours=4)).status_code == 400
    assert client.post("/sessions",
                       json=session_payload(rental_guns=11)).status_code == 400
    assert client.post("/sessions",
                       json=session_payload(rental_masks=-1)).status_code == 400


def test_over_capacity_409(client):
    client.post("/sessions", json=session_payload())
    r = client.post("/sessions", json=session_payload(
        players=[f"R{i}" for i in range(11)], start_hour=15,
        rental_guns=0, rental_masks=0))
    assert r.status_code == 409


def test_shared_capacity_ok(client):
    client.post("/sessions", json=session_payload())
    r = client.post("/sessions", json=session_payload(
        players=[f"R{i}" for i in range(10)], start_hour=15,
        rental_guns=6, rental_masks=8))
    assert r.status_code == 201


def test_rental_stock_limits(client):
    client.post("/sessions", json=session_payload(
        players=[f"P{i}" for i in range(1, 13)], rental_guns=12,
        rental_masks=10))
    guns = client.post("/sessions", json=session_payload(
        players=["X1", "X2"], start_hour=15, rental_guns=1, rental_masks=0))
    assert guns.status_code == 409
    client.post("/sessions", json=session_payload(
        players=[f"Y{i}" for i in range(1, 7)], start_hour=15,
        rental_guns=0, rental_masks=6))
    masks = client.post("/sessions", json=session_payload(
        players=["Z1", "Z2"], start_hour=15, rental_guns=0, rental_masks=1))
    assert masks.status_code == 409


def test_player_double_booked_409(client):
    client.post("/sessions", json=session_payload())
    r = client.post("/sessions", json=session_payload(
        players=["P1", "New"], start_hour=16, rental_guns=0, rental_masks=0))
    assert r.status_code == 409
    # Same player later, after the first session ends, is fine.
    assert client.post("/sessions", json=session_payload(
        players=["P1", "New"], start_hour=17, duration_hours=1,
        rental_guns=0, rental_masks=0)).status_code == 201


def test_cancel_frees_capacity(client):
    s = client.post("/sessions", json=session_payload(
        players=[f"P{i}" for i in range(20)], rental_guns=0,
        rental_masks=0)).get_json()
    assert client.post(f"/sessions/{s['id']}/cancel").status_code == 200
    assert client.post("/sessions", json=session_payload()).status_code == 201
    assert client.post(f"/sessions/{s['id']}/cancel").status_code == 409
    assert client.post("/sessions/99/cancel").status_code == 404


def test_list_filter_and_get(client):
    client.post("/sessions", json=session_payload())
    client.post("/sessions", json=session_payload(
        field_id=2, players=["Q1", "Q2"], date="2026-12-23",
        rental_guns=1, rental_masks=2))
    assert len(client.get("/sessions?field_id=1").get_json()["sessions"]) == 1
    assert len(client.get("/sessions?date=2026-12-23").get_json()["sessions"]) == 1
    assert client.get("/sessions/1").get_json()["players"][0] == "P1"
    assert client.get("/sessions/99").status_code == 404


def test_revenue(client):
    client.post("/sessions", json=session_payload())
    s2 = client.post("/sessions", json=session_payload(
        field_id=2, players=[f"Q{i}" for i in range(6)], duration_hours=2,
        rental_guns=4, rental_masks=6)).get_json()
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 380 + 210
    assert rev["rental_revenue"] == 130 + 90
    assert rev["players"] == 16
    assert rev["by_field"] == {"1": 380, "2": 210}
    client.post(f"/sessions/{s2['id']}/cancel")
    assert client.get("/summary").get_json()["total_revenue"] == 380


def test_defaults_zero_rentals(client):
    p = session_payload()
    del p["rental_guns"], p["rental_masks"]
    s = client.post("/sessions", json=p).get_json()
    assert s["rental_guns"] == 0 and s["rental_masks"] == 0 and s["total"] == 250
