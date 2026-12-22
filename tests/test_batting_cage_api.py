"""Tests for batting_cage_api."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from batting_cage_api.batting_cage_api import create_app


def booking_payload(**kw):
    payload = {"cage_id": 1, "customer": "Usman", "date": "2026-12-22",
               "start_hour": 18, "duration_hours": 2, "pitch_speed": 80,
               "tokens": 10, "helmet_rentals": 2}
    payload.update(kw)
    return payload


@pytest.fixture()
def client():
    c = create_app().test_client()
    c.post("/cages", json={"name": "Pro Cage", "price_per_hour": 30,
                           "pitch_speeds": [60, 70, 80, 90]})
    c.post("/cages", json={"name": "Rookie Cage", "price_per_hour": 20,
                           "pitch_speeds": [40, 50, 60]})
    return c


def test_create_and_get_cage(client):
    c = client.get("/cages/1").get_json()
    assert c["name"] == "Pro Cage" and c["bookings"] == 0
    assert c["pitch_speeds"] == [60, 70, 80, 90]
    assert len(client.get("/cages").get_json()["cages"]) == 2


def test_cage_validation(client):
    assert client.post("/cages", json={"name": "", "price_per_hour": 10,
                                       "pitch_speeds": [50]}).status_code == 400
    assert client.post("/cages", json={"name": "X", "price_per_hour": 0,
                                       "pitch_speeds": [50]}).status_code == 400
    assert client.post("/cages", json={"name": "X", "price_per_hour": True,
                                       "pitch_speeds": [50]}).status_code == 400
    assert client.post("/cages", json={"name": "X", "price_per_hour": 10,
                                       "pitch_speeds": []}).status_code == 400
    assert client.post("/cages", json={"name": "X", "price_per_hour": 10,
                                       "pitch_speeds": [50, 50]}).status_code == 400
    assert client.post("/cages", json={"name": "X", "price_per_hour": 10,
                                       "pitch_speeds": [120]}).status_code == 400


def test_duplicate_cage_409(client):
    r = client.post("/cages", json={"name": "pro cage", "price_per_hour": 10,
                                    "pitch_speeds": [50]})
    assert r.status_code == 409


def test_unknown_cage_404(client):
    assert client.get("/cages/99").status_code == 404
    assert client.post("/bookings", json=booking_payload(cage_id=99)).status_code == 404
    assert client.post("/bookings", json=booking_payload(cage_id="1")).status_code == 400


def test_booking_total(client):
    b = client.post("/bookings", json=booking_payload()).get_json()
    assert b["total"] == 30 * 2 + 10 * 1 + 2 * 5
    assert b["status"] == "confirmed"
    assert client.get("/cages/1").get_json()["bookings"] == 1


def test_pitch_speed_must_be_offered(client):
    assert client.post("/bookings",
                       json=booking_payload(pitch_speed=55)).status_code == 400
    assert client.post("/bookings",
                       json=booking_payload(pitch_speed=True)).status_code == 400
    assert client.post("/bookings", json=booking_payload(
        cage_id=2, pitch_speed=90)).status_code == 400


def test_booking_validation(client):
    assert client.post("/bookings",
                       json=booking_payload(customer=" ")).status_code == 400
    assert client.post("/bookings",
                       json=booking_payload(date="22-12-2026")).status_code == 400
    assert client.post("/bookings",
                       json=booking_payload(start_hour=24)).status_code == 400
    assert client.post("/bookings",
                       json=booking_payload(duration_hours=5)).status_code == 400
    assert client.post("/bookings", json=booking_payload(
        start_hour=22, duration_hours=2)).status_code == 400
    assert client.post("/bookings",
                       json=booking_payload(tokens=-1)).status_code == 400
    assert client.post("/bookings",
                       json=booking_payload(helmet_rentals=7)).status_code == 400


def test_overlap_clash_409(client):
    client.post("/bookings", json=booking_payload())
    r = client.post("/bookings", json=booking_payload(customer="Late",
                                                       start_hour=19))
    assert r.status_code == 409


def test_adjacent_and_other_cage_ok(client):
    client.post("/bookings", json=booking_payload())
    assert client.post("/bookings", json=booking_payload(
        customer="Next", start_hour=20, duration_hours=1)).status_code == 201
    assert client.post("/bookings", json=booking_payload(
        cage_id=2, pitch_speed=50)).status_code == 201


def test_helmet_stock_limit(client):
    client.post("/bookings", json=booking_payload(helmet_rentals=6))
    client.post("/bookings", json=booking_payload(
        cage_id=2, pitch_speed=50, helmet_rentals=6))
    for i in range(3, 5):
        client.post("/cages", json={"name": f"Cage {i}", "price_per_hour": 10,
                                    "pitch_speeds": [50]})
    r = client.post("/bookings", json=booking_payload(
        cage_id=3, pitch_speed=50, helmet_rentals=1))
    assert r.status_code == 409


def test_cancel_frees_cage(client):
    b = client.post("/bookings", json=booking_payload()).get_json()
    assert client.post(f"/bookings/{b['id']}/cancel").status_code == 200
    assert client.post("/bookings", json=booking_payload()).status_code == 201
    assert client.post(f"/bookings/{b['id']}/cancel").status_code == 409
    assert client.post("/bookings/99/cancel").status_code == 404


def test_list_filter_and_get(client):
    client.post("/bookings", json=booking_payload())
    client.post("/bookings", json=booking_payload(
        cage_id=2, pitch_speed=50, date="2026-12-23"))
    assert len(client.get("/bookings?cage_id=1").get_json()["bookings"]) == 1
    assert len(client.get("/bookings?date=2026-12-23").get_json()["bookings"]) == 1
    assert client.get("/bookings/1").get_json()["customer"] == "Usman"
    assert client.get("/bookings/99").status_code == 404


def test_revenue(client):
    client.post("/bookings", json=booking_payload())
    b2 = client.post("/bookings", json=booking_payload(
        cage_id=2, pitch_speed=50, duration_hours=1, tokens=5,
        helmet_rentals=1)).get_json()
    rev = client.get("/revenue").get_json()
    assert rev["total_revenue"] == 80 + 30
    assert rev["rental_revenue"] == 20 + 10
    assert rev["by_cage"] == {"1": 80, "2": 30}
    client.post(f"/bookings/{b2['id']}/cancel")
    assert client.get("/summary").get_json()["total_revenue"] == 80


def test_defaults_zero_rentals(client):
    p = booking_payload()
    del p["tokens"], p["helmet_rentals"]
    b = client.post("/bookings", json=p).get_json()
    assert b["tokens"] == 0 and b["helmet_rentals"] == 0 and b["total"] == 60
